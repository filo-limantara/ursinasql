# HMAC-SHA256: 4b7a6a052b927704d5c778dc1aab1c885bbed14ca66d4f5b515d42d17e9afcb9
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    import torch
    from torch import Tensor
    import torch.nn.functional as F
    from dataclasses import dataclass
    from typing import List, Tuple, Optional

    @dataclass
    class Segment:
        text: str
        codepoints: List[int]
        wildcard_mask: List[bool]
        segment_type: str

    @dataclass
    class PatternPlan:
        plan_type: str
        segments: List[Segment]
        case_sensitive: bool = True

    def encode_vocabulary(vocab: List[str]) -> Tuple[Tensor, Tensor]:
        """
        Converts a list of strings into a zero-padded UTF-32 float32 tensor and a lengths tensor.
        """
        if not vocab:
            return (torch.empty(0, 0, dtype=torch.float32), torch.empty(0, dtype=torch.int64))
        all_codepoints = [[ord(c) for c in s] for s in vocab]
        lengths = torch.tensor([len(cp) for cp in all_codepoints], dtype=torch.int64)
        max_len = int(lengths.max().item()) if len(lengths) > 0 else 0
        MAX_CODEPOINT_LEN = 4096
        if max_len > MAX_CODEPOINT_LEN:
            import warnings
            warnings.warn(f'Max string length {max_len} exceeds cap {MAX_CODEPOINT_LEN}, truncating')
            max_len = MAX_CODEPOINT_LEN
            lengths = lengths.clamp(max=MAX_CODEPOINT_LEN)
        padded = torch.zeros(len(vocab), max_len, dtype=torch.float32)
        for i, cp in enumerate(all_codepoints):
            end = min(len(cp), max_len)
            if end > 0:
                padded[i, :end] = torch.tensor(cp[:end], dtype=torch.float32)
        return (padded, lengths)

    def _strip_unescaped_percent(pattern: str, escape_char: str) -> str:
        SENTINEL = '\ue000'
        working = pattern.replace(escape_char + '%', SENTINEL)
        return working.replace('%', '')

    def decompose_pattern(pattern: str, escape_char: str=None) -> PatternPlan:
        """
        Parses a LIKE pattern into an execution plan with segments.
        """
        stripped = pattern.replace('%', '') if escape_char is None else _strip_unescaped_percent(pattern, escape_char)
        if not stripped and any((c == '%' for c in pattern)):
            return PatternPlan(plan_type='MATCH_ALL', segments=[])
        SENTINEL_PERCENT = '\ue000'
        SENTINEL_UNDERSCORE = '\ue001'
        working = pattern
        if escape_char:
            working = working.replace(escape_char + '%', SENTINEL_PERCENT)
            working = working.replace(escape_char + '_', SENTINEL_UNDERSCORE)
        if '%' not in working:
            exact_text = working.replace(SENTINEL_PERCENT, '%').replace(SENTINEL_UNDERSCORE, '_')
            has_wildcards = '_' in working
            codepoints = [ord(c) for c in exact_text]
            mask = [c != '_' for c in working]
            if not has_wildcards:
                return PatternPlan(plan_type='EXACT', segments=[Segment(text=exact_text, codepoints=codepoints, wildcard_mask=[True] * len(exact_text), segment_type='EXACT')])
            else:
                return PatternPlan(plan_type='EXACT', segments=[Segment(text=exact_text, codepoints=[ord(c) if m else 0 for c, m in zip(exact_text, mask)], wildcard_mask=mask, segment_type='EXACT')])
        parts = working.split('%')
        segments = []
        starts_with_percent = working.startswith('%')
        ends_with_percent = working.endswith('%')
        for i, part in enumerate(parts):
            if not part:
                continue
            restored = part.replace(SENTINEL_PERCENT, '%').replace(SENTINEL_UNDERSCORE, '_')
            codepoints = [ord(c) for c in restored]
            mask = [c != '_' for c in part]
            codepoints_masked = [cp if m else 0 for cp, m in zip(codepoints, mask)]
            if i == 0 and (not starts_with_percent):
                seg_type = 'PREFIX'
            elif i == len(parts) - 1 and (not ends_with_percent):
                seg_type = 'SUFFIX'
            else:
                seg_type = 'SUBSTRING'
            segments.append(Segment(text=restored, codepoints=codepoints_masked, wildcard_mask=mask, segment_type=seg_type))
        return PatternPlan(plan_type='SEGMENTS', segments=segments)

    def match_prefix(codepoints: Tensor, lengths: Tensor, segment: Segment) -> Tensor:
        """Vectorized prefix match via tensor slicing."""
        seg_len = len(segment.codepoints)
        long_enough = lengths >= seg_len
        if seg_len == 0:
            return long_enough
        prefix_slice = codepoints[:, :seg_len]
        kernel = torch.tensor(segment.codepoints, dtype=torch.float32, device=codepoints.device)
        mask = torch.tensor(segment.wildcard_mask, dtype=torch.bool, device=codepoints.device)
        if mask.all():
            matches = (prefix_slice == kernel.unsqueeze(0)).all(dim=1)
        else:
            diff = prefix_slice[:, mask] - kernel[mask].unsqueeze(0)
            matches = (diff == 0).all(dim=1)
        return long_enough & matches

    def match_suffix(codepoints: Tensor, lengths: Tensor, segment: Segment) -> Tensor:
        """Vectorized suffix match."""
        seg_len = len(segment.codepoints)
        long_enough = lengths >= seg_len
        if seg_len == 0:
            return long_enough
        kernel = torch.tensor(segment.codepoints, dtype=torch.float32, device=codepoints.device)
        mask = torch.tensor(segment.wildcard_mask, dtype=torch.bool, device=codepoints.device)
        V, max_len = codepoints.shape
        start_positions = (lengths - seg_len).clamp(min=0)
        offsets = torch.arange(seg_len, device=codepoints.device).unsqueeze(0)
        indices = start_positions.unsqueeze(1) + offsets
        indices = indices.clamp(max=max_len - 1)
        suffix_slice = codepoints.gather(1, indices.long())
        if mask.all():
            matches = (suffix_slice == kernel.unsqueeze(0)).all(dim=1)
        else:
            diff = suffix_slice[:, mask] - kernel[mask].unsqueeze(0)
            matches = (diff == 0).all(dim=1)
        return long_enough & matches

    def match_substring(codepoints: Tensor, lengths: Tensor, segment: Segment, min_start: Optional[Tensor]=None) -> Tuple[Tensor, Tensor]:
        """Sliding window substring match via conv1d Squared Euclidean Distance."""
        V, max_len = codepoints.shape
        seg_len = len(segment.codepoints)
        if seg_len == 0:
            pos = min_start if min_start is not None else torch.zeros(V, dtype=torch.long, device=codepoints.device)
            return (torch.ones(V, dtype=torch.bool, device=codepoints.device), pos)
        if seg_len > max_len:
            return (torch.zeros(V, dtype=torch.bool, device=codepoints.device), torch.zeros(V, dtype=torch.long, device=codepoints.device))
        X = codepoints.unsqueeze(1)
        K = torch.tensor(segment.codepoints, dtype=torch.float32, device=codepoints.device).view(1, 1, seg_len)
        M = torch.tensor(segment.wildcard_mask, dtype=torch.float32, device=codepoints.device).view(1, 1, seg_len)
        term1 = F.conv1d(X ** 2, M)
        term2 = F.conv1d(X, M * K)
        term3 = (M * K ** 2).sum()
        D = term1 - 2 * term2 + term3
        D = D.squeeze(1)
        match_positions = D.abs() < 0.5
        if min_start is not None:
            L_out = match_positions.shape[1]
            pos_indices = torch.arange(L_out, device=match_positions.device).unsqueeze(0)
            match_positions = match_positions & (pos_indices >= min_start.unsqueeze(1))
        valid_positions = torch.arange(match_positions.shape[1], device=match_positions.device).unsqueeze(0)
        max_valid = (lengths - seg_len).clamp(min=0).unsqueeze(1)
        match_positions = match_positions & (valid_positions <= max_valid)
        has_match = match_positions.any(dim=1)
        earliest_start = match_positions.float().argmax(dim=1)
        earliest_end = earliest_start + seg_len
        return (has_match, earliest_end)

    def evaluate_like(vocab: List[str], pattern: str, escape_char: str=None) -> List[int]:
        """
        Top-level orchestrator. Returns 0-indexed matching indices into the vocab list.
        """
        plan = decompose_pattern(pattern, escape_char)
        if plan.plan_type == 'MATCH_ALL':
            return list(range(len(vocab)))
        codepoints, lengths = encode_vocabulary(vocab)
        V = len(vocab)
        if V == 0:
            return []
        if plan.plan_type == 'EXACT':
            seg = plan.segments[0]
            seg_len = len(seg.codepoints)
            exact_len = lengths == seg_len
            if seg_len == 0:
                return exact_len.nonzero(as_tuple=True)[0].tolist()
            kernel = torch.tensor(seg.codepoints, dtype=torch.float32, device=codepoints.device)
            mask = torch.tensor(seg.wildcard_mask, dtype=torch.bool, device=codepoints.device)
            if codepoints.shape[1] < seg_len:
                return []
            prefix_slice = codepoints[:, :seg_len]
            if mask.all():
                matches = exact_len & (prefix_slice == kernel.unsqueeze(0)).all(dim=1)
            else:
                diff = prefix_slice[:, mask] - kernel[mask].unsqueeze(0)
                matches = exact_len & (diff == 0).all(dim=1)
            return matches.nonzero(as_tuple=True)[0].tolist()
        result_mask = torch.ones(V, dtype=torch.bool, device=codepoints.device)
        current_end_pos = None
        for seg in plan.segments:
            if seg.segment_type == 'PREFIX':
                seg_mask = match_prefix(codepoints, lengths, seg)
                result_mask &= seg_mask
                current_end_pos = torch.full((V,), len(seg.codepoints), dtype=torch.long, device=codepoints.device)
            elif seg.segment_type == 'SUFFIX':
                seg_mask = match_suffix(codepoints, lengths, seg)
                if current_end_pos is not None:
                    suffix_start = (lengths - len(seg.codepoints)).clamp(min=0)
                    seg_mask &= suffix_start >= current_end_pos
                result_mask &= seg_mask
            elif seg.segment_type == 'SUBSTRING':
                seg_mask, end_pos = match_substring(codepoints, lengths, seg, min_start=current_end_pos)
                result_mask &= seg_mask
                current_end_pos = end_pos
        return result_mask.nonzero(as_tuple=True)[0].tolist()
finally:
    system.watchdog.stop()
    system.exit_sandbox()