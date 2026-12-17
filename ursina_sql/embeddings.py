"""
embeddings.py — Embedding Bridge for SIMILAR/AROUND operators.

Provides text-to-embedding and cosine similarity using a configurable
HuggingFace model. Default: lightonai/modernbert-embed-large.

Configuration via environment variable:
    URSINASQL_LLM_BACKEND=lightonai/modernbert-embed-large

Usage:
    from embeddings import compute_similarity, compute_proximity
"""

import os
import torch
import logging
from typing import Optional

__version__ = "0.7.0-beta"
__all__ = ["compute_similarity", "compute_proximity", "get_backend_name"]

logger = logging.getLogger(__name__)

# --- Configuration ---
_DEFAULT_BACKEND = "lightonai/modernbert-embed-large"
_BACKEND_NAME = os.getenv("URSINASQL_LLM_BACKEND", _DEFAULT_BACKEND)

# Lazy-loaded globals
_model = None
_tokenizer = None
_device = None


def get_backend_name() -> str:
    """Return the configured embedding backend name."""
    try:
        from ursinas_core.embeddings import ModelRegistry
        return ModelRegistry.get_default_name()
    except Exception:
        return _BACKEND_NAME


def _ensure_model():
    """Lazily load the embedding model and tokenizer."""
    global _model, _tokenizer, _device
    if _model is not None:
        return

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise ImportError(
            "SEC-3: The 'transformers' package is required for SIMILAR/AROUND operators. "
            "Install it with: pip install transformers\n"
            f"Configured backend: {_BACKEND_NAME}"
        )

    logger.info("Loading embedding model: %s", _BACKEND_NAME)
    _device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        _tokenizer = AutoTokenizer.from_pretrained(_BACKEND_NAME)
        _model = AutoModel.from_pretrained(_BACKEND_NAME).to(_device)
        _model.eval()
        logger.info("Embedding model loaded on %s", _device)
    except Exception as e:
        raise RuntimeError(
            f"SEC-3: Failed to load embedding model '{_BACKEND_NAME}'. "
            f"Check URSINASQL_LLM_BACKEND env var and network access. Error: {e}"
        ) from e


def _embed_texts(texts: list[str]) -> torch.Tensor:
    """Embed a list of text strings. Returns (N, D) tensor of embeddings."""
    try:
        from ursinas_core.embeddings import ModelRegistry
        provider = ModelRegistry.get()
        target_device = "cuda" if torch.cuda.is_available() else "cpu"
        return provider.embed_texts(texts).to(target_device)
    except Exception:
        _ensure_model()
        
        encoded = _tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(_device)

        with torch.no_grad():
            outputs = _model(**encoded)

        # Use CLS token or mean pooling depending on model
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            embeddings = outputs.pooler_output
        else:
            # Mean pooling over token embeddings
            token_embs = outputs.last_hidden_state
            attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
            embeddings = (token_embs * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)

        # Normalize for cosine similarity
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        return embeddings


def compute_similarity(
    column_data: torch.Tensor,
    target_str: str,
    weight: float = 1.0,
    column_labels: Optional[list[str]] = None,
) -> torch.Tensor:
    """Compute fuzzy similarity scores between column values and a target string.
    
    For the SIMILAR operator. Converts column data to text, embeds both the 
    column values and target, then computes cosine similarity.
    
    Args:
        column_data: (N,) or (N,1) tensor of values to compare
        target_str: The target string/pattern to compare against
        weight: Multiplier for the similarity score
        column_labels: Optional text labels for the column values
        
    Returns:
        (N, 1) tensor of similarity scores in [0, weight]
    """
    n = column_data.shape[0]

    # Convert tensor values to text for embedding
    if column_labels is not None and len(column_labels) == n:
        texts = column_labels
    else:
        # Convert numeric tensor values to string representations
        flat = column_data.reshape(-1).cpu().tolist()
        texts = [str(v) for v in flat]

    # Embed target + all column values in one batch
    all_texts = [target_str] + texts
    all_embeds = _embed_texts(all_texts)

    target_embed = all_embeds[0:1]  # (1, D)
    column_embeds = all_embeds[1:]  # (N, D)

    # Cosine similarity (embeddings are already normalized)
    scores = torch.mm(column_embeds, target_embed.T)  # (N, 1)

    # Map from [-1, 1] to [0, 1] and apply weight
    scores = ((scores + 1.0) / 2.0) * weight

    return scores.to(column_data.device)


def compute_proximity(
    column_data: torch.Tensor,
    target_str: str,
    column_labels: Optional[list[str]] = None,
) -> torch.Tensor:
    """Compute sequence proximity scores for the AROUND operator.
    
    Similar to compute_similarity but without weight scaling.
    Measures how "close" each value is to the target in embedding space.
    
    Args:
        column_data: (N,) or (N,1) tensor of values
        target_str: The target to measure proximity to
        column_labels: Optional text labels for the column values
        
    Returns:
        (N, 1) tensor of proximity scores in [0, 1]
    """
    return compute_similarity(column_data, target_str, weight=1.0, column_labels=column_labels)

def compute_dynamic_cron(
    column_data: torch.Tensor,
    target_str: str,
    fstr_kwargs: dict
) -> torch.Tensor:
    """Evaluates a dynamic crontab string using tensor operations for AROUND.
    Returns boolean mask (0.0 or 1.0) indicating whether timestamps match the cron schedule.
    """
    ts = column_data.to(torch.int64).reshape(-1, 1)
    
    # Calculate UTC time components purely with tensor math
    minute = (ts // 60) % 60
    hour = (ts // 3600) % 24
    dow = ((ts // 86400) + 4) % 7  # 0=Sunday, 1=Monday, etc (in standard python, but let's align with 0=Sunday)
    
    # Extract date components via fast Fliegel & Van Flandern algorithm
    Z = ts // 86400 + 719468
    era = (Z >= 0).long() * (Z // 146097) + (Z < 0).long() * ((Z - 146096) // 146097)
    doe = Z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    dom = doy - (153 * mp + 2) // 5 + 1
    m = mp + torch.where(mp < 10, 3, -9)
    # dom is 1-indexed (1-31), m is 1-indexed (1-12)

    fields = target_str.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Invalid cron string: {target_str}")

    vals = [minute, hour, dom, m, dow]
    mask = torch.ones_like(ts, dtype=torch.bool)
    
    import re
    
    def parse_field(field_str, current_val):
        nonlocal mask
        if field_str == '*':
            return
            
        m_step = re.match(r'\*/\{([A-Za-z0-9_]+)\}', field_str)
        if m_step:
            var = m_step.group(1)
            t = fstr_kwargs.get(var)
            if t is not None:
                t = t.reshape(-1, 1).to(torch.int64)
                cond = (t > 0) & ((current_val % t.clamp_min(1)) == 0)
                mask &= cond
            return

        m_range = re.match(r'\{([A-Za-z0-9_]+)\}-\{([A-Za-z0-9_]+)\}', field_str)
        if m_range:
            v1, v2 = m_range.groups()
            t1 = fstr_kwargs.get(v1)
            t2 = fstr_kwargs.get(v2)
            if t1 is not None and t2 is not None:
                t1 = t1.reshape(-1, 1).to(torch.int64)
                t2 = t2.reshape(-1, 1).to(torch.int64)
                cond = (current_val >= t1) & (current_val <= t2)
                mask &= cond
            return
            
        if ',' in field_str and '{' in field_str:
            parts = field_str.split(',')
            cond = torch.zeros_like(ts, dtype=torch.bool)
            has_valid = False
            for p in parts:
                m_var = re.match(r'\{([A-Za-z0-9_]+)\}', p)
                if m_var:
                    var = m_var.group(1)
                    t = fstr_kwargs.get(var)
                    if t is not None:
                        t = t.reshape(-1, 1).to(torch.int64)
                        cond |= (current_val == t)
                        has_valid = True
                elif p.isdigit():
                    cond |= (current_val == int(p))
                    has_valid = True
            if has_valid:
                mask &= cond
            return
            
        m_exact = re.match(r'^\{([A-Za-z0-9_]+)\}$', field_str)
        if m_exact:
            var = m_exact.group(1)
            t = fstr_kwargs.get(var)
            if t is not None:
                t = t.reshape(-1, 1).to(torch.int64)
                cond = (current_val == t)
                mask &= cond
            return
            
        # fallback simple static numbers (if users mix dynamic and static like 9-17)
        if '-' in field_str and not '{' in field_str:
            v1, v2 = field_str.split('-')
            if v1.isdigit() and v2.isdigit():
                mask &= (current_val >= int(v1)) & (current_val <= int(v2))
        elif ',' in field_str and not '{' in field_str:
            parts = field_str.split(',')
            cond = torch.zeros_like(ts, dtype=torch.bool)
            for p in parts:
                if p.isdigit():
                    cond |= (current_val == int(p))
            mask &= cond
        elif field_str.startswith('*/') and field_str[2:].isdigit():
            step = int(field_str[2:])
    _ensure_model()
    
    encoded = _tokenizer(
        texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
    ).to(_device)

    with torch.no_grad():
        outputs = _model(**encoded)

    # Use CLS token or mean pooling depending on model
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        embeddings = outputs.pooler_output
    else:
        # Mean pooling over token embeddings
        token_embs = outputs.last_hidden_state
        attention_mask = encoded["attention_mask"].unsqueeze(-1).float()
        embeddings = (token_embs * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)

    # Normalize for cosine similarity
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings


def compute_similarity(
    column_data: torch.Tensor,
    target_str: str,
    weight: float = 1.0,
    column_labels: Optional[list[str]] = None,
) -> torch.Tensor:
    """Compute fuzzy similarity scores between column values and a target string.
    
    For the SIMILAR operator. Converts column data to text, embeds both the 
    column values and target, then computes cosine similarity.
    
    Args:
        column_data: (N,) or (N,1) tensor of values to compare
        target_str: The target string/pattern to compare against
        weight: Multiplier for the similarity score
        column_labels: Optional text labels for the column values
        
    Returns:
        (N, 1) tensor of similarity scores in [0, weight]
    """
    n = column_data.shape[0]

    # Convert tensor values to text for embedding
    if column_labels is not None and len(column_labels) == n:
        texts = column_labels
    else:
        # Convert numeric tensor values to string representations
        flat = column_data.reshape(-1).cpu().tolist()
        texts = [str(v) for v in flat]

    # Embed target + all column values in one batch
    all_texts = [target_str] + texts
    all_embeds = _embed_texts(all_texts)

    target_embed = all_embeds[0:1]  # (1, D)
    column_embeds = all_embeds[1:]  # (N, D)

    # Cosine similarity (embeddings are already normalized)
    scores = torch.mm(column_embeds, target_embed.T)  # (N, 1)

    # Map from [-1, 1] to [0, 1] and apply weight
    scores = ((scores + 1.0) / 2.0) * weight

    return scores.to(column_data.device)


def compute_proximity(
    column_data: torch.Tensor,
    target_str: str,
    column_labels: Optional[list[str]] = None,
) -> torch.Tensor:
    """Compute sequence proximity scores for the AROUND operator.
    
    Similar to compute_similarity but without weight scaling.
    Measures how "close" each value is to the target in embedding space.
    
    Args:
        column_data: (N,) or (N,1) tensor of values
        target_str: The target to measure proximity to
        column_labels: Optional text labels for the column values
        
    Returns:
        (N, 1) tensor of proximity scores in [0, 1]
    """
    return compute_similarity(column_data, target_str, weight=1.0, column_labels=column_labels)

def compute_dynamic_cron(
    column_data: torch.Tensor,
    target_str: str,
    fstr_kwargs: dict
) -> torch.Tensor:
    """Evaluates a dynamic crontab string using tensor operations for AROUND.
    Returns boolean mask (0.0 or 1.0) indicating whether timestamps match the cron schedule.
    """
    ts = column_data.to(torch.int64).reshape(-1, 1)
    
    # Calculate UTC time components purely with tensor math
    minute = (ts // 60) % 60
    hour = (ts // 3600) % 24
    dow = ((ts // 86400) + 4) % 7  # 0=Sunday, 1=Monday, etc (in standard python, but let's align with 0=Sunday)
    
    # Extract date components via fast Fliegel & Van Flandern algorithm
    Z = ts // 86400 + 719468
    era = (Z >= 0).long() * (Z // 146097) + (Z < 0).long() * ((Z - 146096) // 146097)
    doe = Z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    dom = doy - (153 * mp + 2) // 5 + 1
    m = mp + torch.where(mp < 10, 3, -9)
    # dom is 1-indexed (1-31), m is 1-indexed (1-12)

    fields = target_str.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Invalid cron string: {target_str}")

    vals = [minute, hour, dom, m, dow]
    mask = torch.ones_like(ts, dtype=torch.bool)
    
    import re
    
    def parse_field(field_str, current_val):
        nonlocal mask
        if field_str == '*':
            return
            
        m_step = re.match(r'\*/\{([A-Za-z0-9_]+)\}', field_str)
        if m_step:
            var = m_step.group(1)
            t = fstr_kwargs.get(var)
            if t is not None:
                t = t.reshape(-1, 1).to(torch.int64)
                cond = (t > 0) & ((current_val % t.clamp_min(1)) == 0)
                mask &= cond
            return

        m_range = re.match(r'\{([A-Za-z0-9_]+)\}-\{([A-Za-z0-9_]+)\}', field_str)
        if m_range:
            v1, v2 = m_range.groups()
            t1 = fstr_kwargs.get(v1)
            t2 = fstr_kwargs.get(v2)
            if t1 is not None and t2 is not None:
                t1 = t1.reshape(-1, 1).to(torch.int64)
                t2 = t2.reshape(-1, 1).to(torch.int64)
                cond = (current_val >= t1) & (current_val <= t2)
                mask &= cond
            return
            
        if ',' in field_str and '{' in field_str:
            parts = field_str.split(',')
            cond = torch.zeros_like(ts, dtype=torch.bool)
            has_valid = False
            for p in parts:
                m_var = re.match(r'\{([A-Za-z0-9_]+)\}', p)
                if m_var:
                    var = m_var.group(1)
                    t = fstr_kwargs.get(var)
                    if t is not None:
                        t = t.reshape(-1, 1).to(torch.int64)
                        cond |= (current_val == t)
                        has_valid = True
                elif p.isdigit():
                    cond |= (current_val == int(p))
                    has_valid = True
            if has_valid:
                mask &= cond
            return
            
        m_exact = re.match(r'^\{([A-Za-z0-9_]+)\}$', field_str)
        if m_exact:
            var = m_exact.group(1)
            t = fstr_kwargs.get(var)
            if t is not None:
                t = t.reshape(-1, 1).to(torch.int64)
                cond = (current_val == t)
                mask &= cond
            return
            
        # fallback simple static numbers (if users mix dynamic and static like 9-17)
        if '-' in field_str and not '{' in field_str:
            v1, v2 = field_str.split('-')
            if v1.isdigit() and v2.isdigit():
                mask &= (current_val >= int(v1)) & (current_val <= int(v2))
        elif ',' in field_str and not '{' in field_str:
            parts = field_str.split(',')
            cond = torch.zeros_like(ts, dtype=torch.bool)
            for p in parts:
                if p.isdigit():
                    cond |= (current_val == int(p))
            mask &= cond
        elif field_str.startswith('*/') and field_str[2:].isdigit():
            step = int(field_str[2:])
            if step > 0:
                mask &= ((current_val % step) == 0)
        elif field_str.isdigit():
            mask &= (current_val == int(field_str))

    for field_str, current_val in zip(fields, vals):
        parse_field(field_str, current_val)
        
    # Multiply by (column_data * 0.0 + 1.0) to preserve gradient flow in SSA engine
    grad_preserver = (column_data * 0.0 + 1.0)
    for v in fstr_kwargs.values():
        if isinstance(v, torch.Tensor):
            grad_preserver = grad_preserver * (v * 0.0 + 1.0)
            
    return mask.to(torch.float32) * grad_preserver
