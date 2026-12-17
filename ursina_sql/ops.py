"""
ops.py — Plugin registry for custom UrsinaSQL operators.

Users register custom PyTorch-compatible functions here, and the transpiler
automatically picks them up via exp.Anonymous (standard SQL function-call syntax).
"""

import torch
from typing import Callable, Dict, Any, Optional, List

from .fol_types import (
    fol_and as _fol_and,
    fol_cast_to_bool as _fol_cast_to_bool,
    fol_cast_to_fuzzy as _fol_cast_to_fuzzy,
    fol_iff as _fol_iff,
    fol_implies as _fol_implies,
    fol_not as _fol_not,
    fol_not_false as _fol_not_false,
    fol_not_true as _fol_not_true,
    fol_or as _fol_or,
    fol_quant_agg_tensor as _fol_quant_agg_tensor,
    fol_smooth_cmp as _fol_smooth_cmp,
    infer_fol_sem_type as _infer_fol_sem_type,
    _is_crisp_boolean_operand,
    tag_fol_result,
)

__version__ = "0.7.0-beta"
__all__ = [
    "register",
    "get",
    "is_registered",
    "list_ops",
    "reset",
    "tag_fol_result",
    "dispatch_fol_unary",
    "dispatch_fol_binary",
    "dispatch_fol_cast_fuzzy",
    "dispatch_fol_cast_bool",
    "dispatch_fol_smooth_cmp",
    "dispatch_fol_isin",
    "dispatch_fol_domain_hinge",
    "dispatch_fol_assert_domain",
    "dispatch_fol_tuple_in",
    "dispatch_fol_not_true",
    "dispatch_fol_not_false",
    "dispatch_fol_if",
    "dispatch_fol_exists_cmp",
    "dispatch_fol_non_empty",
    "dispatch_fol_quant_pairs",
    "dispatch_fol_quant_agg",
    "dispatch_fol_quant_global",
    "dispatch_fol_const_mask",
    "dispatch_fol_inner_join",
]

# ---------------------------------------------------------------------------
# Phase 2 Built-in Domain & Relation Tensor Helpers
# ---------------------------------------------------------------------------


def _to_tensor_on(val: Any, ref: Optional[torch.Tensor] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(dtype=dtype) if val.dtype != dtype and dtype is not None else val
    device = ref.device if isinstance(ref, torch.Tensor) else None
    if isinstance(val, (list, tuple)):
        return torch.tensor(val, dtype=dtype, device=device)
    return torch.tensor(float(val), dtype=dtype, device=device)


def _fol_isin(x: Any, values: Any) -> torch.Tensor:
    tx = _to_tensor_on(x, dtype=torch.float32)
    tv = _to_tensor_on(values, ref=tx, dtype=tx.dtype).reshape(-1)
    if tv.numel() == 0:
        return torch.zeros_like(tx, dtype=torch.bool)
    return torch.isin(tx, tv)


def _fol_domain_hinge(x: Any, lo: Any, hi: Any, weight: Any = 1.0) -> torch.Tensor:
    tx = _to_tensor_on(x, dtype=torch.float32)
    tlo = _to_tensor_on(lo, ref=tx, dtype=torch.float32)
    thi = _to_tensor_on(hi, ref=tx, dtype=torch.float32)
    tw = _to_tensor_on(weight, ref=tx, dtype=torch.float32)
    violation = torch.relu(tlo - tx).pow(2) + torch.relu(tx - thi).pow(2)
    return violation.mean() * tw


def _fol_assert_domain(
    table_val: Any,
    mask_val: Any,
    table_name: str,
    col_name: str,
    domain_name: str,
) -> Any:
    if isinstance(mask_val, torch.Tensor):
        mask_bool = (mask_val > 0.5) if mask_val.is_floating_point() else mask_val.bool()
    else:
        mask_bool = torch.as_tensor(mask_val).bool()
    flat = mask_bool.reshape(-1)
    if flat.numel() > 0 and not bool(torch.all(flat).item()):
        from .fol_domains import DomainViolationError

        bad_idx = torch.nonzero(~flat, as_tuple=False).reshape(-1).detach().cpu().tolist()
        raise DomainViolationError(
            table_name=str(table_name),
            column_name=str(col_name),
            domain_name=str(domain_name),
            violating_indices=bad_idx,
        )
    return table_val


def _fol_tuple_in(rel_val: Any, *args: Any) -> torch.Tensor:
    rel_t = _to_tensor_on(rel_val, dtype=torch.float32)
    if rel_t.ndim == 1:
        rel_2d = rel_t.unsqueeze(1) if len(args) == 1 else rel_t.unsqueeze(0)
    else:
        rel_2d = rel_t

    arg_tensors: List[torch.Tensor] = []
    batch_n = 1
    for a in args:
        at = _to_tensor_on(a, ref=rel_2d, dtype=rel_2d.dtype)
        if at.ndim == 0:
            at = at.view(1, 1)
        elif at.ndim == 1:
            at = at.unsqueeze(1)
        elif at.ndim > 2:
            at = at.reshape(at.shape[0], -1)
        if at.shape[0] > 1:
            batch_n = at.shape[0]
        arg_tensors.append(at[:, 0:1])

    if rel_2d.numel() == 0 or rel_2d.shape[0] == 0:
        return torch.zeros((batch_n,), dtype=torch.bool, device=rel_2d.device)

    k = len(arg_tensors)
    if rel_2d.shape[1] != k:
        raise ValueError(f"Relation arity mismatch: expected {rel_2d.shape[1]} columns, got {k} argument(s).")

    # Vectorized O(N * M) exact tuple membership in PyTorch with zero loops/locks
    match: Optional[torch.Tensor] = None
    for j, at in enumerate(arg_tensors):
        aj = at.expand(batch_n, 1) if at.shape[0] == 1 and batch_n > 1 else at
        rj = rel_2d[:, j].unsqueeze(0)
        eq_j = torch.eq(aj, rj)
        match = eq_j if match is None else torch.logical_and(match, eq_j)
    assert match is not None
    return match.any(dim=1)


# ---------------------------------------------------------------------------
# Phase 3 Built-in Connective & Witness Ops
# ---------------------------------------------------------------------------

_CMP_OP_FNS = {
    "eq": torch.eq,
    "neq": torch.ne,
    "gt": torch.gt,
    "gte": torch.ge,
    "lt": torch.lt,
    "lte": torch.le,
}


def _align_if_branch(val: Any, ref: torch.Tensor, target_ndim: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=ref.device)
    elif isinstance(val, bool):
        t = torch.tensor(val, dtype=torch.bool, device=ref.device)
    elif val is None:
        t = torch.tensor(float("nan"), dtype=torch.float32, device=ref.device)
    else:
        t = torch.tensor(float(val), dtype=torch.float32, device=ref.device)
    if target_ndim == 1 and t.ndim == 2 and t.shape[1] == 1:
        t = t.squeeze(1)
    elif target_ndim == 2 and t.ndim == 1:
        t = t.unsqueeze(1)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    return t


def _fol_if(cond: Any, true_val: Any, false_val: Any) -> torch.Tensor:
    ref: Optional[torch.Tensor] = next((v for v in (cond, true_val, false_val) if isinstance(v, torch.Tensor)), None)
    if ref is None:
        ref = torch.tensor(0.0, dtype=torch.float32)

    all_t = [v for v in (cond, true_val, false_val) if isinstance(v, torch.Tensor)]
    max_width = max((t.shape[1] if t.ndim == 2 else 1) for t in all_t) if all_t else 1
    has_1d = any(t.ndim == 1 for t in all_t)
    target_ndim = 2 if (max_width > 1 or (all_t and not has_1d and any(t.ndim == 2 for t in all_t))) else 1

    ct = _align_if_branch(cond, ref, target_ndim)
    cbool = (ct > 0.5) if ct.is_floating_point() else ct.bool()

    both_bool = (
        (isinstance(true_val, bool) or (isinstance(true_val, torch.Tensor) and true_val.dtype == torch.bool))
        and (isinstance(false_val, bool) or (isinstance(false_val, torch.Tensor) and false_val.dtype == torch.bool))
    )
    out_dtype = torch.bool if both_bool else torch.float32
    tt = _align_if_branch(true_val, ref, target_ndim, dtype=out_dtype)
    ft = _align_if_branch(false_val, ref, target_ndim, dtype=out_dtype)
    return torch.where(cbool, tt, ft)


def _fol_exists_cmp(rel_val: Any, ops_spec: str, *args: Any) -> torch.Tensor:
    rel_t = _to_tensor_on(rel_val, dtype=torch.float32)
    if rel_t.ndim == 1:
        rel_2d = rel_t.unsqueeze(1) if len(args) == 1 else rel_t.unsqueeze(0)
    else:
        rel_2d = rel_t

    op_codes = [c.strip().lower() for c in str(ops_spec).split(",") if c.strip()]
    arg_tensors: List[torch.Tensor] = []
    batch_n = 1
    for a in args:
        at = _to_tensor_on(a, ref=rel_2d, dtype=rel_2d.dtype)
        if at.ndim == 0:
            at = at.view(1, 1)
        elif at.ndim == 1:
            at = at.unsqueeze(1)
        elif at.ndim > 2:
            at = at.reshape(at.shape[0], -1)
        if at.shape[0] > 1:
            batch_n = at.shape[0]
        arg_tensors.append(at[:, 0:1])

    if rel_2d.numel() == 0 or rel_2d.shape[0] == 0:
        return torch.zeros((batch_n,), dtype=torch.bool, device=rel_2d.device)

    k = len(arg_tensors)
    if rel_2d.shape[1] != k or len(op_codes) != k:
        raise ValueError(
            f"Existential comparison arity mismatch: rel_cols={rel_2d.shape[1]}, ops={len(op_codes)}, args={k}."
        )

    match: Optional[torch.Tensor] = None
    for j, (at, op_code) in enumerate(zip(arg_tensors, op_codes)):
        cmp_fn = _CMP_OP_FNS.get(op_code)
        if cmp_fn is None:
            raise ValueError(f"Unsupported comparison operator '{op_code}' in FOL_EXISTS_CMP.")
        aj = at.expand(batch_n, 1) if at.shape[0] == 1 and batch_n > 1 else at
        rj = rel_2d[:, j].unsqueeze(0)
        cond_j = cmp_fn(rj, aj)
        match = cond_j if match is None else torch.logical_and(match, cond_j)
    assert match is not None
    return match.any(dim=1)


def _fol_non_empty(rel_val: Any) -> torch.Tensor:
    rel_t = _to_tensor_on(rel_val, dtype=torch.float32)
    is_non_empty = bool(rel_t.ndim >= 1 and rel_t.shape[0] > 0)
    return torch.tensor(is_non_empty, dtype=torch.bool, device=rel_t.device)


def _fol_remap_str_codes(codes: Any, lut_vals: Any) -> torch.Tensor:
    ct = _to_tensor_on(codes, dtype=torch.float32).reshape(-1)
    if isinstance(lut_vals, str):
        parsed = [float(x) for x in lut_vals.strip().strip("'\"").split(",") if x.strip()]
        lut = torch.tensor(parsed, dtype=ct.dtype, device=ct.device)
    else:
        lut = _to_tensor_on(lut_vals, ref=ct, dtype=ct.dtype).reshape(-1)
    if lut.numel() == 0:
        return ct
    idx = ct.long()
    valid = (idx >= 0) & (idx < lut.numel())
    safe_idx = torch.where(valid, idx, torch.zeros_like(idx))
    fallback = torch.full_like(ct, -999999.0)
    return torch.where(valid, lut[safe_idx], fallback)


def _fol_quant_pairs(outer_val: Any, inner_val: Any, ops_spec: str, *key_vals: Any) -> torch.Tensor:
    ot = _to_tensor_on(outer_val, dtype=torch.float32)
    it = _to_tensor_on(inner_val, ref=ot, dtype=ot.dtype)
    if ot.ndim == 1:
        ot = ot.unsqueeze(1)
    elif ot.ndim > 2:
        ot = ot.reshape(ot.shape[0], -1)
    if it.ndim == 1:
        it = it.unsqueeze(1)
    elif it.ndim > 2:
        it = it.reshape(it.shape[0], -1)

    n_rows = ot.shape[0]
    m_rows = it.shape[0]
    total_w = 1 + ot.shape[1] + it.shape[1]
    if n_rows == 0 or m_rows == 0:
        return torch.zeros((0, total_w), dtype=ot.dtype, device=ot.device)

    spec_clean = str(ops_spec).strip().strip("'\"")
    op_codes = [c.strip().lower() for c in spec_clean.split(",") if c.strip()]
    if not op_codes:
        oi = torch.arange(n_rows, device=ot.device).repeat_interleave(m_rows)
        ii = torch.arange(m_rows, device=ot.device).repeat(n_rows)
        return torch.cat([oi.to(dtype=ot.dtype).unsqueeze(1), ot[oi], it[ii]], dim=1)

    k = len(op_codes)
    if len(key_vals) != 2 * k:
        raise ValueError(f"FOL_QUANT_PAIRS key arity mismatch: ops={k}, keys={len(key_vals)}.")

    o_keys: List[torch.Tensor] = []
    i_keys: List[torch.Tensor] = []
    for j in range(k):
        ok = _to_tensor_on(key_vals[j], ref=ot, dtype=ot.dtype).reshape(-1)
        if ok.numel() == 1 and n_rows > 1:
            ok = ok.expand(n_rows)
        ik = _to_tensor_on(key_vals[k + j], ref=ot, dtype=ot.dtype).reshape(-1)
        if ik.numel() == 1 and m_rows > 1:
            ik = ik.expand(m_rows)
        o_keys.append(ok)
        i_keys.append(ik)

    chunk_rows = 512 if (n_rows * m_rows) > 4_000_000 else n_rows
    oi_parts: List[torch.Tensor] = []
    ii_parts: List[torch.Tensor] = []
    for start in range(0, n_rows, max(1, chunk_rows)):
        end = min(n_rows, start + max(1, chunk_rows))
        match: Optional[torch.Tensor] = None
        for j, op_code in enumerate(op_codes):
            cmp_fn = _CMP_OP_FNS.get(op_code)
            if cmp_fn is None:
                raise ValueError(f"Unsupported quantifier join operator '{op_code}' in FOL_QUANT_PAIRS.")
            c = cmp_fn(o_keys[j][start:end].unsqueeze(1), i_keys[j].unsqueeze(0))
            match = c if match is None else torch.logical_and(match, c)
        assert match is not None
        loc_o, loc_i = torch.nonzero(match, as_tuple=True)
        oi_parts.append(loc_o + start)
        ii_parts.append(loc_i)

    oi = torch.cat(oi_parts, dim=0) if len(oi_parts) > 1 else oi_parts[0]
    ii = torch.cat(ii_parts, dim=0) if len(ii_parts) > 1 else ii_parts[0]
    if oi.numel() == 0:
        return torch.zeros((0, total_w), dtype=ot.dtype, device=ot.device)
    return torch.cat([oi.to(dtype=ot.dtype).unsqueeze(1), ot[oi], it[ii]], dim=1)


def _fol_inner_join(left_val: Any, right_val: Any, *key_vals: Any) -> torch.Tensor:
    """Vectorized many-to-many inner equijoin preserving duplicate keys and autograd."""
    lt = _to_tensor_on(left_val, dtype=None)
    if not lt.is_floating_point():
        lt = lt.to(dtype=torch.float32)
    rt = _to_tensor_on(right_val, ref=lt, dtype=None)
    if not rt.is_floating_point():
        rt = rt.to(dtype=torch.float32)
    out_dtype = torch.promote_types(lt.dtype, rt.dtype)
    lt = lt.to(dtype=out_dtype)
    rt = rt.to(dtype=out_dtype)

    if lt.ndim == 0:
        lt = lt.view(1, 1)
    elif lt.ndim == 1:
        lt = lt.unsqueeze(1)
    elif lt.ndim > 2:
        lt = lt.reshape(lt.shape[0], -1)
    if rt.ndim == 0:
        rt = rt.view(1, 1)
    elif rt.ndim == 1:
        rt = rt.unsqueeze(1)
    elif rt.ndim > 2:
        rt = rt.reshape(rt.shape[0], -1)

    n_rows = lt.shape[0]
    m_rows = rt.shape[0]
    total_w = lt.shape[1] + rt.shape[1]
    if n_rows == 0 or m_rows == 0:
        return torch.empty((0, total_w), dtype=out_dtype, device=lt.device)

    k = len(key_vals) // 2
    if len(key_vals) != 2 * k:
        raise ValueError(f"FOL_INNER_JOIN key arity mismatch: keys={len(key_vals)}.")
    if k == 0:
        li = torch.arange(n_rows, device=lt.device).repeat_interleave(m_rows)
        ri = torch.arange(m_rows, device=lt.device).repeat(n_rows)
        return torch.cat([lt[li], rt[ri]], dim=1)

    l_keys: List[torch.Tensor] = []
    r_keys: List[torch.Tensor] = []
    for j in range(k):
        lk = _to_tensor_on(key_vals[j], ref=lt, dtype=torch.float64).reshape(-1)
        if lk.device != lt.device:
            lk = lk.to(device=lt.device)
        if lk.numel() == 1 and n_rows > 1:
            lk = lk.expand(n_rows)
        rk = _to_tensor_on(key_vals[k + j], ref=lt, dtype=torch.float64).reshape(-1)
        if rk.device != lt.device:
            rk = rk.to(device=lt.device)
        if rk.numel() == 1 and m_rows > 1:
            rk = rk.expand(m_rows)
        l_keys.append(lk)
        r_keys.append(rk)

    chunk_rows = 512 if (n_rows * m_rows) > 4_000_000 else n_rows
    li_parts: List[torch.Tensor] = []
    ri_parts: List[torch.Tensor] = []
    for start in range(0, n_rows, max(1, chunk_rows)):
        end = min(n_rows, start + max(1, chunk_rows))
        cur_n = end - start
        match = torch.ones((cur_n, m_rows), dtype=torch.bool, device=lt.device)
        for j in range(k):
            match &= (l_keys[j][start:end].unsqueeze(1) == r_keys[j].unsqueeze(0))
        loc_l, loc_r = torch.nonzero(match, as_tuple=True)
        if loc_l.numel() > 0:
            li_parts.append(loc_l + start)
            ri_parts.append(loc_r)

    if not li_parts:
        return torch.empty((0, total_w), dtype=out_dtype, device=lt.device)
    li = torch.cat(li_parts, dim=0) if len(li_parts) > 1 else li_parts[0]
    ri = torch.cat(ri_parts, dim=0) if len(ri_parts) > 1 else ri_parts[0]
    return torch.cat([lt[li], rt[ri]], dim=1)


def _fol_quant_agg(
    outer_val: Any,
    oid_val: Any,
    qval: Any,
    quant_kind: str,
    is_fuzzy: Any,
    agg_mode: str = "pmean",
    agg_p: float = 2.0,
    agg_tau: float = 0.2,
) -> torch.Tensor:
    ot = _to_tensor_on(outer_val, dtype=torch.float32)
    n_out = ot.shape[0] if ot.ndim >= 1 else 1
    return _fol_quant_agg_tensor(
        n_out,
        oid_val,
        qval,
        str(quant_kind),
        bool(int(is_fuzzy) if not isinstance(is_fuzzy, bool) else is_fuzzy),
        str(agg_mode),
        float(agg_p),
        float(agg_tau),
    )


def _fol_quant_global(
    outer_val: Any,
    qval: Any,
    quant_kind: str,
    is_fuzzy: Any,
    agg_mode: str = "pmean",
    agg_p: float = 2.0,
    agg_tau: float = 0.2,
) -> torch.Tensor:
    ot = _to_tensor_on(outer_val, dtype=torch.float32)
    n_out = ot.shape[0] if ot.ndim >= 1 else 1
    qv = _to_tensor_on(qval, ref=ot, dtype=None).reshape(-1)
    oid = torch.zeros((qv.numel(),), dtype=torch.long, device=qv.device)
    scalar_res = _fol_quant_agg_tensor(
        1,
        oid,
        qv,
        str(quant_kind),
        bool(int(is_fuzzy) if not isinstance(is_fuzzy, bool) else is_fuzzy),
        str(agg_mode),
        float(agg_p),
        float(agg_tau),
    )
    if n_out == 0:
        return torch.zeros((0,), dtype=scalar_res.dtype, device=scalar_res.device)
    if n_out == 1:
        return scalar_res
    return scalar_res.expand(n_out)


def _fol_const_mask(rel_val: Any, flag_val: Any) -> torch.Tensor:
    rt = _to_tensor_on(rel_val, dtype=torch.float32)
    m_rows = rt.shape[0] if rt.ndim >= 1 else 1
    b_val = bool(int(flag_val) if not isinstance(flag_val, bool) else flag_val)
    return torch.full((m_rows,), b_val, dtype=torch.bool, device=rt.device)


# ---------------------------------------------------------------------------
# Registry storage
# ---------------------------------------------------------------------------

_OP_REGISTRY: Dict[str, Dict[str, Any]] = {}

_BUILTIN_FOL_OPS: Dict[str, Dict[str, Any]] = {
    "FOL_IMPLIES_PRODUCT": {"fn": lambda a, b: _fol_implies(a, b, "product"), "codegen": None},
    "FOL_IMPLIES_LUKASIEWICZ": {"fn": lambda a, b: _fol_implies(a, b, "lukasiewicz"), "codegen": None},
    "FOL_IMPLIES_GODEL": {"fn": lambda a, b: _fol_implies(a, b, "godel"), "codegen": None},
    "FOL_IFF_PRODUCT": {"fn": lambda a, b: _fol_iff(a, b, "product"), "codegen": None},
    "FOL_IFF_LUKASIEWICZ": {"fn": lambda a, b: _fol_iff(a, b, "lukasiewicz"), "codegen": None},
    "FOL_IFF_GODEL": {"fn": lambda a, b: _fol_iff(a, b, "godel"), "codegen": None},
    "FOL_AND_PRODUCT": {"fn": lambda a, b: _fol_and(a, b, "product"), "codegen": None},
    "FOL_AND_LUKASIEWICZ": {"fn": lambda a, b: _fol_and(a, b, "lukasiewicz"), "codegen": None},
    "FOL_AND_GODEL": {"fn": lambda a, b: _fol_and(a, b, "godel"), "codegen": None},
    "FOL_OR_PRODUCT": {"fn": lambda a, b: _fol_or(a, b, "product"), "codegen": None},
    "FOL_OR_LUKASIEWICZ": {"fn": lambda a, b: _fol_or(a, b, "lukasiewicz"), "codegen": None},
    "FOL_OR_GODEL": {"fn": lambda a, b: _fol_or(a, b, "godel"), "codegen": None},
    "FOL_NOT": {"fn": _fol_not, "codegen": None},
    "FOL_CAST_FUZZY": {"fn": _fol_cast_to_fuzzy, "codegen": None},
    "FOL_CAST_BOOL": {"fn": lambda x, thr=0.5: _fol_cast_to_bool(x, threshold=thr, explicit_threshold=False), "codegen": None},
    "FOL_CAST_BOOL_AT": {"fn": lambda x, thr=0.5: _fol_cast_to_bool(x, threshold=thr, explicit_threshold=True), "codegen": None},
    "FOL_SMOOTH_GT": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "gt", tau), "codegen": None},
    "FOL_SMOOTH_GTE": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "gte", tau), "codegen": None},
    "FOL_SMOOTH_LT": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "lt", tau), "codegen": None},
    "FOL_SMOOTH_LTE": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "lte", tau), "codegen": None},
    "FOL_SMOOTH_EQ": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "eq", tau), "codegen": None},
    "FOL_SMOOTH_NEQ": {"fn": lambda a, b, tau=0.1: _fol_smooth_cmp(a, b, "neq", tau), "codegen": None},
    "FOL_ISIN": {"fn": _fol_isin, "codegen": None},
    "FOL_DOMAIN_HINGE": {"fn": _fol_domain_hinge, "codegen": None},
    "FOL_ASSERT_DOMAIN": {"fn": _fol_assert_domain, "codegen": None},
    "FOL_TUPLE_IN": {"fn": _fol_tuple_in, "codegen": None},
    "FOL_NOT_TRUE": {"fn": lambda x: _fol_not_true(x, three_valued_null=False), "codegen": None},
    "FOL_NOT_FALSE": {"fn": lambda x: _fol_not_false(x, three_valued_null=False), "codegen": None},
    "FOL_NOT_TRUE_3VL": {"fn": lambda x: _fol_not_true(x, three_valued_null=True), "codegen": None},
    "FOL_NOT_FALSE_3VL": {"fn": lambda x: _fol_not_false(x, three_valued_null=True), "codegen": None},
    "FOL_IF": {"fn": _fol_if, "codegen": None},
    "FOL_EXISTS_CMP": {"fn": _fol_exists_cmp, "codegen": None},
    "FOL_NON_EMPTY": {"fn": _fol_non_empty, "codegen": None},
    "FOL_REMAP_STR_CODES": {"fn": _fol_remap_str_codes, "codegen": None},
    "FOL_QUANT_PAIRS": {"fn": _fol_quant_pairs, "codegen": None},
    "FOL_QUANT_AGG": {"fn": _fol_quant_agg, "codegen": None},
    "FOL_QUANT_GLOBAL": {"fn": _fol_quant_global, "codegen": None},
    "FOL_CONST_MASK": {"fn": _fol_const_mask, "codegen": None},
    "FOL_INNER_JOIN": {"fn": _fol_inner_join, "codegen": None},
}


def dispatch_fol_unary(op_name: str, arg: Any) -> Any:
    """Dispatch unary FOL connective across DataFrames, tensors, or scalars."""
    key = op_name.upper()
    sem = _infer_fol_sem_type(arg)
    td = torch.bool if sem == "BOOLEAN" else torch.float32
    if hasattr(arg, "custom_op"):
        res = arg.custom_op(key, [arg])
        return tag_fol_result(res, sem, td)
    entry = get(key)
    if entry is None:
        raise RuntimeError(f"FOL op '{key}' is not registered.")
    return entry["fn"](arg)


def dispatch_fol_binary(op_name: str, left: Any, right: Any) -> Any:
    """Dispatch binary FOL connective across DataFrames, tensors, or scalars."""
    key = op_name.upper()
    sem = _infer_fol_sem_type(left, right)
    td = torch.bool if sem == "BOOLEAN" else torch.float32
    if hasattr(left, "custom_op"):
        res = left.custom_op(key, [left, right])
        return tag_fol_result(res, sem, td)
    if hasattr(right, "custom_op"):
        res = right.custom_op(key, [left, right])
        return tag_fol_result(res, sem, td)
    entry = get(key)
    if entry is None:
        raise RuntimeError(f"FOL op '{key}' is not registered.")
    return entry["fn"](left, right)


def dispatch_fol_cast_fuzzy(inner: Any) -> Any:
    """Dispatch lossless BOOL/NUMERIC -> FUZZY widening."""
    if hasattr(inner, "custom_op"):
        res = inner.custom_op("FOL_CAST_FUZZY", [inner])
        return tag_fol_result(res, "FUZZYMV", torch.float32)
    return _fol_cast_to_fuzzy(inner)


def _is_semantic_fuzzy_operand(operand: Any) -> bool:
    """Return True only when an operand carries explicit FUZZY / FUZZYMV semantics."""
    sem_fn = getattr(operand, "_get_semantic_type", None)
    if callable(sem_fn):
        if str(sem_fn() or "").upper() in ("FUZZYMV", "FUZZY"):
            return True
    cols = getattr(operand, "cols", None) or []
    if len(cols) == 1:
        orig_dtypes = (getattr(operand, "metadata", None) or {}).get("original_dtypes", {}) or {}
        if str(orig_dtypes.get(cols[0], "")).upper() in ("FUZZYMV", "FUZZY"):
            return True
    return False


def dispatch_fol_cast_bool(inner: Any, threshold: Optional[float] = None) -> Any:
    """Dispatch FUZZY -> BOOL alpha-cut, or standard numeric -> torch.bool cast when no AT threshold."""
    if threshold is not None or _is_semantic_fuzzy_operand(inner):
        op_name = "FOL_CAST_BOOL_AT" if threshold is not None else "FOL_CAST_BOOL"
        thr_val = 0.5 if threshold is None else float(threshold)
        if hasattr(inner, "custom_op"):
            res = inner.custom_op(op_name, [inner, thr_val])
            return tag_fol_result(res, "BOOLEAN", torch.bool)
        return _fol_cast_to_bool(inner, threshold=thr_val, explicit_threshold=(threshold is not None))
    if hasattr(inner, "cast_to"):
        res = inner.cast_to("torch.bool")
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    if isinstance(inner, torch.Tensor):
        return inner.bool() if inner.dtype == torch.bool else (inner != 0)
    return bool(inner)


def dispatch_fol_smooth_cmp(op_name: str, lhs: Any, rhs: Any, tau: float) -> Any:
    """Dispatch smooth comparison (lhs <cmp> rhs)::FUZZY AT tau."""
    key = op_name.upper()
    tau_val = float(tau)
    if tau_val <= 0.0:
        raise ValueError(f"Smooth comparison temperature tau must be > 0, got {tau!r}.")
    if hasattr(lhs, "custom_op"):
        res = lhs.custom_op(key, [lhs, rhs, tau_val])
        return tag_fol_result(res, "FUZZYMV", torch.float32)
    if hasattr(rhs, "custom_op"):
        res = rhs.custom_op(key, [lhs, rhs, tau_val])
        return tag_fol_result(res, "FUZZYMV", torch.float32)
    entry = get(key)
    if entry is None:
        raise RuntimeError(f"FOL smooth cmp op '{key}' is not registered.")
    return entry["fn"](lhs, rhs, tau_val)


def dispatch_fol_isin(lhs: Any, rhs: Any) -> Any:
    """Dispatch `lhs IN (SELECT ...)` across DataFrames, tensors, or scalars."""
    if hasattr(lhs, "custom_op"):
        rhs_arg = rhs
        if isinstance(rhs, list) or isinstance(rhs, tuple):
            rhs_arg = rhs
        res = lhs.custom_op("FOL_ISIN", [lhs, rhs_arg])
        if getattr(lhs, "shape", None) is not None and getattr(res, "shape", None) is None:
            res.shape = (lhs.shape[0], 1) if len(lhs.shape) >= 1 else lhs.shape
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    return _fol_isin(lhs, rhs)


def dispatch_fol_domain_hinge(x: Any, lo: Any, hi: Any, weight: Any = 1.0) -> Any:
    """Dispatch differentiable range hinge penalty `FOL_DOMAIN_HINGE(x, lo, hi, weight)`."""
    if hasattr(x, "custom_op"):
        w_arg = weight if hasattr(weight, "custom_op") else float(weight)
        res = x.custom_op("FOL_DOMAIN_HINGE", [x, lo, hi, w_arg])
        res.shape = (1,)
        if getattr(res, "types", None):
            res.types = [torch.float32]
        return res
    return _fol_domain_hinge(x, lo, hi, weight=weight)


def dispatch_fol_assert_domain(
    table_df: Any,
    mask_df: Any,
    table_name: str,
    col_name: str,
    domain_name: str,
) -> Any:
    """Attach strict runtime `DomainViolationError` verification while preserving full DataFrame schema."""
    if hasattr(table_df, "custom_op"):
        res = table_df.custom_op(
            "FOL_ASSERT_DOMAIN",
            [table_df, mask_df, repr(str(table_name)), repr(str(col_name)), repr(str(domain_name))],
        )
        if getattr(table_df, "cols", None):
            res.cols = list(table_df.cols)
            res.columns_dict = {k: i for i, k in enumerate(res.cols)}
        if getattr(table_df, "types", None):
            res.types = list(table_df.types)
            res.type_dict = {
                k: (res.types[i] if i < len(res.types) else torch.float32)
                for i, k in enumerate(res.cols or [])
            }
        res._schema_cache = None
        if getattr(table_df, "metadata", None) is not None:
            res.metadata = dict(table_df.metadata)
        if getattr(table_df, "_col_widths", None):
            res._col_widths = dict(table_df._col_widths)
        if getattr(table_df, "shape", None) is not None:
            res.shape = table_df.shape
        if hasattr(table_df, "_data_tensor") and table_df._data_tensor is not None:
            res._data_tensor = table_df._data_tensor
        if hasattr(table_df, "_mask_tensor"):
            res._mask_tensor = table_df._mask_tensor
        return res
    return _fol_assert_domain(table_df, mask_df, table_name, col_name, domain_name)


def dispatch_fol_tuple_in(rel_df: Any, *args: Any) -> Any:
    """Dispatch relational membership predicate `Rel(a1, ..., ak)` over a materialized relation."""
    resolved_args: List[Any] = []
    rel_meta = getattr(rel_df, "metadata", {}) if hasattr(rel_df, "metadata") else {}
    str_maps = (rel_meta or {}).get("string_mappings", {})
    rel_cols = getattr(rel_df, "cols", []) or []

    for j, a in enumerate(args):
        if isinstance(a, str) and j < len(rel_cols) and rel_cols[j] in str_maps:
            mapping = str_maps[rel_cols[j]]
            try:
                resolved_args.append(float(mapping.index(a) + 1))
            except ValueError:
                resolved_args.append(-999999.0)
        else:
            resolved_args.append(a)

    if hasattr(rel_df, "custom_op"):
        res = rel_df.custom_op("FOL_TUPLE_IN", [rel_df, *resolved_args])
        out_rows = None
        for a in resolved_args:
            sh = getattr(a, "shape", None)
            if sh is not None and len(sh) >= 1 and sh[0] is not None:
                out_rows = sh[0]
                break
        if out_rows is not None:
            res.shape = (out_rows, 1)
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    return _fol_tuple_in(rel_df, *resolved_args)


def dispatch_fol_not_true(arg: Any, three_valued_null: bool = False) -> Any:
    """Dispatch comprehensive NOT TRUE(arg) with optional 3-valued NULL handling."""
    op_name = "FOL_NOT_TRUE_3VL" if three_valued_null else "FOL_NOT_TRUE"
    sem = _infer_fol_sem_type(arg)
    td = torch.bool if sem == "BOOLEAN" else torch.float32
    if hasattr(arg, "custom_op"):
        res = arg.custom_op(op_name, [arg])
        if getattr(arg, "shape", None) is not None and getattr(res, "shape", None) is None:
            res.shape = arg.shape
        return tag_fol_result(res, sem, td)
    return _fol_not_true(arg, three_valued_null=three_valued_null)


def dispatch_fol_not_false(arg: Any, three_valued_null: bool = False) -> Any:
    """Dispatch comprehensive NOT FALSE(arg) with optional 3-valued NULL handling."""
    op_name = "FOL_NOT_FALSE_3VL" if three_valued_null else "FOL_NOT_FALSE"
    sem = _infer_fol_sem_type(arg)
    td = torch.bool if sem == "BOOLEAN" else torch.float32
    if hasattr(arg, "custom_op"):
        res = arg.custom_op(op_name, [arg])
        if getattr(arg, "shape", None) is not None and getattr(res, "shape", None) is None:
            res.shape = arg.shape
        return tag_fol_result(res, sem, td)
    return _fol_not_false(arg, three_valued_null=three_valued_null)


def dispatch_fol_if(cond: Any, true_val: Any, false_val: Any) -> Any:
    """Dispatch unified crisp/fuzzy/numeric IF(cond, true_val, false_val)."""
    anchor = next((x for x in (cond, true_val, false_val) if hasattr(x, "custom_op")), None)
    if anchor is not None:
        res = anchor.custom_op("FOL_IF", [cond, true_val, false_val])
        if getattr(anchor, "shape", None) is not None and getattr(res, "shape", None) is None:
            res.shape = anchor.shape
        if _is_crisp_boolean_operand(true_val) and _is_crisp_boolean_operand(false_val):
            return tag_fol_result(res, "BOOLEAN", torch.bool)
        if _infer_fol_sem_type(true_val, false_val) == "FUZZYMV":
            return tag_fol_result(res, "FUZZYMV", torch.float32)
        if hasattr(res, "types"):
            res.types = [torch.float32]
        return res
    return _fol_if(cond, true_val, false_val)


def dispatch_fol_exists_cmp(rel_df: Any, ops_spec: str, *args: Any) -> Any:
    """Dispatch generalized witness comparison predicate over a materialized relation CTE."""
    rel_meta = getattr(rel_df, "metadata", {}) if hasattr(rel_df, "metadata") else {}
    str_maps = (rel_meta or {}).get("string_mappings", {})
    rel_cols = getattr(rel_df, "cols", []) or []
    resolved_args: List[Any] = []
    for j, a in enumerate(args):
        if isinstance(a, str) and j < len(rel_cols) and rel_cols[j] in str_maps:
            mapping = str_maps[rel_cols[j]]
            try:
                resolved_args.append(float(mapping.index(a) + 1))
            except ValueError:
                resolved_args.append(-999999.0)
        else:
            resolved_args.append(a)

    if hasattr(rel_df, "custom_op"):
        res = rel_df.custom_op("FOL_EXISTS_CMP", [rel_df, repr(str(ops_spec)), *resolved_args])
        out_rows = None
        for a in resolved_args:
            sh = getattr(a, "shape", None)
            if sh is not None and len(sh) >= 1 and sh[0] is not None:
                out_rows = sh[0]
                break
        if out_rows is not None:
            res.shape = (out_rows, 1)
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    return _fol_exists_cmp(rel_df, ops_spec, *resolved_args)


def dispatch_fol_non_empty(rel_df: Any) -> Any:
    """Dispatch 0-arg existential witness check (`shape[0] > 0`)."""
    if hasattr(rel_df, "custom_op"):
        res = rel_df.custom_op("FOL_NON_EMPTY", [rel_df])
        res.shape = (1,)
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    return _fol_non_empty(rel_df)


def _align_pair_string_keys(outer_df: Any, inner_df: Any, key_args: List[Any]) -> List[Any]:
    """Remap inner string codes to outer string vocabulary when join keys carry differing vocabularies."""
    k = len(key_args) // 2
    if k == 0 or 2 * k != len(key_args):
        return list(key_args)
    o_smaps = (getattr(outer_df, "metadata", {}) or {}).get("string_mappings", {}) or {}
    i_smaps = (getattr(inner_df, "metadata", {}) or {}).get("string_mappings", {}) or {}
    out_keys = list(key_args)
    for j in range(k):
        ok = out_keys[j]
        ik = out_keys[k + j]
        ok_cols = getattr(ok, "cols", None) or []
        ik_cols = getattr(ik, "cols", None) or []
        ok_smap = (getattr(ok, "metadata", {}) or {}).get("string_mappings", {}) or o_smaps
        ik_smap = (getattr(ik, "metadata", {}) or {}).get("string_mappings", {}) or i_smaps
        om = ok_smap.get(ok_cols[0]) if len(ok_cols) == 1 else None
        im = ik_smap.get(ik_cols[0]) if len(ik_cols) == 1 else None
        if om is None and len(ok_cols) == 1 and ok_cols[0] in o_smaps:
            om = o_smaps[ok_cols[0]]
        if im is None and len(ik_cols) == 1 and ik_cols[0] in i_smaps:
            im = i_smaps[ik_cols[0]]
        if isinstance(om, (list, tuple)) and isinstance(im, (list, tuple)) and list(om) != list(im):
            lut = [-999999.0] + [float(om.index(s) + 1) if s in om else -999999.0 for s in im]
            lut_spec = ",".join(str(x) for x in lut)
            if hasattr(ik, "custom_op"):
                remapped = ik.custom_op("FOL_REMAP_STR_CODES", [ik, repr(lut_spec)])
                remapped.shape = getattr(ik, "shape", None)
                out_keys[k + j] = remapped
    return out_keys


def _copy_prefixed_df_schema(outer_df: Any, inner_df: Any, pairs_df: Any, o_pfx: str, i_pfx: str) -> None:
    """Populate exact prefixed column metadata, dtypes, widths, and string mappings onto pairs DataFrame."""
    o_cols = list(getattr(outer_df, "cols", []) or [])
    i_cols = list(getattr(inner_df, "cols", []) or [])
    o_types = list(getattr(outer_df, "types", []) or [])
    i_types = list(getattr(inner_df, "types", []) or [])
    o_cw = getattr(outer_df, "_col_widths", {}) or {}
    i_cw = getattr(inner_df, "_col_widths", {}) or {}
    o_meta = getattr(outer_df, "metadata", {}) or {}
    i_meta = getattr(inner_df, "metadata", {}) or {}

    new_cols: List[str] = ["fol_oid"]
    new_types: List[Any] = [torch.float32]
    new_cw: Dict[str, int] = {"fol_oid": 1}
    new_orig_dtypes: Dict[str, Any] = {}
    new_str_maps: Dict[str, Any] = {}

    for idx, c in enumerate(o_cols):
        pc = f"{o_pfx}{c}"
        new_cols.append(pc)
        new_types.append(o_types[idx] if idx < len(o_types) else torch.float32)
        new_cw[pc] = int(o_cw.get(c, 1))
        if c in (o_meta.get("original_dtypes", {}) or {}):
            new_orig_dtypes[pc] = o_meta["original_dtypes"][c]
        if c in (o_meta.get("string_mappings", {}) or {}):
            new_str_maps[pc] = o_meta["string_mappings"][c]

    for idx, c in enumerate(i_cols):
        pc = f"{i_pfx}{c}"
        new_cols.append(pc)
        new_types.append(i_types[idx] if idx < len(i_types) else torch.float32)
        new_cw[pc] = int(i_cw.get(c, 1))
        if c in (i_meta.get("original_dtypes", {}) or {}):
            new_orig_dtypes[pc] = i_meta["original_dtypes"][c]
        if c in (i_meta.get("string_mappings", {}) or {}):
            new_str_maps[pc] = i_meta["string_mappings"][c]

    pairs_df.cols = new_cols
    pairs_df.columns_dict = {c: idx for idx, c in enumerate(new_cols)}
    pairs_df.types = new_types
    pairs_df.type_dict = {c: new_types[idx] for idx, c in enumerate(new_cols)}
    pairs_df._col_widths = new_cw
    pairs_df._schema_cache = None
    pairs_df.metadata = {"original_dtypes": new_orig_dtypes, "string_mappings": new_str_maps}
    total_width = sum(new_cw.values())
    pairs_df.shape = (None, total_width)


def dispatch_fol_quant_pairs(
    outer_df: Any,
    inner_df: Any,
    o_pfx: str,
    i_pfx: str,
    ops_spec: str,
    *key_args: Any,
) -> Any:
    """Materialize correlated outer-inner witness pairs with `fol_oid` and prefixed columns."""
    aligned_keys = _align_pair_string_keys(outer_df, inner_df, list(key_args))
    if hasattr(outer_df, "custom_op"):
        pairs_df = outer_df.custom_op(
            "FOL_QUANT_PAIRS",
            [outer_df, inner_df, repr(str(ops_spec)), *aligned_keys],
        )
        _copy_prefixed_df_schema(outer_df, inner_df, pairs_df, o_pfx, i_pfx)
        return pairs_df
    return _fol_quant_pairs(outer_df, inner_df, ops_spec, *aligned_keys)


def _resolve_runtime_fuzzy_flag(is_fuzzy_hint: Any, val_s: Any) -> bool:
    if isinstance(is_fuzzy_hint, bool):
        return is_fuzzy_hint
    if isinstance(is_fuzzy_hint, int):
        return bool(is_fuzzy_hint)
    tok = str(is_fuzzy_hint).strip().strip("'\"").lower()
    if tok in ("true", "1", "fuzzy", "fuzzymv"):
        return True
    if tok in ("false", "0", "bool", "boolean"):
        return False
    # "auto": inspect symbolic DataFrame semantic dtype / crispness at transpilation time
    sem_fn = getattr(val_s, "_get_semantic_type", None)
    if callable(sem_fn):
        st = str(sem_fn() or "").upper()
        if st in ("FUZZYMV", "FUZZY"):
            return True
        if st == "BOOLEAN":
            return False
    return not _is_crisp_boolean_operand(val_s)


def dispatch_fol_quant_agg(
    outer_df: Any,
    eval_df: Any,
    quant_kind: str,
    is_fuzzy: Any,
    agg_mode: str = "pmean",
    agg_p: float = 2.0,
    agg_tau: float = 0.2,
) -> Any:
    """Aggregate evaluated pair truth values (`fol_oid`, `fol_qval`) back onto outer_df rows."""
    oid_s = eval_df["fol_oid"] if hasattr(eval_df, "__getitem__") else eval_df
    val_s = eval_df["fol_qval"] if hasattr(eval_df, "__getitem__") else eval_df
    fuzzy_flag = _resolve_runtime_fuzzy_flag(is_fuzzy, val_s)
    sem = "FUZZYMV" if fuzzy_flag else "BOOLEAN"
    td = torch.float32 if fuzzy_flag else torch.bool
    if hasattr(outer_df, "custom_op"):
        res = outer_df.custom_op(
            "FOL_QUANT_AGG",
            [
                outer_df,
                oid_s,
                val_s,
                repr(str(quant_kind)),
                1 if fuzzy_flag else 0,
                repr(str(agg_mode)),
                float(agg_p),
                float(agg_tau),
            ],
        )
        sh = getattr(outer_df, "shape", None)
        if sh is not None and len(sh) >= 1 and sh[0] is not None:
            res.shape = (sh[0], 1)
        return tag_fol_result(res, sem, td)
    return _fol_quant_agg(outer_df, oid_s, val_s, quant_kind, fuzzy_flag, agg_mode, agg_p, agg_tau)


def dispatch_fol_quant_global(
    outer_df: Any,
    eval_df: Any,
    quant_kind: str,
    is_fuzzy: Any,
    agg_mode: str = "pmean",
    agg_p: float = 2.0,
    agg_tau: float = 0.2,
) -> Any:
    """Reduce an unjoined/global quantified table in O(M) and align shape to outer_df."""
    val_s = eval_df["fol_qval"] if hasattr(eval_df, "__getitem__") else eval_df
    fuzzy_flag = _resolve_runtime_fuzzy_flag(is_fuzzy, val_s)
    sem = "FUZZYMV" if fuzzy_flag else "BOOLEAN"
    td = torch.float32 if fuzzy_flag else torch.bool
    if hasattr(outer_df, "custom_op"):
        res = outer_df.custom_op(
            "FOL_QUANT_GLOBAL",
            [
                outer_df,
                val_s,
                repr(str(quant_kind)),
                1 if fuzzy_flag else 0,
                repr(str(agg_mode)),
                float(agg_p),
                float(agg_tau),
            ],
        )
        sh = getattr(outer_df, "shape", None)
        if sh is not None and len(sh) >= 1 and sh[0] is not None:
            res.shape = (sh[0], 1)
        return tag_fol_result(res, sem, td)
    return _fol_quant_global(outer_df, val_s, quant_kind, fuzzy_flag, agg_mode, agg_p, agg_tau)


def dispatch_fol_const_mask(rel_df: Any, flag_val: bool) -> Any:
    """Emit a row-aligned Boolean tensor of length `len(rel_df)` preserving 0-row empties."""
    b_flag = 1 if bool(flag_val) else 0
    if hasattr(rel_df, "custom_op"):
        res = rel_df.custom_op("FOL_CONST_MASK", [rel_df, b_flag])
        sh = getattr(rel_df, "shape", None)
        if sh is not None and len(sh) >= 1 and sh[0] is not None:
            res.shape = (sh[0], 1)
        return tag_fol_result(res, "BOOLEAN", torch.bool)
    return _fol_const_mask(rel_df, b_flag)


def _copy_join_df_schema(left_df: Any, right_df: Any, out_df: Any, right_alias: str) -> None:
    """Populate joined DataFrame column schema matching merge(..., suffixes=('', f'_{right_alias}'))."""
    l_shape = getattr(left_df, "shape", None)
    r_shape = getattr(right_df, "shape", None)
    l_cols = list(getattr(left_df, "cols", None) or [f"{getattr(left_df, 'id', 'l')}_c{i}" for i in range(l_shape[1] if l_shape and len(l_shape) > 1 and l_shape[1] else 1)])
    r_cols = list(getattr(right_df, "cols", None) or [f"{getattr(right_df, 'id', 'r')}_c{i}" for i in range(r_shape[1] if r_shape and len(r_shape) > 1 and r_shape[1] else 1)])
    l_types = list(getattr(left_df, "types", None) or [torch.float32] * len(l_cols))
    r_types = list(getattr(right_df, "types", None) or [torch.float32] * len(r_cols))
    l_cw = dict(getattr(left_df, "_col_widths", {}) or {})
    if len(l_cols) == 1 and l_shape and len(l_shape) > 1 and l_shape[1] is not None:
        l_cw[l_cols[0]] = int(l_shape[1])
    for c in l_cols:
        l_cw.setdefault(c, 1)
    r_cw = dict(getattr(right_df, "_col_widths", {}) or {})
    if len(r_cols) == 1 and r_shape and len(r_shape) > 1 and r_shape[1] is not None:
        r_cw[r_cols[0]] = int(r_shape[1])

    l_meta = getattr(left_df, "metadata", {}) or {}
    r_meta = getattr(right_df, "metadata", {}) or {}
    l_orig = l_meta.get("original_dtypes", {}) or {}
    r_orig = r_meta.get("original_dtypes", {}) or {}
    l_smap = l_meta.get("string_mappings", {}) or {}
    r_smap = r_meta.get("string_mappings", {}) or {}

    rsuffix = f"_{right_alias}" if right_alias else "_r"
    final_cols: List[str] = list(l_cols)
    final_types: List[Any] = [l_types[i] if i < len(l_types) else torch.float32 for i in range(len(l_cols))]
    merged_cw: Dict[str, int] = {c: int(l_cw.get(c, 1)) for c in l_cols}
    new_orig_dtypes: Dict[str, Any] = {c: l_orig[c] for c in l_cols if c in l_orig}
    new_str_maps: Dict[str, Any] = {c: l_smap[c] for c in l_cols if c in l_smap}

    for i, col in enumerate(r_cols):
        target_col = col
        if target_col in final_cols:
            target_col = f"{col}{rsuffix}"
            while target_col in final_cols:
                target_col = f"{target_col}_r"
        final_cols.append(target_col)
        final_types.append(r_types[i] if i < len(r_types) else torch.float32)
        merged_cw[target_col] = int(r_cw.get(col, 1))
        if col in r_orig:
            new_orig_dtypes[target_col] = r_orig[col]
        if col in r_smap:
            new_str_maps[target_col] = r_smap[col]

    out_df.cols = final_cols
    out_df.columns_dict = {c: idx for idx, c in enumerate(final_cols)}
    out_df.types = final_types
    out_df.type_dict = {c: final_types[idx] for idx, c in enumerate(final_cols)}
    out_df._col_widths = merged_cw
    out_df._schema_cache = None
    out_df.metadata = {"original_dtypes": new_orig_dtypes, "string_mappings": new_str_maps}
    out_df.shape = (None, sum(merged_cw.values()))


def dispatch_fol_inner_join(left_df: Any, right_df: Any, right_alias: str, *key_args: Any) -> Any:
    """Dispatch exact many-to-many inner equijoin across DataFrames or tensors."""
    aligned_keys = _align_pair_string_keys(left_df, right_df, list(key_args))
    if hasattr(left_df, "custom_op"):
        res = left_df.custom_op("FOL_INNER_JOIN", [left_df, right_df, *aligned_keys])
        _copy_join_df_schema(left_df, right_df, res, str(right_alias or ""))
        return res
    return _fol_inner_join(left_df, right_df, *aligned_keys)


def register(name: str, *, codegen: Optional[str] = None) -> Callable:
    """Decorator that registers a PyTorch-callable as a custom UrsinaSQL operator.

    Usage::

        @ops.register('COSINE_DIST')
        def cosine_dist(left: torch.Tensor, right: torch.Tensor, **kw) -> torch.Tensor:
            return torch.cosine_similarity(left, right, dim=1)

    Args:
        name: The SQL function name (case-insensitive at lookup time).
        codegen: Optional inline code template override. If omitted, the
                 runtime callable is invoked via the op registry at execution time.
    """
    def decorator(fn: Callable) -> Callable:
        _OP_REGISTRY[name.upper()] = {
            'fn': fn,
            'codegen': codegen,
        }
        return fn
    return decorator


def get(name: str) -> Optional[Dict[str, Any]]:
    """Looks up a registered operator by name (case-insensitive)."""
    key = name.upper()
    return _OP_REGISTRY.get(key) or _BUILTIN_FOL_OPS.get(key)


def is_registered(name: str) -> bool:
    """Returns True if an operator with the given name is registered."""
    key = name.upper()
    return key in _OP_REGISTRY or key in _BUILTIN_FOL_OPS


def list_ops() -> List[str]:
    """Returns all registered operator names."""
    return list(_OP_REGISTRY.keys()) + list(_BUILTIN_FOL_OPS.keys())


def reset() -> None:
    """Clears user-registered operators (built-in FOL ops remain intact)."""
    _OP_REGISTRY.clear()

def fuzzy_and(a: torch.Tensor, b: torch.Tensor, variant: str = 'DEFAULT') -> torch.Tensor:
    if variant == 'DEFAULT':
        return torch.mul(a, b)
    elif variant == 'LUKASIEWICZ':
        return torch.clamp(a + b - 1.0, min=0.0)
    elif variant == 'EINSTEIN':
        ab = a * b
        return ab / (2.0 - (a + b - ab))
    elif variant == 'ZADEH':
        return torch.min(a, b)
    elif variant == 'DRASTIC':
        return torch.where(a == 1.0, b, torch.where(b == 1.0, a, torch.zeros_like(a)))
    elif variant == 'NILPOTENT':
        return torch.where(a + b > 1.0, torch.min(a, b), torch.zeros_like(a))
    elif variant == 'HAMACHER':
        ab = a * b
        return ab / torch.clamp(a + b - ab, min=1e-8)
    else:
        raise ValueError(f"Unknown FUZZYMV AND variant: {variant}")

def fuzzy_or(a: torch.Tensor, b: torch.Tensor, variant: str = 'DEFAULT') -> torch.Tensor:
    if variant == 'DEFAULT':
        return a + b - torch.mul(a, b)
    elif variant == 'LUKASIEWICZ':
        return torch.clamp(a + b, max=1.0)
    elif variant == 'EINSTEIN':
        ab = a * b
        return (a + b) / (1.0 + ab)
    elif variant == 'ZADEH':
        return torch.max(a, b)
    elif variant == 'DRASTIC':
        return torch.where(a == 0.0, b, torch.where(b == 0.0, a, torch.ones_like(a)))
    elif variant == 'NILPOTENT':
        return torch.where(a + b < 1.0, torch.max(a, b), torch.ones_like(a))
    elif variant == 'HAMACHER':
        ab = a * b
        return (a + b - 2.0 * ab) / torch.clamp(1.0 - ab, min=1e-8)
    else:
        raise ValueError(f"Unknown FUZZYMV OR variant: {variant}")

def fuzzy_einstein_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fuzzy_and(a, b, variant='EINSTEIN')

def fuzzy_einstein_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fuzzy_or(a, b, variant='EINSTEIN')

