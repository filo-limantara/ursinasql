"""
Boundary Dual-Manifold Conditioning (BDMC) — Structural Homomorphism Pass for UrsinaSQL SSA IR
==============================================================================================

Architectural Roles:
    - Architecture Design: Head of Tech, Head of Data, Head of Security
    - Implementation & Audit: Lead of Tech, Lead of Data, Lead of Security

Formal Overview (Structural Homomorphism / BDMC):
-------------------------------------------------
In Differentiable Data Independence (DDI), a declarative SQL query Q specifies both:
  1. Discrete relational algebra and physical-unit arithmetic (WHERE filters, JOIN ... ON keys,
     GROUP BY cohorts, CASE WHEN branches, raw arithmetic such as `(t.c - 1000) > 10000`, and
     symbolic decision-tree thresholds).
  2. Differentiable neural operators parameterized by trainable tensors (`matmul`, `addmm`,
     `DOT JOIN`, `SOFT JOIN` / `ELASTIC JOIN`, `SOFT WHERE` / `SOFT IF` / `SOFT CASE`, and
     empirical loss functions).

If fold-local affine standardization T_norm (`auto_scale`) is applied blindly as a single-stream
replacement at table entry, every raw float column `x` is overwritten by its z-score
`z = (x - mu) / sigma ~ [-3, +3]` before relational predicates execute. Consequently:
  - `SELECT * FROM t WHERE (t.c - 1000) > 10000` compares `z - 1000` against `10000`, yielding an
    all-False mask and corrupting relational semantics.
  - `SOFT WHERE a.x_rev > 1000.0` evaluates `sigmoid(z_rev - 1000.0) ~ 0.0` for all rows,
    destroying both the physical decision boundary (`x_rev = 1000.0`) and gradient flow.
  - Non-linear physical transforms such as `ln(t.price + 1.0)` receive negative z-scores `z < -1`
    and emit `NaN`.

Conversely, naive Straight-Through Estimation on raw features (`x_ste = x_raw - x_norm.detach() + x_norm`)
cannot condition linear layers `y = W @ x_ste`, because the parameter Jacobian `dL/dW = (dL/dy) @ x_raw^T`
depends on the forward activation `x_raw ~ 10^7` and still explodes the optimization Hessian kappa(H).

Boundary Dual-Manifold Conditioning (BDMC) resolves this via a linear-time O(|V| + |E|) topological
Dynamic Programming pass over the Static Single Assignment (SSA) Intermediate Representation (IR),
partitioning execution into two synchronized manifolds:

  1. Raw Relational Manifold (M_raw, `_raw_<var>`):
     Executes all discrete SQL predicates (`<`, `<=`, `>`, `>=`, `==`, `!=`), `WHERE` masks
     (`filter_rows`), `CASE WHEN` / `IF` condition masks, equi-join keys (`merge`), and physical
     arithmetic (`t.c - 1000`, `ln(t.c + 1)`) on exact, unscaled physical values.

  2. Conditioned Continuous Manifold (M_norm, `<var>`):
     Propagates fold-standardized representations strictly calibrated from active training-fold
     moments `(mu, sigma)` (frozen as PyTorch `register_buffer`s) into parameterized neural
     operators (`matmul`, `addmm`, `dot_join`, `soft_merge`, `linear`, `external_module`).
     - Row masks generated in M_raw (`filter_rows`, `merge`) slice M_raw and M_norm in lockstep.
     - Affine shifts/scales of a standardized float column (`t.c - 1000`) preserve exact physical
       values in M_raw (`_raw_tc - 1000`) while maintaining zero-mean unit-variance conditioning
       in M_norm.
     - Differentiable soft-predicate margins (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`, e.g.,
       `a.x_rev > 1000.0`) apply `SIGMA_ONLY` boundary conditioning:
           margin_BDMC = (lhs_raw - rhs_raw) / (sigma_col + eps)
       which preserves the exact physical zero-crossing (`sigmoid(0) = 0.5` at `a.x_rev == 1000.0`)
       while normalizing the sigmoid slope to unit scale so gradients never saturate or vanish.
     - Pure relational outputs (queries or subgraphs with no trainable parameter ancestors) exit
       in M_raw, whereas regression neural outputs exit via inverse target scaling T_norm^{-1}
       (`pred * sigma_y + mu_y`), establishing full homomorphic closure:
           M_raw --(Phi_BDMC)--> M_norm --(Phi_BDMC^{-1})--> M_raw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# Comparison functions in SSA IR that generate discrete relational predicate masks
_COMPARISON_FUNCS: Set[str] = {
    'torch.gt', 'torch.ge', 'torch.lt', 'torch.le', 'torch.eq', 'torch.ne',
    'gt', 'ge', 'lt', 'le', 'eq', 'ne',
}

# Parameterized / neural root op types that originate in the Conditioned Continuous Manifold (M_norm)
_NEURAL_ROOT_OPS: Set[str] = {
    'parameter', 'linear', 'embedding', 'monotonic_tensor', 'external_module',
}

# Ops that produce already-bounded or discrete representations and must NOT be re-standardized
_BOUNDED_OPS: Set[str] = {
    'softmax', 'stable_softmax', 'fast_softmax', 'entmax15', 'entmax', 'entmax_elastic',
    'similar', 'around', 'embedding',
}

_BOUNDED_UNARY_FUNCS: Set[str] = {
    'softmax', 'stable_softmax', 'fast_softmax', 'entmax15', 'entmax',
    'sigmoid', 'tanh', 'torch.sigmoid', 'torch.tanh',
    'l1norm', 'l2norm', 'minmaxnorm', 'lxnorm',
    '_norm.l1norm', '_norm.l2norm', '_norm.minmaxnorm', '_norm.lxnorm',
    'int', 'long', 'bool',
}

# Positive-domain nonlinear math functions that would emit NaN if evaluated on negative z-scores
_POSITIVE_DOMAIN_UNARY_FUNCS: Set[str] = {
    'torch.log', 'torch.log1p', 'torch.log2', 'torch.log10', 'torch.sqrt',
    'log', 'log1p', 'log2', 'log10', 'sqrt',
}


@dataclass(frozen=True)
class ColScaleRef:
    """
    Tracks the training-fold affine scaling lineage (mu, sigma) of a single column
    originating from a scaled external_tensor table.

    Attributes:
        ext_id: SSA target_id of the source `external_tensor` node.
        scale_idx: Index into `self.mu_<ext>` / `self.sigma_<ext>` buffers (None if unscaled/int/bounded).
    """
    ext_id: Optional[str] = None
    scale_idx: Optional[int] = None

    @property
    def is_scaled_float(self) -> bool:
        return self.ext_id is not None and self.scale_idx is not None


@dataclass
class SoftMarginSpec:
    """
    Describes a `SIGMA_ONLY` boundary conditioning rule for a differentiable soft predicate
    (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`), e.g. `a.x_rev > 1000.0` or `(a.x_rev - 1000) > 10000`.

    Instead of evaluating `z_rev - 1000.0` (which shifts the threshold by 1000 standard deviations
    and saturates sigmoid to 0), BDMC evaluates:
        margin = (_raw_lhs - _raw_rhs) / sigma_col
    preserving the exact physical zero-crossing while keeping unit-conditioned gradients.
    """
    node_id: str
    ext_id: str
    scale_indices: List[int]
    is_squared_eq: bool = False


@dataclass
class AffineShiftSpec:
    """
    Describes a raw physical affine shift/scale on a scaled float column (e.g., `t.c - 1000` or `t.c + 50`):
      - In M_raw (`_raw_<target>`): evaluates exact physical arithmetic `_raw_lhs +/- _raw_rhs`.
      - In M_norm (`<target>`): preserves the standardized zero-mean unit-variance manifold by
        propagating the normalized column operand (or scaling by sign/factor for multiplicative constants),
        preventing large physical constants like `- 10000` from un-centering M_norm features.
    """
    node_id: str
    norm_source_input_idx: int  # 0 if left input is the scaled column, 1 if right input is the scaled column
    op_kind: str                # 'add', 'sub_left' (col - lit), 'sub_right' (lit - col)


@dataclass
class NonlinearRawRescaleSpec:
    """
    Describes a positive-domain nonlinear transform (e.g., `ln(t.c + 1)`, `sqrt(t.c)`) applied to
    a scaled float column:
      - Must evaluate on `_raw_<input>` so negative z-scores never trigger `NaN` in `log`/`sqrt`.
      - Standardizes the resulting raw tensor using training-fold moments or log-domain moments.
    """
    node_id: str


@dataclass
class ScaleTransformSpec:
    """
    Describes an explicit scaler-agnostic coordinate-space transform node:
      - `SCALE_VAL(col, v)`:      raw physical point  -> M_norm point   (v - mu) / sigma
      - `SCALE_SPREAD(col, s)`:   raw physical spread -> M_norm spread  s / sigma
      - `UNSCALE_VAL(col, z)`:    M_norm point        -> raw physical   z * sigma + mu
      - `UNSCALE_SPREAD(col, w)`: M_norm spread       -> raw physical   w * sigma

    When `is_identity=True` (e.g. `auto_scale=False` on a valid float column, or `SCALE_*`
    on an unscaled column), the transform reduces to identity `v`.
    """
    node_id: str
    mode: str
    col_name: str
    ext_id: Optional[str] = None
    scale_idx: Optional[int] = None
    is_identity: bool = False


@dataclass
class DualManifoldPlan:
    """
    Output contract of `analyze_dual_manifold`, consumed by `ursina_torch/ssa/compiler.py`.
    """
    enabled: bool = False
    # Nodes that have at least one trainable parameter ancestor (live strictly in M_norm)
    neural_ids: Set[str] = field(default_factory=set)
    # Nodes that belong to pure data / relational prefix (can be represented in M_raw)
    raw_capable_ids: Set[str] = field(default_factory=set)
    # Subset of raw_capable_ids that MUST emit a `_raw_<var>` tensor in forward()
    needed_raw_ids: Set[str] = field(default_factory=set)
    # Discrete comparison nodes (`torch.gt`, `torch.lt`, etc.) whose inputs must be read from `_raw_<in>`
    raw_comparison_ids: Set[str] = field(default_factory=set)
    # Soft margin subtraction nodes (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`) using SIGMA_ONLY scaling
    soft_margin_specs: Dict[str, SoftMarginSpec] = field(default_factory=dict)
    # Raw affine shift nodes (`t.c - 1000`) where M_raw shifts by 1000 and M_norm preserves zero-mean z-score
    affine_shift_specs: Dict[str, AffineShiftSpec] = field(default_factory=dict)
    # Positive-domain nonlinear nodes (`log`, `sqrt`) over scaled float columns that must read `_raw_<in>`
    nonlinear_raw_specs: Dict[str, NonlinearRawRescaleSpec] = field(default_factory=dict)
    # Explicit `SCALE_VAL` / `SCALE_SPREAD` / `UNSCALE_VAL` / `UNSCALE_SPREAD` operator specs
    scale_transform_specs: Dict[str, ScaleTransformSpec] = field(default_factory=dict)
    # Nodes whose primary tensor value is already explicitly in raw physical units (e.g. `UNSCALE_*`)
    physical_output_ids: Set[str] = field(default_factory=set)
    # Per-node list of column scaling lineage references
    col_lineage: Dict[str, List[ColScaleRef]] = field(default_factory=dict)
    # True if the final output `df.id` is a pure relational query output in M_raw (no neural ancestor)
    final_output_is_raw: bool = False
    # True if the final output `df.id` consists exclusively of explicit UNSCALE_* physical outputs
    final_output_is_physical: bool = False


def _strip_bracket(uid: Any) -> Any:
    if isinstance(uid, str) and uid.endswith(']') and '[' in uid:
        return uid[:uid.find('[')]
    return uid


def _uid_str(inp: Any) -> Optional[str]:
    raw = inp.id if hasattr(inp, 'id') else inp
    if not isinstance(raw, str):
        return None
    stripped = _strip_bracket(raw)
    return stripped


def _parse_cols_idx(cols_idx_param: Any) -> Optional[List[int]]:
    if cols_idx_param is None:
        return None
    if isinstance(cols_idx_param, (list, tuple)):
        try:
            return [int(x) for x in cols_idx_param]
        except Exception:
            return None
    if isinstance(cols_idx_param, int):
        return [cols_idx_param]
    if isinstance(cols_idx_param, str):
        s = cols_idx_param.strip()
        if not s:
            return None
        try:
            return [int(x.strip()) for x in s.split(',') if x.strip()]
        except Exception:
            return None
    return None


def _is_numeric_literal(inp: Any, ops_log: Dict[str, Any], hash_table: Dict[str, Any]) -> bool:
    """Returns True if `inp` is a constant scalar literal (not an SSA node or table reference)."""
    raw = inp.id if hasattr(inp, 'id') else inp
    if isinstance(raw, (int, float)):
        return True
    if not isinstance(raw, str):
        return False
    s = raw.strip()
    if s in ops_log or s in hash_table:
        return False
    try:
        float(s)
        return True
    except ValueError:
        return False


def resolve_column_scale_ref(
    col_uid: Optional[str],
    ops_log: Dict[str, Any],
    skip_scale_ext_ids: Set[str],
    infer_width_fn: Optional[Callable[[str], int]] = None,
    check_skip: bool = True,
) -> Optional[Tuple[str, int, Dict[str, Any]]]:
    """
    Deterministically traces a single-column SSA reference backward strictly through
    identity-preserving relational operators (`select`, `filter_rows`, `hard_filter`,
    `soft_filter`, `slice_rows`, `combine_dfs`, `concat`, `merge`, `head`, `tail`, `squeeze`)
    to its origin `external_tensor` scaling pair `(ext_id, scale_idx, scaling_stats)`.

    Returns None whenever:
      - the column originates from a non-float (int/bool/string) or unscaled table,
      - the table is marked non-invertible (`scaling_stats.get('invertible', True) is False`),
      - the column passed through arithmetic, aggregation, or nonlinear transforms whose
        origin scaling transform is not strictly invertible.
    """
    curr_id = _strip_bracket(col_uid) if isinstance(col_uid, str) else None
    col_idx = 0
    visited: Set[str] = set()

    while curr_id and isinstance(curr_id, str) and curr_id not in visited:
        visited.add(curr_id)
        ir = ops_log.get(curr_id)
        if not ir:
            return None
        op = ir.op_type
        in_uids = [_uid_str(i) for i in getattr(ir, 'inputs', [])]

        if op == 'external_tensor':
            if check_skip and curr_id in skip_scale_ext_ids:
                return None
            scaling_stats = ir.params.get('scaling_stats')
            if not scaling_stats or scaling_stats.get('invertible', True) is False:
                return None
            f_idx = list(scaling_stats.get('float_indices', []))
            if col_idx not in f_idx:
                return None
            scale_idx = f_idx.index(col_idx)
            means = scaling_stats.get('col_means', [])
            stds = scaling_stats.get('col_stds', [])
            if scale_idx >= len(means) or scale_idx >= len(stds):
                return None
            return (curr_id, scale_idx, scaling_stats)

        if op == 'select':
            cols_idx = _parse_cols_idx(ir.params.get('cols_idx'))
            if cols_idx is None or col_idx < 0 or col_idx >= len(cols_idx):
                return None
            col_idx = cols_idx[col_idx]
            curr_id = in_uids[0] if in_uids else None
            continue

        if op in ('filter_rows', 'hard_filter', 'soft_filter', 'slice_rows', 'head', 'tail', 'squeeze'):
            curr_id = in_uids[0] if in_uids else None
            continue

        if op in ('combine_dfs', 'concat'):
            axis = ir.params.get('axis', 1) if op == 'concat' else 1
            if axis != 1:
                curr_id = in_uids[0] if in_uids else None
                continue
            offset = 0
            found = False
            for u in in_uids:
                w = infer_width_fn(u) if (infer_width_fn and u) else 1
                w = max(int(w), 1)
                if col_idx < offset + w:
                    col_idx = col_idx - offset
                    curr_id = u
                    found = True
                    break
                offset += w
            if not found:
                return None
            continue

        if op == 'merge':
            l_uid = in_uids[0] if len(in_uids) > 0 else None
            r_uid = in_uids[1] if len(in_uids) > 1 else None
            lw = max(int(infer_width_fn(l_uid)), 1) if (infer_width_fn and l_uid) else 1
            how = str(ir.params.get('how', 'inner')).lower()
            if col_idx < lw:
                curr_id = l_uid
                continue
            if how != 'left_anti' and r_uid is not None:
                col_idx = col_idx - lw
                curr_id = r_uid
                continue
            return None

        # Any arithmetic, nonlinear, bounded, or aggregation op is not strictly invertible
        return None

    return None


def analyze_dual_manifold(
    ops_log: Dict[str, Any],
    inference_order: List[str],
    loss_order: List[str],
    final_output_id: str,
    should_auto_scale: bool,
    skip_scale_ext_ids: Set[str],
    hash_table: Dict[str, Any],
    infer_width_fn: Optional[Callable[[str], int]] = None,
) -> DualManifoldPlan:
    """
    Executes the Boundary Dual-Manifold Conditioning (BDMC) topological DP analysis over the SSA DAG.

    Algorithmic Complexity:
        O(|V| + |E|) deterministic sequential topological pass (Pass 1 forward DP, Pass 2 backward
        demand propagation), zero locks/mutexes.
    """
    plan = DualManifoldPlan(enabled=bool(should_auto_scale))
    all_topo = list(inference_order) + [nid for nid in loss_order if nid not in set(inference_order)]

    if not should_auto_scale:
        # Even when auto_scale=False (identity conditioning), validate explicit `scale_transform`
        # nodes so UNSCALE_VAL / UNSCALE_SPREAD fail fast on non-invertible/non-float columns.
        for nid in all_topo:
            ir = ops_log.get(nid)
            if not ir or ir.op_type != 'scale_transform':
                continue
            mode = str(ir.params.get('mode', '')).lower()
            col_name = str(ir.params.get('col_name', '') or nid)
            col_uid = _uid_str(ir.inputs[0]) if ir.inputs else None
            resolved = resolve_column_scale_ref(
                col_uid, ops_log, skip_scale_ext_ids, infer_width_fn=infer_width_fn, check_skip=False
            )
            if mode in ('unscale_val', 'unscale_spread') and resolved is None:
                raise ValueError(f"Unable to unscale column '{col_name}'")
            plan.scale_transform_specs[nid] = ScaleTransformSpec(
                node_id=nid, mode=mode, col_name=col_name, is_identity=True
            )
        return plan

    # -------------------------------------------------------------------------
    # PASS 1 (Forward Topological DP):
    #   1a. Classify nodes into M_raw-capable vs. M_norm (neural ancestor).
    #   1b. Propagate per-column `ColScaleRef` lineage from scaled `external_tensor` tables
    #       through slices, filters, joins, and arithmetic.
    # -------------------------------------------------------------------------
    has_scaled_ext = False
    for nid in all_topo:
        ir = ops_log.get(nid)
        if not ir:
            continue
        op = ir.op_type
        fn = str(getattr(ir, 'func_name', '') or '').strip()
        fn_l = fn.lower()

        # 1. Check explicit `scale_transform` nodes (`SCALE_VAL`, `SCALE_SPREAD`, `UNSCALE_VAL`, `UNSCALE_SPREAD`)
        in_uids = [_uid_str(i) for i in getattr(ir, 'inputs', [])]
        if op == 'scale_transform':
            mode = str(ir.params.get('mode', '')).lower()
            col_name = str(ir.params.get('col_name', '') or nid)
            col_uid = in_uids[0] if in_uids else None
            resolved = resolve_column_scale_ref(
                col_uid, ops_log, skip_scale_ext_ids, infer_width_fn=infer_width_fn, check_skip=True
            )
            if resolved is None:
                if mode in ('unscale_val', 'unscale_spread'):
                    raise ValueError(f"Unable to unscale column '{col_name}'")
                plan.scale_transform_specs[nid] = ScaleTransformSpec(
                    node_id=nid, mode=mode, col_name=col_name, is_identity=True
                )
            else:
                ext_id, scale_idx, _ = resolved
                plan.scale_transform_specs[nid] = ScaleTransformSpec(
                    node_id=nid,
                    mode=mode,
                    col_name=col_name,
                    ext_id=ext_id,
                    scale_idx=scale_idx,
                    is_identity=False,
                )
            # Mark in neural_ids so downstream arithmetic (e.g. `GAUSSMF(x, SCALE_SPREAD(...), SCALE_VAL(...))`)
            # reads `x` in M_norm and never double-normalizes or shifts the output.
            plan.neural_ids.add(nid)
            if mode in ('unscale_val', 'unscale_spread'):
                plan.physical_output_ids.add(nid)
            continue

        # 2. Check if this node is a neural root or has any neural ancestor
        # Special preservation: a discrete `filter_rows` / `hard_filter` slicing a `raw_capable`
        # table using a discrete `raw_comparison_ids` mask (e.g. `WHERE a.x_rev > UNSCALE_VAL(a.x_rev, p.t)`)
        # still emits raw data values from `in_uids[0]` and remains raw-capable.
        is_raw_filtered_by_phys_cmp = (
            op in ('filter_rows', 'hard_filter', 'soft_filter')
            and len(in_uids) >= 2
            and in_uids[0] in plan.raw_capable_ids
            and in_uids[1] in plan.raw_comparison_ids
        )
        any_neural_in = (not is_raw_filtered_by_phys_cmp) and any(
            (u is not None and u in plan.neural_ids) for u in in_uids
        )

        if op in _NEURAL_ROOT_OPS or any_neural_in or fn.startswith('self.'):
            plan.neural_ids.add(nid)
            # Propagate `physical_output_ids` through structural containers (`combine_dfs`, `concat`, `select`)
            # when ALL inputs are explicit physical outputs (`UNSCALE_VAL` / `UNSCALE_SPREAD`).
            if op in ('combine_dfs', 'concat', 'select') and in_uids and all(u in plan.physical_output_ids for u in in_uids if u):
                plan.physical_output_ids.add(nid)
            # Special case: discrete comparison between a scaled float column and an explicit
            # `UNSCALE_*` physical output (e.g. `WHERE a.x_rev > UNSCALE_VAL(a.x_rev, p.thresh)`)
            # must read the scaled float column from `_raw_<in>` so both sides match physical units.
            if op in ('binary_op', 'variadic_op') and fn_l in _COMPARISON_FUNCS and len(in_uids) == 2:
                lhs_id, rhs_id = in_uids[0], in_uids[1]
                lhs_scaled = any(c.is_scaled_float for c in plan.col_lineage.get(lhs_id, []))
                rhs_scaled = any(c.is_scaled_float for c in plan.col_lineage.get(rhs_id, []))
                lhs_phys = lhs_id in plan.physical_output_ids
                rhs_phys = rhs_id in plan.physical_output_ids
                if (lhs_scaled and rhs_phys) or (rhs_scaled and lhs_phys):
                    plan.raw_comparison_ids.add(nid)
            continue

        if op == 'external_tensor' and ir.params.get('optimized', False):
            plan.neural_ids.add(nid)
            continue

        # Node has no trainable parameter ancestor -> lives in M_raw (and has a twin in M_norm)
        plan.raw_capable_ids.add(nid)

        # 2. Propagate per-column scaling lineage (`ColScaleRef`)
        if op == 'external_tensor':
            scaling_stats = ir.params.get('scaling_stats')
            if scaling_stats and nid not in skip_scale_ext_ids:
                f_idx = list(scaling_stats.get('float_indices', []))
                num_cols = int(scaling_stats.get('num_cols', len(f_idx)))
                f_pos_map = {col_i: buf_i for buf_i, col_i in enumerate(f_idx)}
                cols_ref = [
                    ColScaleRef(ext_id=nid, scale_idx=f_pos_map[c]) if c in f_pos_map else ColScaleRef()
                    for c in range(num_cols)
                ]
                plan.col_lineage[nid] = cols_ref
                if f_idx:
                    has_scaled_ext = True
            else:
                w = infer_width_fn(nid) if infer_width_fn else 1
                plan.col_lineage[nid] = [ColScaleRef() for _ in range(max(w, 1))]

        elif op == 'select':
            parent_id = in_uids[0] if in_uids else None
            parent_cols = plan.col_lineage.get(parent_id, [])
            cols_idx = _parse_cols_idx(ir.params.get('cols_idx'))
            if cols_idx is not None and parent_cols:
                plan.col_lineage[nid] = [
                    parent_cols[c] if 0 <= c < len(parent_cols) else ColScaleRef()
                    for c in cols_idx
                ]
            else:
                plan.col_lineage[nid] = list(parent_cols) if parent_cols else [ColScaleRef()]

        elif op in ('slice_rows', 'filter_rows', 'hard_filter', 'soft_filter', 'head', 'tail', 'take', 'squeeze'):
            parent_id = in_uids[0] if in_uids else None
            plan.col_lineage[nid] = list(plan.col_lineage.get(parent_id, [ColScaleRef()]))

        elif op == 'groupby_transform':
            parent_id = in_uids[0] if in_uids else None
            g_func = str(ir.params.get('func', 'mean')).lower()
            if g_func in ('count',):
                w = len(plan.col_lineage.get(parent_id, [ColScaleRef()]))
                plan.col_lineage[nid] = [ColScaleRef() for _ in range(max(w, 1))]
            else:
                plan.col_lineage[nid] = list(plan.col_lineage.get(parent_id, [ColScaleRef()]))

        elif op in ('combine_dfs', 'concat'):
            is_col_concat = (op == 'combine_dfs') or (int(ir.params.get('axis', 0)) == 1)
            if is_col_concat:
                combined: List[ColScaleRef] = []
                for u in in_uids:
                    u_cols = plan.col_lineage.get(u)
                    if u_cols:
                        combined.extend(u_cols)
                    else:
                        w = infer_width_fn(u) if (infer_width_fn and u) else 1
                        combined.extend(ColScaleRef() for _ in range(max(w, 1)))
                plan.col_lineage[nid] = combined if combined else [ColScaleRef()]
            else:
                parent_id = in_uids[0] if in_uids else None
                plan.col_lineage[nid] = list(plan.col_lineage.get(parent_id, [ColScaleRef()]))

        elif op == 'merge':
            how = str(ir.params.get('how', 'inner')).lower()
            l_id = in_uids[0] if len(in_uids) > 0 else None
            r_id = in_uids[1] if len(in_uids) > 1 else None
            l_cols = list(plan.col_lineage.get(l_id, []))
            r_cols = list(plan.col_lineage.get(r_id, []))
            if how == 'left_anti':
                plan.col_lineage[nid] = l_cols if l_cols else [ColScaleRef()]
            else:
                plan.col_lineage[nid] = (l_cols + r_cols) if (l_cols or r_cols) else [ColScaleRef()]

        elif op in _BOUNDED_OPS or op in ('autograd', 'linalg', 'transpose') or (op == 'unary_op' and fn_l in _BOUNDED_UNARY_FUNCS):
            w = infer_width_fn(nid) if infer_width_fn else 1
            plan.col_lineage[nid] = [ColScaleRef() for _ in range(max(w, 1))]

        elif op == 'unary_op':
            parent_id = in_uids[0] if in_uids else None
            p_cols = list(plan.col_lineage.get(parent_id, [ColScaleRef()]))
            if fn_l in _POSITIVE_DOMAIN_UNARY_FUNCS and any(c.is_scaled_float for c in p_cols):
                # Positive-domain nonlinear op (e.g. ln(t.c + 1), sqrt(t.c)) on a scaled float column:
                # must read from `_raw_<input>` so negative z-scores do not cause NaN!
                plan.nonlinear_raw_specs[nid] = NonlinearRawRescaleSpec(node_id=nid)
                plan.col_lineage[nid] = [ColScaleRef() for _ in p_cols]
            else:
                plan.col_lineage[nid] = p_cols

        elif op in ('binary_op', 'variadic_op'):
            if fn_l in _COMPARISON_FUNCS:
                # Discrete comparison produces a 0/1 or boolean mask (not a scaled float)
                plan.col_lineage[nid] = [ColScaleRef()]
                # If either operand has scaled-float lineage, this comparison MUST execute in M_raw!
                lhs_id = in_uids[0] if len(in_uids) > 0 else None
                rhs_id = in_uids[1] if len(in_uids) > 1 else None
                lhs_scaled = any(c.is_scaled_float for c in plan.col_lineage.get(lhs_id, []))
                rhs_scaled = any(c.is_scaled_float for c in plan.col_lineage.get(rhs_id, []))
                if lhs_scaled or rhs_scaled:
                    plan.raw_comparison_ids.add(nid)
            elif fn_l in ('torch.add', 'torch.sub', 'add', 'sub') and len( getattr(ir, 'inputs', []) ) == 2:
                lhs_raw_in, rhs_raw_in = ir.inputs[0], ir.inputs[1]
                lhs_id, rhs_id = in_uids[0], in_uids[1]
                lhs_cols = plan.col_lineage.get(lhs_id, [])
                rhs_cols = plan.col_lineage.get(rhs_id, [])
                lhs_is_scaled = any(c.is_scaled_float for c in lhs_cols)
                rhs_is_scaled = any(c.is_scaled_float for c in rhs_cols)
                lhs_is_lit = _is_numeric_literal(lhs_raw_in, ops_log, hash_table)
                rhs_is_lit = _is_numeric_literal(rhs_raw_in, ops_log, hash_table)

                if lhs_is_scaled and rhs_is_lit:
                    plan.col_lineage[nid] = list(lhs_cols)
                    op_k = 'add' if 'add' in fn_l else 'sub_left'
                    plan.affine_shift_specs[nid] = AffineShiftSpec(
                        node_id=nid, norm_source_input_idx=0, op_kind=op_k
                    )
                elif rhs_is_scaled and lhs_is_lit:
                    plan.col_lineage[nid] = list(rhs_cols)
                    op_k = 'add' if 'add' in fn_l else 'sub_right'
                    plan.affine_shift_specs[nid] = AffineShiftSpec(
                        node_id=nid, norm_source_input_idx=1, op_kind=op_k
                    )
                elif lhs_is_scaled and rhs_is_scaled and len(lhs_cols) == len(rhs_cols):
                    plan.col_lineage[nid] = list(lhs_cols)
                else:
                    plan.col_lineage[nid] = list(lhs_cols or rhs_cols or [ColScaleRef()])
            elif fn_l in ('torch.mul', 'torch.div', 'mul', 'div') and len(getattr(ir, 'inputs', [])) == 2:
                lhs_id, rhs_id = in_uids[0], in_uids[1]
                lhs_cols = plan.col_lineage.get(lhs_id, [])
                rhs_cols = plan.col_lineage.get(rhs_id, [])
                plan.col_lineage[nid] = list(lhs_cols if any(c.is_scaled_float for c in lhs_cols) else (rhs_cols or [ColScaleRef()]))
            else:
                plan.col_lineage[nid] = [ColScaleRef()]
        else:
            plan.col_lineage[nid] = [ColScaleRef()]

    if not has_scaled_ext:
        plan.enabled = False
        return plan

    # -------------------------------------------------------------------------
    # PASS 2: Detect Differentiable Soft Predicate Margins (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`)
    #   Trace backward from `soft_filter.inputs[1]`, `soft_if.inputs[0]`, `soft_case.inputs[:n_conds]`
    #   through `sigmoid`, `soft_min`, `soft_max`, and probability algebra to find the `_to_soft_margin`
    #   subtraction nodes `lhs - rhs` over scaled float columns.
    # -------------------------------------------------------------------------
    soft_gate_roots: List[str] = []
    for nid in all_topo:
        ir = ops_log.get(nid)
        if not ir:
            continue
        if ir.op_type == 'soft_filter' and len(ir.inputs) >= 2:
            u = _uid_str(ir.inputs[1])
            if u:
                soft_gate_roots.append(u)
        elif ir.op_type == 'soft_if' and len(ir.inputs) >= 1:
            u = _uid_str(ir.inputs[0])
            if u:
                soft_gate_roots.append(u)
        elif ir.op_type == 'soft_case':
            n_conds = int(ir.params.get('n_conds', 0))
            for c_in in ir.inputs[:n_conds]:
                u = _uid_str(c_in)
                if u:
                    soft_gate_roots.append(u)
        elif ir.op_type == 'unary_op' and str(getattr(ir, 'func_name', '')).lower() in ('sigmoid', 'torch.sigmoid'):
            # Also cover standalone `soft_weight` projections or explicit `sigmoid(col - thresh)` gates
            u = _uid_str(ir.inputs[0]) if ir.inputs else None
            if u:
                soft_gate_roots.append(u)

    visited_soft: Set[str] = set()
    soft_stack = list(soft_gate_roots)
    while soft_stack:
        curr_id = soft_stack.pop()
        if not curr_id or curr_id in visited_soft or curr_id not in plan.raw_capable_ids:
            continue
        visited_soft.add(curr_id)
        ir = ops_log.get(curr_id)
        if not ir:
            continue
        op = ir.op_type
        fn_l = str(getattr(ir, 'func_name', '') or '').lower()
        in_uids = [_uid_str(i) for i in getattr(ir, 'inputs', [])]

        # Is this a candidate `_to_soft_margin` difference node `lhs - rhs`?
        if op in ('binary_op', 'variadic_op') and fn_l in ('torch.sub', 'sub') and len(ir.inputs) == 2:
            lhs_raw_in, rhs_raw_in = ir.inputs[0], ir.inputs[1]
            lhs_id, rhs_id = in_uids[0], in_uids[1]
            # Special case for `SOFT WHERE a = b`: `_to_soft_margin` emits `0.0 - (sdiff * sdiff)`.
            # If lhs is literal 0.0 and rhs is `sdiff * sdiff`, traverse into `rhs` so `sdiff = a - b`
            # itself gets divided by sigma before squaring!
            rhs_ir = ops_log.get(rhs_id) if rhs_id else None
            if (
                _is_numeric_literal(lhs_raw_in, ops_log, hash_table)
                and rhs_ir is not None
                and rhs_ir.op_type in ('binary_op', 'variadic_op')
                and str(getattr(rhs_ir, 'func_name', '')).lower() in ('torch.mul', 'mul')
                and len(rhs_ir.inputs) == 2
                and _uid_str(rhs_ir.inputs[0]) == _uid_str(rhs_ir.inputs[1])
            ):
                u_inner = _uid_str(rhs_ir.inputs[0])
                if u_inner:
                    soft_stack.append(u_inner)
                continue

            lhs_cols = plan.col_lineage.get(lhs_id, [])
            rhs_cols = plan.col_lineage.get(rhs_id, [])
            scaled_refs = [c for c in lhs_cols if c.is_scaled_float] or [c for c in rhs_cols if c.is_scaled_float]
            if scaled_refs:
                ext_id = scaled_refs[0].ext_id
                if ext_id and all(c.ext_id == ext_id for c in scaled_refs if c.is_scaled_float):
                    s_idxs = [int(c.scale_idx) for c in scaled_refs if c.scale_idx is not None]
                    plan.soft_margin_specs[curr_id] = SoftMarginSpec(
                        node_id=curr_id,
                        ext_id=ext_id,
                        scale_indices=s_idxs,
                    )
                    # A soft margin node computes its M_norm output directly as (_raw_lhs - _raw_rhs) / sigma,
                    # so remove it from generic affine_shift_specs if present.
                    plan.affine_shift_specs.pop(curr_id, None)
                    continue

        # Continue traversing through soft-probability combinators (`sigmoid`, `soft_min`, `soft_max`, `*`, `+`, `-`)
        if op == 'unary_op' or fn_l in (
            'sigmoid', 'torch.sigmoid', 'soft_min', 'soft_max',
            '_ops.soft_min', '_ops.soft_max',
            'torch.mul', 'torch.add', 'torch.sub', 'mul', 'add', 'sub',
        ):
            for u in in_uids:
                if u:
                    soft_stack.append(u)

    # -------------------------------------------------------------------------
    # PASS 3 (Backward Demand Propagation):
    #   Determine the exact minimal set of SSA nodes (`needed_raw_ids`) that must emit
    #   a `_raw_<var>` tensor in `forward()`.
    # -------------------------------------------------------------------------
    raw_demand_stack: List[str] = []

    # 3a. Operands of discrete comparisons over scaled float columns
    for cmp_id in plan.raw_comparison_ids:
        ir = ops_log.get(cmp_id)
        if ir:
            for inp in ir.inputs:
                u = _uid_str(inp)
                if u and u in plan.raw_capable_ids:
                    raw_demand_stack.append(u)

    # 3b. Operands of `SIGMA_ONLY` soft margin nodes (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`)
    for sm_id in plan.soft_margin_specs:
        ir = ops_log.get(sm_id)
        if ir:
            for inp in ir.inputs:
                u = _uid_str(inp)
                if u and u in plan.raw_capable_ids:
                    raw_demand_stack.append(u)

    # 3c. Operands of positive-domain nonlinear ops (`ln`, `sqrt`) on scaled float columns
    for nl_id in plan.nonlinear_raw_specs:
        ir = ops_log.get(nl_id)
        if ir:
            for inp in ir.inputs:
                u = _uid_str(inp)
                if u and u in plan.raw_capable_ids:
                    raw_demand_stack.append(u)

    # 3d. If the final query output itself has no trainable parameter ancestor (e.g., a pure
    #     relational query `SELECT * FROM t WHERE (t.c - 1000) > 10000` even inside a train config),
    #     its output belongs to M_raw!
    final_uid = _strip_bracket(final_output_id)
    if isinstance(final_uid, str) and final_uid in plan.physical_output_ids:
        plan.final_output_is_physical = True
    if (
        isinstance(final_uid, str)
        and final_uid in plan.raw_capable_ids
        and any(c.is_scaled_float for c in plan.col_lineage.get(final_uid, []))
    ):
        plan.final_output_is_raw = True
        raw_demand_stack.append(final_uid)

    while raw_demand_stack:
        curr_id = raw_demand_stack.pop()
        if not curr_id or curr_id in plan.needed_raw_ids or curr_id not in plan.raw_capable_ids:
            continue
        plan.needed_raw_ids.add(curr_id)
        ir = ops_log.get(curr_id)
        if not ir or ir.op_type == 'external_tensor':
            continue
        for inp in getattr(ir, 'inputs', []):
            u = _uid_str(inp)
            if u and u in plan.raw_capable_ids and u not in plan.needed_raw_ids:
                raw_demand_stack.append(u)

    return plan
