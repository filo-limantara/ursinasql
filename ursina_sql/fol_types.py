"""
Plan 43 Phase 0 — Truth-Type Lattice, Residuated T-Norm Primitives, and HOL-Ready Callable Metadata.

Implements the mathematical foundation for Graded Multi-Modal FOL in UrsinaSQL:
  BOOL {0, 1} -> FUZZY [0, 1] -> NEUTROSOPHIC [0, 1]^3 (reserved)
with Hájek residuated t-norms ('product' / Goguen, 'lukasiewicz', 'godel')
guaranteeing Conservative Extension on crisp {0, 1} inputs, Graded Modus Ponens,
lossless BOOL -> FUZZY widening, smooth parameterized comparisons (AT tau),
and explicit alpha-cut FUZZY -> BOOL defuzzification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import torch
from sqlglot import exp

__all__ = [
    "TruthType",
    "TNormKind",
    "CallableSpec",
    "CallableRegistry",
    "parse_logic_mode",
    "fol_and",
    "fol_or",
    "fol_not",
    "fol_not_true",
    "fol_not_false",
    "fol_implies",
    "fol_iff",
    "fol_cast_to_fuzzy",
    "fol_cast_to_bool",
    "fol_smooth_cmp",
    "parse_quantifier_mode",
    "fol_quant_agg_tensor",
    "infer_fol_sem_type",
    "tag_fol_result",
    "truth_from_type_ast",
    "annotate_truth_types",
    "get_truth_type",
    "validate_truth_type_boundaries",
]


class TruthType(str, Enum):
    """Unified semantic & truth-type tags for UrsinaSQL FOL/HOL AST & SSA values."""

    BOOL = "BOOL"
    FUZZY = "FUZZY"
    NEUTROSOPHIC = "NEUTROSOPHIC"
    NUMERIC = "NUMERIC"
    STRING = "STRING"
    TABLE = "TABLE"
    CALLABLE = "CALLABLE"
    UNKNOWN = "UNKNOWN"


class TNormKind(str, Enum):
    """Supported residuated t-norm logic families."""

    PRODUCT = "product"
    LUKASIEWICZ = "lukasiewicz"
    GODEL = "godel"


@dataclass(frozen=True)
class CallableSpec:
    """HOL-ready typed callable descriptor shared across FUNCTION / PREDICATE / RELATION."""

    name: str
    kind: str  # "FUNCTION" | "PREDICATE" | "RELATION"
    params: Tuple[Tuple[str, str], ...]
    return_type: TruthType
    body_ast: Any
    max_depth: Optional[int] = None
    is_learnable: bool = False
    type_params: Tuple[str, ...] = ()
    arrow_type: Optional[Any] = None


class CallableRegistry:
    """Unified FOL/HOL-ready symbol table across WITH FUNCTION, DEFINE PREDICATE, and DEFINE RELATION."""

    def __init__(self) -> None:
        self._specs: Dict[str, CallableSpec] = {}

    @staticmethod
    def is_learnable_body(body_ast: Optional[exp.Expression]) -> bool:
        if body_ast is None or not isinstance(body_ast, exp.Expression):
            return False
        for node in body_ast.walk():
            cls_name = type(node).__name__
            if cls_name == "OptimizedModifier":
                return True
            if isinstance(node, exp.Column):
                t_ref = node.args.get("table")
                if t_ref is not None and (t_ref.name if hasattr(t_ref, "name") else str(t_ref)).strip().lower() == "p":
                    return True
            if isinstance(node, exp.Dot):
                lhs = node.this
                if isinstance(lhs, exp.Expression):
                    lname = lhs.name if hasattr(lhs, "name") else str(lhs)
                    if lname.strip().lower() == "p":
                        return True
        return False

    def register(self, spec: CallableSpec) -> None:
        key = spec.name.strip().lower()
        if not key:
            raise ValueError("CallableSpec name cannot be empty.")
        self._specs[key] = spec

    def get(self, name: str) -> Optional[CallableSpec]:
        return self._specs.get(str(name or "").strip().lower())

    def resolve(
        self,
        name: str,
        allowed_kinds: Optional[Set[str]] = None,
    ) -> Optional[CallableSpec]:
        spec = self.get(name)
        if spec is None:
            return None
        if allowed_kinds is not None and spec.kind not in allowed_kinds:
            return None
        return spec

    def list_specs(self, kind: Optional[str] = None) -> List[CallableSpec]:
        if kind is None:
            return list(self._specs.values())
        return [s for s in self._specs.values() if s.kind == kind]

    @classmethod
    def from_ast(
        cls,
        ast_root: Optional[exp.Expression],
        schema_meta: Optional[Dict[str, Any]] = None,
    ) -> "CallableRegistry":
        reg = cls()
        if ast_root is None or not isinstance(ast_root, exp.Expression):
            return reg

        inner_root = ast_root.args.get("query") if type(ast_root).__name__ == "ConfigBlock" else ast_root
        decls: List[exp.Expression] = []
        if type(inner_root).__name__ == "FolProgram":
            decls.extend(list(inner_root.args.get("expressions") or []))
        for with_node in ast_root.find_all(exp.With):
            decls.extend(list(with_node.args.get("params") or []))

        truth_types = annotate_truth_types(ast_root, schema_meta=schema_meta, callable_specs=None)
        for decl in decls:
            cname = type(decl).__name__
            if cname not in ("WithFunction", "DefineFunction", "DefinePredicate", "DefineRelation"):
                continue
            kind = (
                "FUNCTION"
                if cname in ("WithFunction", "DefineFunction")
                else ("PREDICATE" if cname == "DefinePredicate" else "RELATION")
            )
            raw_name = (decl.this.name if hasattr(decl.this, "name") else str(decl.this)).strip()
            body = decl.args.get("expression")
            md_node = decl.args.get("max_depth")
            md_val: Optional[int] = None
            if isinstance(md_node, exp.Literal) and md_node.is_number:
                try:
                    md_val = int(float(md_node.this))
                except (TypeError, ValueError):
                    md_val = None
            tparams = tuple(
                (tp.name if hasattr(tp, "name") else str(tp)).strip()
                for tp in (decl.args.get("type_params") or [])
                if tp is not None
            )
            from .ursinasqlv2 import UrsinaSQL
            params_t = tuple(
                (
                    (p.this.name if hasattr(p, "this") and hasattr(p.this, "name") else str(p)).lower(),
                    p.args["kind"].sql(dialect=UrsinaSQL) if isinstance(p, exp.ColumnDef) and p.args.get("kind") else "ANY",
                )
                for p in (decl.args.get("params") or [])
            )
            if kind == "RELATION":
                ret_t = TruthType.TABLE
            else:
                explicit_ret = truth_from_type_ast(decl.args.get("returns")) if cname == "DefineFunction" else TruthType.UNKNOWN
                ret_t = explicit_ret if explicit_ret != TruthType.UNKNOWN else get_truth_type(body, truth_types)
                if kind == "PREDICATE" and ret_t in (TruthType.UNKNOWN, TruthType.TABLE):
                    ret_t = TruthType.BOOL
            reg.register(
                CallableSpec(
                    name=raw_name.lower(),
                    kind=kind,
                    params=params_t,
                    return_type=ret_t,
                    body_ast=body,
                    max_depth=md_val,
                    is_learnable=cls.is_learnable_body(body),
                    type_params=tparams,
                )
            )
        return reg


def parse_logic_mode(raw: Optional[str]) -> TNormKind:
    """Parse CONFIG { logic_mode = ... } string cleanly into a validated TNormKind."""
    if raw is None:
        return TNormKind.PRODUCT
    token = str(raw).strip().strip("'\"").strip().lower()
    if token in ("", "product", "default", "goguen"):
        return TNormKind.PRODUCT
    if token in ("lukasiewicz", "luk"):
        return TNormKind.LUKASIEWICZ
    if token in ("godel", "goedel", "zadeh"):
        return TNormKind.GODEL
    raise ValueError(
        f"Unsupported logic_mode: {raw!r}. Expected 'product', 'lukasiewicz', or 'godel'."
    )


def _as_tensor(val: Any, ref: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Wrap scalar Python values into a Tensor aligned cleanly on the peer device."""
    if isinstance(val, torch.Tensor):
        return val
    device = ref.device if isinstance(ref, torch.Tensor) else None
    if isinstance(val, bool):
        return torch.tensor(val, dtype=torch.bool, device=device)
    return torch.tensor(float(val), dtype=torch.float32, device=device)


def _align_pair(a: Any, b: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """Align scalar/1D/2D operands without accidental (N, N) outer-broadcasting."""
    a_is_t = isinstance(a, torch.Tensor)
    b_is_t = isinstance(b, torch.Tensor)
    ta = _as_tensor(a, b if b_is_t else None)
    tb = _as_tensor(b, ta if a_is_t else None)
    if ta.ndim == 2 and ta.shape[1] == 1 and tb.ndim == 1 and tb.shape[0] == ta.shape[0]:
        tb = tb.view(-1, 1)
    elif tb.ndim == 2 and tb.shape[1] == 1 and ta.ndim == 1 and ta.shape[0] == tb.shape[0]:
        ta = ta.view(-1, 1)
    return ta, tb


def _both_bool(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == torch.bool and b.dtype == torch.bool


def fol_and(a: Any, b: Any, mode: Union[str, TNormKind] = TNormKind.PRODUCT) -> torch.Tensor:
    """Type-dispatched crisp boolean or residuated fuzzy conjunction."""
    m = mode if isinstance(mode, TNormKind) else parse_logic_mode(mode)
    ta, tb = _align_pair(a, b)
    if _both_bool(ta, tb):
        return torch.logical_and(ta, tb)
    af = ta.float().clamp(0.0, 1.0)
    bf = tb.float().clamp(0.0, 1.0)
    if m == TNormKind.PRODUCT:
        return af * bf
    if m == TNormKind.LUKASIEWICZ:
        return torch.clamp(af + bf - 1.0, min=0.0, max=1.0)
    return torch.minimum(af, bf)


def fol_or(a: Any, b: Any, mode: Union[str, TNormKind] = TNormKind.PRODUCT) -> torch.Tensor:
    """Type-dispatched crisp boolean or residuated fuzzy disjunction."""
    m = mode if isinstance(mode, TNormKind) else parse_logic_mode(mode)
    ta, tb = _align_pair(a, b)
    if _both_bool(ta, tb):
        return torch.logical_or(ta, tb)
    af = ta.float().clamp(0.0, 1.0)
    bf = tb.float().clamp(0.0, 1.0)
    if m == TNormKind.PRODUCT:
        return torch.clamp(af + bf - af * bf, min=0.0, max=1.0)
    if m == TNormKind.LUKASIEWICZ:
        return torch.clamp(af + bf, min=0.0, max=1.0)
    return torch.maximum(af, bf)


def fol_not(a: Any, mode: Union[str, TNormKind] = TNormKind.PRODUCT) -> torch.Tensor:
    """Type-dispatched boolean negation or strong fuzzy negation 1 - a."""
    _ = mode if isinstance(mode, TNormKind) else parse_logic_mode(mode)
    ta = _as_tensor(a)
    if ta.dtype == torch.bool:
        return torch.logical_not(ta)
    return torch.clamp(1.0 - ta.float(), min=0.0, max=1.0)


def fol_not_true(x: Any, three_valued_null: bool = False) -> torch.Tensor:
    """Comprehensive NOT TRUE(x): NaN/NULL -> TRUE under both 2VL and 3VL; crisp bool uses logical_not."""
    _ = bool(three_valued_null)
    if x is None:
        return torch.tensor(True, dtype=torch.bool)
    tx = _as_tensor(x)
    if tx.dtype == torch.bool:
        return torch.logical_not(tx)
    xf = tx.float()
    is_nan = torch.isnan(xf)
    clean = torch.where(is_nan, torch.zeros_like(xf), xf).clamp(0.0, 1.0)
    neg = 1.0 - clean
    return torch.where(is_nan, torch.ones_like(xf), neg)


def fol_not_false(x: Any, three_valued_null: bool = False) -> torch.Tensor:
    """Comprehensive NOT FALSE(x): NULL/NaN -> True when three_valued_null=True, else False."""
    tvl = bool(three_valued_null)
    if x is None:
        return torch.tensor(tvl, dtype=torch.bool)
    tx = _as_tensor(x)
    if tx.dtype == torch.bool:
        return tx
    xf = tx.float()
    is_nan = torch.isnan(xf)
    clean = torch.where(is_nan, torch.zeros_like(xf), xf).clamp(0.0, 1.0)
    if tvl:
        return torch.where(is_nan, torch.ones_like(xf), clean)
    return clean


def fol_implies(
    a: Any, b: Any, mode: Union[str, TNormKind] = TNormKind.PRODUCT
) -> torch.Tensor:
    """Crisp boolean or exact Hájek residuated fuzzy implication (preserves Graded Modus Ponens)."""
    m = mode if isinstance(mode, TNormKind) else parse_logic_mode(mode)
    ta, tb = _align_pair(a, b)
    if _both_bool(ta, tb):
        return torch.logical_or(torch.logical_not(ta), tb)
    af = ta.float().clamp(0.0, 1.0)
    bf = tb.float().clamp(0.0, 1.0)
    if m == TNormKind.PRODUCT:
        # Exact Goguen residuum: 1 if a <= b else b / a (differentiable via safe denominator)
        ratio = torch.clamp(bf / torch.clamp(af, min=1e-7), min=0.0, max=1.0)
        return torch.where(af <= bf, torch.ones_like(af), ratio)
    if m == TNormKind.LUKASIEWICZ:
        return torch.clamp(1.0 - af + bf, min=0.0, max=1.0)
    # Gödel residuum: 1 if a <= b else b
    return torch.where(af <= bf, torch.ones_like(af), bf)


def fol_iff(
    a: Any, b: Any, mode: Union[str, TNormKind] = TNormKind.PRODUCT
) -> torch.Tensor:
    """Crisp equivalence or residuated bi-implication (a => b) AND_T (b => a)."""
    m = mode if isinstance(mode, TNormKind) else parse_logic_mode(mode)
    ta, tb = _align_pair(a, b)
    if _both_bool(ta, tb):
        return torch.eq(ta, tb)
    return fol_and(fol_implies(ta, tb, mode=m), fol_implies(tb, ta, mode=m), mode=m)


def fol_cast_to_fuzzy(x: Any) -> torch.Tensor:
    """Lossless widening BOOL/INT -> FUZZY [0, 1] and gradient-preserving clamp for float tensors."""
    tx = _as_tensor(x)
    return tx.float().clamp(0.0, 1.0)


def fol_cast_to_bool(
    x: Any, threshold: float = 0.5, explicit_threshold: bool = False
) -> torch.Tensor:
    """Explicit alpha-cut defuzzification for floats (or != 0 for crisp ints when no AT threshold)."""
    tx = _as_tensor(x)
    if tx.dtype == torch.bool:
        return tx
    if tx.is_floating_point() or explicit_threshold:
        return tx.float() >= float(threshold)
    return tx != 0


def fol_smooth_cmp(lhs: Any, rhs: Any, op_code: str, tau: float = 0.1) -> torch.Tensor:
    """Smooth differentiable fuzzification for (lhs <cmp> rhs)::FUZZY AT tau."""
    tau_val = float(tau)
    if tau_val <= 0.0:
        raise ValueError(f"Smooth comparison temperature tau must be > 0, got {tau!r}.")
    tl, tr = _align_pair(lhs, rhs)
    lf, rf = tl.float(), tr.float()
    op = op_code.strip().lower()
    if op in ("gt", "gte"):
        return torch.sigmoid((lf - rf) / tau_val)
    if op in ("lt", "lte"):
        return torch.sigmoid((rf - lf) / tau_val)
    if op == "eq":
        return torch.exp(-((lf - rf) / tau_val) ** 2)
    if op == "neq":
        return 1.0 - torch.exp(-((lf - rf) / tau_val) ** 2)
    raise ValueError(f"Unsupported comparison operator for smooth FUZZY cast: {op_code!r}")


def parse_quantifier_mode(raw: Any) -> str:
    """Normalize quantifier aggregation mode to 'pmean', 'lse', 'prob_sum', or 'crisp'."""
    if raw is None:
        return "pmean"
    token = str(raw).strip().strip("'\"").lower()
    if token in ("", "pmean", "pmean_exists", "pmean_err"):
        return "pmean"
    if token in ("lse", "lse_exists", "softmin"):
        return "lse"
    if token in ("prob_sum", "probsum", "product"):
        return "prob_sum"
    if token in ("crisp", "hard", "goedel", "godel"):
        return "crisp"
    raise ValueError(
        f"Unsupported quantifier_mode: {raw!r}. Expected 'pmean', 'lse', 'prob_sum', or 'crisp'."
    )


def _scatter_smooth_exists(
    u: torch.Tensor,
    oid: torch.Tensor,
    n_out: int,
    safe_cnt: torch.Tensor,
    has_any: torch.Tensor,
    mode: str,
    p: float,
    tau: float,
) -> torch.Tensor:
    """Vectorized zero-loop smooth existential reduction over grouped elements in [0, 1]."""
    zeros = torch.zeros((n_out,), dtype=u.dtype, device=u.device)
    if mode == "pmean":
        eps = 1e-6
        u_s = (1.0 - eps) * u + eps
        sum_pow = torch.zeros((n_out,), dtype=u.dtype, device=u.device).scatter_add(0, oid, u_s.pow(p))
        raw = (sum_pow / safe_cnt).clamp(min=eps ** p).pow(1.0 / p)
        res = ((raw - eps) / (1.0 - eps)).clamp(0.0, 1.0)
        return torch.where(has_any, res, zeros)
    if mode == "lse":
        scaled = u / max(float(tau), 1e-4)
        gmax = torch.full((n_out,), -1e9, dtype=u.dtype, device=u.device).scatter_reduce(
            0, oid, scaled, reduce="amax", include_self=True
        )
        exp_s = torch.exp((scaled - gmax[oid]).clamp(max=40.0))
        denom = torch.zeros((n_out,), dtype=u.dtype, device=u.device).scatter_add(0, oid, exp_s).clamp(min=1e-12)
        num = torch.zeros((n_out,), dtype=u.dtype, device=u.device).scatter_add(0, oid, exp_s * u)
        return torch.where(has_any, num / denom, zeros)
    if mode == "prob_sum":
        log_1m = torch.log((1.0 - u).clamp(min=1e-7))
        sum_log = torch.zeros((n_out,), dtype=u.dtype, device=u.device).scatter_add(0, oid, log_1m)
        return torch.where(has_any, (1.0 - torch.exp(sum_log)).clamp(0.0, 1.0), zeros)
    res = torch.zeros((n_out,), dtype=u.dtype, device=u.device).scatter_reduce(
        0, oid, u, reduce="amax", include_self=True
    )
    return torch.where(has_any, res, zeros)


def fol_quant_agg_tensor(
    n_out: int,
    oid_t: Any,
    val_t: Any,
    quant_kind: str,
    is_fuzzy: bool,
    agg_mode: str = "pmean",
    agg_p: float = 2.0,
    agg_tau: float = 0.2,
) -> torch.Tensor:
    """Reduce grouped quantifier truth values with exact vacuous truth and De Morgan duality."""
    qkind = str(quant_kind).strip().strip("'\"").upper()
    if qkind not in ("ALL", "EXISTS"):
        raise ValueError(f"Unsupported quantifier kind: {quant_kind!r}")
    oid = _as_tensor(oid_t).reshape(-1).long()
    val = _as_tensor(val_t, oid).reshape(-1)
    if n_out <= 0:
        return torch.zeros((0,), dtype=torch.float32 if is_fuzzy else torch.bool, device=val.device)

    if oid.numel() == 0:
        if is_fuzzy:
            base = 1.0 if qkind == "ALL" else 0.0
            out = torch.full((n_out,), base, dtype=torch.float32, device=val.device)
            if val.is_floating_point() and val.requires_grad:
                out = out + 0.0 * val.sum()
            return out
        return torch.full((n_out,), qkind == "ALL", dtype=torch.bool, device=val.device)

    ones = torch.ones((oid.numel(),), dtype=torch.float32, device=val.device)
    cnt = torch.zeros((n_out,), dtype=torch.float32, device=val.device).scatter_add(0, oid, ones)

    if not is_fuzzy:
        v_bool = (val > 0.5) if val.is_floating_point() else val.bool()
        if qkind == "EXISTS":
            true_cnt = torch.zeros((n_out,), dtype=torch.float32, device=val.device).scatter_add(
                0, oid, v_bool.float()
            )
            return true_cnt > 0.5
        false_cnt = torch.zeros((n_out,), dtype=torch.float32, device=val.device).scatter_add(
            0, oid, (~v_bool).float()
        )
        return false_cnt < 0.5

    mode = parse_quantifier_mode(agg_mode)
    p_val = float(agg_p)
    tau_val = float(agg_tau)
    vf = val.to(dtype=torch.float32).clamp(0.0, 1.0)
    has_any = cnt > 0.5
    safe_cnt = torch.where(has_any, cnt, torch.ones_like(cnt))
    if qkind == "EXISTS":
        return _scatter_smooth_exists(vf, oid, n_out, safe_cnt, has_any, mode, p_val, tau_val)
    # De Morgan dual: FOR ALL(P) = 1 - THERE EXISTS(1 - P), preserving exact vacuous truth (0 -> 1.0)
    return 1.0 - _scatter_smooth_exists(1.0 - vf, oid, n_out, safe_cnt, has_any, mode, p_val, tau_val)


def _is_crisp_boolean_operand(x: Any) -> bool:
    """Return True when a symbolic DataFrame, tensor, or scalar is strictly Boolean."""
    if isinstance(x, bool):
        return True
    if isinstance(x, torch.Tensor):
        return x.dtype == torch.bool
    sem_fn = getattr(x, "_get_semantic_type", None)
    if callable(sem_fn):
        st = sem_fn()
        if st == "BOOLEAN":
            return True
        if st in ("FUZZYMV", "FUZZY"):
            return False
    types = getattr(x, "types", None)
    if types and len(types) == 1 and types[0] == torch.bool:
        return True
    prev_op = getattr(x, "prev_ops", None)
    if prev_op is not None and getattr(prev_op, "func_name", None) in (
        "torch.gt",
        "torch.lt",
        "torch.ge",
        "torch.le",
        "torch.eq",
        "torch.ne",
        "torch.logical_and",
        "torch.logical_or",
        "torch.logical_not",
    ):
        return True
    return False


def infer_fol_sem_type(a: Any, b: Any = None) -> str:
    """Infer 'BOOLEAN' iff all non-None operands are crisp Boolean, else 'FUZZYMV'."""
    if not _is_crisp_boolean_operand(a):
        return "FUZZYMV"
    if b is not None and not _is_crisp_boolean_operand(b):
        return "FUZZYMV"
    return "BOOLEAN"


def tag_fol_result(res: Any, semantic_type: str, torch_dtype: Any = None) -> Any:
    """Attach semantic type & dtype metadata cleanly to symbolic DataFrame results."""
    if res is None or not hasattr(res, "metadata"):
        return res
    meta = getattr(res, "metadata", None)
    new_meta = meta.copy() if isinstance(meta, dict) else {}
    orig = dict(new_meta.get("original_dtypes", {}))
    cols = getattr(res, "cols", None)
    if cols:
        orig[cols[0]] = semantic_type
    new_meta["original_dtypes"] = orig
    res.metadata = new_meta
    if torch_dtype is not None and hasattr(res, "types"):
        res.types = [torch_dtype]
    return res


def _normalize_schema_truth_type(val: Any) -> TruthType:
    """Map external schema type labels / enums / PyTorch dtypes into TruthType."""
    if isinstance(val, TruthType):
        return val
    if val is torch.bool:
        return TruthType.BOOL
    s = str(val or "").strip().upper()
    if s in ("BOOL", "BOOLEAN", "TORCH.BOOL"):
        return TruthType.BOOL
    if s in ("FUZZY", "FUZZYMV", "FUZZYMF"):
        return TruthType.FUZZY
    if s in ("NEUTROSOPHIC",):
        return TruthType.NEUTROSOPHIC
    if s in ("STRING", "VARCHAR", "TEXT", "CHAR", "STR"):
        return TruthType.STRING
    if s in ("TABLE", "TEMPORARY TABLE"):
        return TruthType.TABLE
    if any(tok in s for tok in ("INT", "FLOAT", "DOUBLE", "HALF", "DECIMAL", "NUMBER", "NUMERIC", "REAL", "LONG", "SHORT")):
        return TruthType.NUMERIC
    return TruthType.UNKNOWN


def truth_from_type_ast(type_node: Optional[Any]) -> TruthType:
    """Resolve a SQLGlot type AST node (including HOL arrow types) into a `TruthType`."""
    if type_node is None:
        return TruthType.UNKNOWN
    if type(type_node).__name__ == "HolArrowType":
        return TruthType.CALLABLE
    if isinstance(type_node, exp.DataType):
        for cand in (
            type_node.args.get("kind"),
            type_node.args.get("custom"),
            type_node.this.value if hasattr(type_node.this, "value") else type_node.this,
        ):
            tt = _normalize_schema_truth_type(cand)
            if tt != TruthType.UNKNOWN:
                return tt
        return TruthType.UNKNOWN
    raw = type_node.name if hasattr(type_node, "name") else str(type_node)
    return _normalize_schema_truth_type(raw)


def _lattice_join_truth(a: TruthType, b: TruthType) -> TruthType:
    """Join two truth types under BOOL -> FUZZY -> NEUTROSOPHIC while staying sound on UNKNOWN."""
    if TruthType.NEUTROSOPHIC in (a, b):
        return TruthType.NEUTROSOPHIC
    if TruthType.FUZZY in (a, b):
        return TruthType.FUZZY
    if a == TruthType.BOOL and b == TruthType.BOOL:
        return TruthType.BOOL
    return TruthType.UNKNOWN


def _resolve_cast_truth_type(cast_node: exp.Cast) -> TruthType:
    target = cast_node.args.get("to")
    if isinstance(target, exp.DataType):
        for raw_cand in (
            target.args.get("kind"),
            target.args.get("custom"),
            target.this.value if hasattr(target.this, "value") else target.this,
        ):
            tt = _normalize_schema_truth_type(raw_cand)
            if tt != TruthType.UNKNOWN:
                return tt
        return TruthType.UNKNOWN
    if target is not None:
        return _normalize_schema_truth_type(target.sql() if hasattr(target, "sql") else target)
    return TruthType.UNKNOWN


def get_truth_type(
    node: Optional[Any], type_map: Optional[Dict[int, TruthType]] = None
) -> TruthType:
    """Retrieve the inferred TruthType of an AST node without polluting node.args."""
    if node is None:
        return TruthType.UNKNOWN
    if type_map is not None and id(node) in type_map:
        return type_map[id(node)]
    cached = getattr(node, "_truth_type", None)
    if isinstance(cached, TruthType):
        return cached
    return TruthType.UNKNOWN


def annotate_truth_types(
    ast_root: Optional[exp.Expression],
    schema_meta: Optional[Dict[str, Any]] = None,
    callable_specs: Optional[Dict[str, CallableSpec]] = None,
) -> Dict[int, TruthType]:
    """
    Bottom-up AST Truth-Type Inference & Tagger Pass (GUARD-03).

    Stores inferred `TruthType` values in the returned `Dict[int, TruthType]`
    (keyed by `id(node)`) and `node._truth_type`, keeping `node.args` untouched
    so SQLGlot roundtrip signatures stay bit-exact.
    """
    type_map: Dict[int, TruthType] = {}
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return type_map

    env_cols: Dict[str, TruthType] = {}
    if isinstance(schema_meta, dict):
        for k, v in schema_meta.items():
            if isinstance(k, str) and k.strip():
                env_cols[k.strip().lower()] = _normalize_schema_truth_type(v)

    specs: Dict[str, CallableSpec] = {}
    if isinstance(callable_specs, dict):
        for k, v in callable_specs.items():
            specs[k.strip().lower()] = v

    # Seed declared domains, schema bindings, predicates, functions, and lets visible in the AST.
    domain_base_types: Dict[str, TruthType] = {}
    for node in ast_root.walk():
        cls_name = type(node).__name__
        if cls_name == "DefineDomain" and node.this is not None:
            dname = (node.this.name if hasattr(node.this, "name") else str(node.this)).strip().lower()
            dtype = node.args.get("dtype")
            if node.args.get("query") is not None:
                d_tt = TruthType.TABLE
            elif dtype is not None:
                d_tt = _normalize_schema_truth_type(
                    dtype.args.get("kind")
                    or dtype.args.get("custom")
                    or (dtype.this.value if hasattr(dtype.this, "value") else dtype.this)
                )
            else:
                d_tt = TruthType.UNKNOWN
            if dname and d_tt != TruthType.UNKNOWN:
                domain_base_types[dname] = d_tt
        elif cls_name == "DefineSchema" and node.this is not None:
            tname = (node.this.name if hasattr(node.this, "name") else str(node.this)).strip().lower()
            for col_def in node.args.get("expressions") or []:
                if not isinstance(col_def, exp.ColumnDef) or col_def.this is None:
                    continue
                cname = (col_def.this.name if hasattr(col_def.this, "name") else str(col_def.this)).strip().lower()
                kind_node = col_def.args.get("kind")
                col_tt = TruthType.UNKNOWN
                if isinstance(kind_node, exp.DataType):
                    for cand in (
                        kind_node.args.get("kind"),
                        kind_node.args.get("custom"),
                        kind_node.this.value if hasattr(kind_node.this, "value") else kind_node.this,
                    ):
                        c_tt = _normalize_schema_truth_type(cand)
                        if c_tt != TruthType.UNKNOWN:
                            col_tt = c_tt
                            break
                        if cand is not None and str(cand).strip().lower() in domain_base_types:
                            col_tt = domain_base_types[str(cand).strip().lower()]
                            break
                elif kind_node is not None:
                    raw_k = (kind_node.name if hasattr(kind_node, "name") else str(kind_node)).strip()
                    col_tt = _normalize_schema_truth_type(raw_k)
                    if col_tt == TruthType.UNKNOWN and raw_k.lower() in domain_base_types:
                        col_tt = domain_base_types[raw_k.lower()]
                if cname and col_tt != TruthType.UNKNOWN:
                    if tname:
                        env_cols[f"{tname}.{cname}"] = col_tt
                    env_cols.setdefault(cname, col_tt)
        elif cls_name == "LetBinding" and node.this is not None:
            lname = (node.this.name if hasattr(node.this, "name") else str(node.this)).strip().lower()
            dtype = node.args.get("dtype")
            if dtype is not None:
                ltype = _normalize_schema_truth_type(
                    dtype.args.get("kind")
                    or dtype.args.get("custom")
                    or (dtype.this.value if hasattr(dtype.this, "value") else dtype.this)
                )
            elif isinstance(node.args.get("expression"), exp.Expression):
                ltype = _infer_node(node.args["expression"], env_cols, specs, type_map)
            else:
                ltype = TruthType.UNKNOWN
            if lname and ltype != TruthType.UNKNOWN:
                env_cols[lname] = ltype
        elif cls_name in ("DefinePredicate", "WithFunction", "DefineFunction") and node.this is not None:
            fname = (node.this.name if hasattr(node.this, "name") else str(node.this)).strip().lower()
            if fname and fname not in specs:
                body = node.args.get("expression")
                explicit_ret = (
                    truth_from_type_ast(node.args.get("returns"))
                    if cls_name == "DefineFunction"
                    else TruthType.UNKNOWN
                )
                rtype = (
                    explicit_ret
                    if explicit_ret != TruthType.UNKNOWN
                    else (
                        _infer_node(body, env_cols, specs, type_map)
                        if isinstance(body, exp.Expression)
                        else TruthType.BOOL
                    )
                )
                if rtype in (TruthType.UNKNOWN, TruthType.TABLE) and cls_name == "DefinePredicate":
                    rtype = TruthType.BOOL
                tparams = tuple(
                    (tp.name if hasattr(tp, "name") else str(tp)).strip()
                    for tp in (node.args.get("type_params") or [])
                    if tp is not None
                )
                from .ursinasqlv2 import UrsinaSQL
                params_t = tuple(
                    (
                        (p.this.name if hasattr(p, "this") and hasattr(p.this, "name") else str(p)).lower(),
                        p.args["kind"].sql(dialect=UrsinaSQL) if isinstance(p, exp.ColumnDef) and p.args.get("kind") else "ANY",
                    )
                    for p in (node.args.get("params") or [])
                )
                specs[fname] = CallableSpec(
                    name=fname,
                    kind="PREDICATE" if cls_name == "DefinePredicate" else "FUNCTION",
                    params=params_t,
                    return_type=rtype,
                    body_ast=body,
                    type_params=tparams,
                )

    _infer_node(ast_root, env_cols, specs, type_map)
    return type_map


def _record_truth(
    node: exp.Expression, tt: TruthType, type_map: Dict[int, TruthType]
) -> TruthType:
    type_map[id(node)] = tt
    try:
        node._truth_type = tt
    except Exception:
        pass
    return tt


def _infer_node(
    node: Any,
    env_cols: Dict[str, TruthType],
    specs: Dict[str, CallableSpec],
    type_map: Dict[int, TruthType],
) -> TruthType:
    if node is None or not isinstance(node, exp.Expression):
        return TruthType.UNKNOWN
    if id(node) in type_map:
        return type_map[id(node)]

    # Propagate CTE / subquery projections before walking outer clauses
    cls_name = type(node).__name__
    if isinstance(node, exp.With):
        for p in node.args.get("params") or []:
            _infer_node(p, env_cols, specs, type_map)
        for cte in node.expressions or []:
            _infer_node(cte, env_cols, specs, type_map)
            if isinstance(cte, exp.CTE) and cte.alias and isinstance(cte.this, exp.Select):
                cname = cte.alias.strip().lower()
                for proj in cte.this.expressions:
                    pt = _infer_node(proj, env_cols, specs, type_map)
                    calias = proj.alias_or_name
                    if calias and pt != TruthType.UNKNOWN:
                        ckey = calias.strip().lower()
                        env_cols[f"{cname}.{ckey}"] = pt
                        env_cols.setdefault(ckey, pt)
        return _record_truth(node, TruthType.TABLE, type_map)

    if isinstance(node, exp.Select):
        with_n = node.args.get("with_") or node.args.get("with")
        if with_n is not None:
            _infer_node(with_n, env_cols, specs, type_map)
        local_cols = dict(env_cols)
        # Seed table alias aliases -> column types when possible
        for tbl in node.find_all(exp.Table):
            if tbl.alias:
                tname = tbl.name.strip().lower()
                talias = tbl.alias.strip().lower()
                prefix = f"{tname}."
                for k, v in list(local_cols.items()):
                    if k.startswith(prefix):
                        local_cols[f"{talias}.{k[len(prefix):]}"] = v
        for arg_val in node.args.values():
            if isinstance(arg_val, list):
                for ch in arg_val:
                    if isinstance(ch, exp.Expression) and ch is not with_n:
                        _infer_node(ch, local_cols, specs, type_map)
            elif isinstance(arg_val, exp.Expression) and arg_val is not with_n:
                _infer_node(arg_val, local_cols, specs, type_map)
        return _record_truth(node, TruthType.TABLE, type_map)

    if cls_name == "LambdaExpr":
        local_cols = dict(env_cols)
        for p in node.args.get("params") or []:
            pname = (p.this.name if hasattr(p, "this") and hasattr(p.this, "name") else str(p)).strip().lower()
            if isinstance(p, exp.ColumnDef) and p.args.get("kind") is not None:
                pt = truth_from_type_ast(p.args.get("kind"))
                if pt != TruthType.UNKNOWN:
                    local_cols[pname] = pt
        if isinstance(node.this, exp.Expression):
            _infer_node(node.this, local_cols, specs, type_map)
        return _record_truth(node, TruthType.CALLABLE, type_map)

    if cls_name in ("ForAllFamily", "ThereExistsFamily"):
        fam_truth = TruthType.UNKNOWN
        for member in node.args.get("family") or []:
            _infer_node(member, env_cols, specs, type_map)
            if type(member).__name__ == "LambdaExpr" and isinstance(member.this, exp.Expression):
                mt = get_truth_type(member.this, type_map)
            elif isinstance(member, (exp.Column, exp.Identifier)):
                mname = (member.name or "").strip().lower()
                mt = specs[mname].return_type if mname in specs else TruthType.UNKNOWN
            else:
                mt = TruthType.UNKNOWN
            if mt != TruthType.UNKNOWN:
                if fam_truth == TruthType.UNKNOWN or fam_truth == mt:
                    fam_truth = mt
                else:
                    joined = _lattice_join_truth(fam_truth, mt)
                    fam_truth = joined if joined != TruthType.UNKNOWN else fam_truth
        binder_n = node.args.get("binder")
        bname = (binder_n.name if hasattr(binder_n, "name") else str(binder_n or "")).strip().lower()
        specs_copy = dict(specs)
        if bname:
            specs_copy[bname] = CallableSpec(
                name=bname,
                kind="PREDICATE",
                params=(),
                return_type=fam_truth if fam_truth != TruthType.UNKNOWN else TruthType.BOOL,
                body_ast=None,
            )
        if isinstance(node.this, exp.Expression):
            _infer_node(node.this, env_cols, specs_copy, type_map)
        body_t = get_truth_type(node.this, type_map) if isinstance(node.this, exp.Expression) else TruthType.UNKNOWN
        if fam_truth != TruthType.UNKNOWN and body_t != TruthType.UNKNOWN:
            joined = _lattice_join_truth(body_t, fam_truth)
            res_t = joined if joined != TruthType.UNKNOWN else body_t
        else:
            res_t = body_t if body_t != TruthType.UNKNOWN else fam_truth
        return _record_truth(node, res_t, type_map)

    # Walk children generically first for non-Select nodes
    child_types: Dict[str, TruthType] = {}
    for k, arg_val in node.args.items():
        if isinstance(arg_val, list):
            for ch in arg_val:
                if isinstance(ch, exp.Expression):
                    _infer_node(ch, env_cols, specs, type_map)
        elif isinstance(arg_val, exp.Expression):
            child_types[k] = _infer_node(arg_val, env_cols, specs, type_map)

    # 1. Primitives & literals
    if isinstance(node, exp.Boolean):
        return _record_truth(node, TruthType.BOOL, type_map)
    if isinstance(node, exp.Literal):
        tt = TruthType.STRING if node.args.get("is_string") else TruthType.NUMERIC
        return _record_truth(node, tt, type_map)

    # 2. Relational comparisons -> BOOL
    if isinstance(
        node,
        (
            exp.GT,
            exp.LT,
            exp.GTE,
            exp.LTE,
            exp.EQ,
            exp.NEQ,
            exp.Between,
            exp.In,
            exp.Like,
            exp.ILike,
            exp.RegexpLike,
            exp.RegexpILike,
            exp.Is,
            exp.Exists,
            exp.All,
            exp.Any,
        ),
    ) or cls_name in ("Around", "WithPattern"):
        return _record_truth(node, TruthType.BOOL, type_map)

    # 3. Fuzzy primitives -> FUZZY (unless Similar has HARD TRESHOLD)
    if cls_name in ("FuzzyIS", "FuzzyIsNot", "FuzzyAnd", "FuzzyOr"):
        return _record_truth(node, TruthType.FUZZY, type_map)
    if cls_name == "Similar":
        tresh = node.args.get("treshold")
        is_hard = bool(getattr(tresh, "args", {}).get("hard")) if tresh is not None else False
        return _record_truth(node, TruthType.BOOL if is_hard else TruthType.FUZZY, type_map)

    # 4. Explicit casts
    if isinstance(node, exp.Cast):
        return _record_truth(node, _resolve_cast_truth_type(node), type_map)

    # 5. Binary logical connectives (lattice join: BOOL -> FUZZY -> NEUTROSOPHIC)
    if isinstance(node, (exp.And, exp.Or)) or cls_name in ("Implies", "Equivalent", "Iff", "XOR"):
        lt = get_truth_type(node.this, type_map)
        rt = get_truth_type(node.expression, type_map)
        return _record_truth(node, _lattice_join_truth(lt, rt), type_map)

    # 6. Truth-type preserving unary / wrapper / quantifier nodes
    if cls_name in ("NotTrue", "NotFalse") and isinstance(node.this, exp.Null):
        return _record_truth(node, TruthType.BOOL, type_map)
    if isinstance(node, (exp.Not, exp.Paren, exp.Alias)) or cls_name in (
        "NotTrue",
        "NotFalse",
        "ForAll",
        "ThereExists",
    ):
        return _record_truth(node, get_truth_type(node.this, type_map), type_map)

    # 7. Conditionals
    if isinstance(node, exp.If):
        tt_true = get_truth_type(node.args.get("true"), type_map)
        tt_false = get_truth_type(node.args.get("false"), type_map)
        return _record_truth(node, _lattice_join_truth(tt_true, tt_false), type_map)
    if isinstance(node, exp.Case):
        branch_types = [get_truth_type(b.args.get("true"), type_map) for b in (node.args.get("ifs") or []) if hasattr(b, "args")]
        if node.args.get("default") is not None:
            branch_types.append(get_truth_type(node.args.get("default"), type_map))
        acc = branch_types[0] if branch_types else TruthType.UNKNOWN
        for bt in branch_types[1:]:
            acc = _lattice_join_truth(acc, bt)
        return _record_truth(node, acc, type_map)
    if cls_name in ("SoftIf", "SoftCase"):
        return _record_truth(node, TruthType.NUMERIC, type_map)

    # 8. Arithmetic
    if isinstance(
        node,
        (
            exp.Add,
            exp.Sub,
            exp.Mul,
            exp.Div,
            exp.Mod,
            exp.Neg,
            exp.Pow,
            exp.Sum,
            exp.Avg,
            exp.Min,
            exp.Max,
            exp.Count,
        ),
    ) or cls_name == "Matmul":
        return _record_truth(node, TruthType.NUMERIC, type_map)

    # 9. Functions, predicates, and HOL declarations/calls
    if cls_name == "DefineType":
        return _record_truth(node, TruthType.UNKNOWN, type_map)

    if cls_name == "DefineFunction":
        ret_n = node.args.get("returns")
        rt = truth_from_type_ast(ret_n) if ret_n is not None else TruthType.UNKNOWN
        if rt == TruthType.UNKNOWN:
            rt = get_truth_type(node.args.get("expression"), type_map)
        return _record_truth(node, rt, type_map)

    if cls_name == "LambdaCall":
        target = node.this
        while isinstance(target, exp.Paren):
            target = target.this
        if type(target).__name__ == "LambdaExpr" and isinstance(target.this, exp.Expression):
            return _record_truth(node, get_truth_type(target.this, type_map), type_map)
        # Unwrap nested calls e.g. MakeAdder(10.0)(5.0) if arrow_type metadata is available
        depth = 1
        cur = target
        while type(cur).__name__ == "LambdaCall":
            depth += 1
            cur = cur.this
            while isinstance(cur, exp.Paren):
                cur = cur.this
        if isinstance(cur, exp.Anonymous):
            depth += 1
            fn_low = str(cur.this).strip().lower()
            spec = specs.get(fn_low)
            if spec is not None and spec.arrow_type is not None:
                t_obj = spec.arrow_type
                for _ in range(depth):
                    if hasattr(t_obj, "return_type"):
                        t_obj = t_obj.return_type
                    else:
                        t_obj = None
                        break
                if t_obj is not None and hasattr(t_obj, "to_truth_type"):
                    return _record_truth(node, t_obj.to_truth_type(), type_map)
        return _record_truth(node, TruthType.UNKNOWN, type_map)

    if isinstance(node, exp.Anonymous):
        fn_low = str(node.this).strip().lower()
        if fn_low == "defuzzify":
            return _record_truth(node, TruthType.BOOL, type_map)
        if fn_low in (
            "sigmoid",
            "softmax",
            "entmax",
            "entmax15",
            "entmax_elastic",
            "elastic_entmax",
            "gaussmf",
            "trimf",
            "trapmf",
            "gbell",
            "sigmf",
            "similarity",
            "cosine_similarity",
        ):
            return _record_truth(node, TruthType.FUZZY, type_map)
        if fn_low in specs:
            return _record_truth(node, specs[fn_low].return_type, type_map)
        return _record_truth(node, TruthType.UNKNOWN, type_map)

    # 10. Columns & identifiers
    if isinstance(node, exp.Column):
        cname = (node.name or "").strip().lower()
        tname = (node.table or "").strip().lower()
        if tname and f"{tname}.{cname}" in env_cols:
            return _record_truth(node, env_cols[f"{tname}.{cname}"], type_map)
        if cname in env_cols:
            return _record_truth(node, env_cols[cname], type_map)
        return _record_truth(node, TruthType.UNKNOWN, type_map)

    if cls_name in ("FolProgram", "ConfigBlock"):
        q = node.args.get("query")
        if isinstance(q, exp.Expression):
            return _record_truth(node, get_truth_type(q, type_map), type_map)

    return _record_truth(node, TruthType.UNKNOWN, type_map)


def validate_truth_type_boundaries(
    ast_root: Optional[exp.Expression],
    truth_types: Dict[int, TruthType],
    query_str: str = "",
) -> None:
    """
    Enforce asymmetric type-lattice boundaries (GUARD-03):
    Implicit FUZZY -> BOOL decay is forbidden inside crisp boolean slots
    (`WHERE`, `HAVING`, crisp `IF`, crisp `CASE WHEN`) without explicit `CAST(... AS BOOL AT tau)`
    or `DEFUZZIFY(...)` or switching to `SOFT WHERE` / `SOFT IF` / `SOFT CASE`.
    """
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return
    from .shape_inference import UrsinasCompilerError, get_node_span

    def _raise_decay(cond_node: exp.Expression, slot_label: str) -> None:
        l, s, e = get_node_span(cond_node)
        raise UrsinasCompilerError(
            f"Implicit FUZZY -> BOOL conversion is forbidden in crisp {slot_label}: "
            f"use explicit CAST(<expr> AS BOOL AT 0.5), DEFUZZIFY(<expr>, 0.5), or SOFT {slot_label}.",
            query_str,
            l,
            s,
            e,
        )

    for node in ast_root.walk():
        if type(node) is exp.Where and isinstance(node.this, exp.Expression):
            if get_truth_type(node.this, truth_types) == TruthType.FUZZY:
                _raise_decay(node.this, "WHERE")
        elif isinstance(node, exp.Having) and isinstance(node.this, exp.Expression):
            if get_truth_type(node.this, truth_types) == TruthType.FUZZY:
                _raise_decay(node.this, "HAVING")
        elif type(node) is exp.If and isinstance(node.this, exp.Expression):
            # Inside SoftCase, branches are stored as exp.If nodes; allow those
            if type(node.parent).__name__ != "SoftCase":
                if get_truth_type(node.this, truth_types) == TruthType.FUZZY:
                    _raise_decay(node.this, "IF")
        elif type(node) is exp.Case:
            for branch in node.args.get("ifs") or []:
                if isinstance(branch, exp.If) and isinstance(branch.this, exp.Expression):
                    if get_truth_type(branch.this, truth_types) == TruthType.FUZZY:
                        _raise_decay(branch.this, "CASE WHEN")
