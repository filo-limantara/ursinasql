"""
Plan 43b Phase 0 — Bounded Higher-Order Logic (HOL) Type Algebra & Strong-Normalization Guards.

Provides:
  - `HolType` hierarchy: `BaseHolType`, `TypeVar` (`GenericTypeParam`), `ArrowType`
  - `HolTypeEnv` (`TypeEnv`): type variable declarations, acyclic alias resolution, callable signatures
  - `parse_ast_hol_type`: SQLGlot AST -> `HolType` translator
  - `validate_hol_guards`: enforces HOL-01 .. HOL-06 at compile time:
      * HOL-01: Cyclic / duplicate `DEFINE TYPE` alias rejection
      * HOL-02: Unbounded recursive `DEFINE FUNCTION` rejection (requires `MAX_DEPTH K` in [1, 256])
      * HOL-03: Anti-Y-combinator self-application rejection (`f(f)`)
      * HOL-04: Unapplied callable / `LAMBDA` / partial-application escaping `SELECT` projection rejection
      * HOL-05: GUARD-03 truth-lattice boundary enforcement across HOL arrow parameters & `RETURNS BOOL`
      * HOL-06: Callable & HO argument arity checks + finite-family `FOR ALL` / `THERE EXISTS` validation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from sqlglot import exp

from .fol_types import (
    CallableRegistry,
    CallableSpec,
    TruthType,
    annotate_truth_types,
    get_truth_type,
    truth_from_type_ast,
)
from .shape_inference import UrsinasCompilerError, get_node_span
from .ursinasqlv2 import (
    ConfigBlock,
    DefineFunction,
    DefinePredicate,
    DefineRelation,
    DefineType,
    FolProgram,
    ForAllFamily,
    HolArrowType,
    LambdaCall,
    LambdaExpr,
    LetBinding,
    ThereExistsFamily,
    WithFunction,
)

MAX_RECURSION_DEPTH = 256

_SCALAR_TYPE_ALIASES: Dict[str, str] = {
    "BOOLEAN": "BOOL",
    "INTEGER": "INT",
    "INT32": "INT",
    "INT64": "INT",
    "SMALLINT": "INT",
    "TINYINT": "INT",
    "BIGINT": "INT",
    "DECIMAL": "NUMERIC",
    "NUMBER": "NUMERIC",
    "DOUBLE": "FLOAT",
    "REAL": "FLOAT",
    "FLOAT32": "FLOAT",
    "FLOAT64": "FLOAT",
    "VARCHAR": "STRING",
    "CHAR": "STRING",
    "TEXT": "STRING",
    "STR": "STRING",
    "FUZZYMV": "FUZZY",
    "FUZZYMF": "FUZZY",
}

__all__ = [
    "HolType",
    "BaseHolType",
    "TypeVar",
    "GenericTypeParam",
    "ArrowType",
    "HolTypeEnv",
    "TypeEnv",
    "parse_ast_hol_type",
    "unify_generic_call",
    "instantiate_hol_type",
    "validate_hol_guards",
]

_NUMERIC_BASE_NAMES = frozenset({
    "INT", "INT8", "INT16", "INT32", "INT64", "SHORT", "LONG",
    "FLOAT", "FLOAT8", "FLOAT16", "HALF", "NUMERIC",
})
_TRUTH_COMPAT_NAMES = frozenset({"BOOL", "FUZZY"})


class HolType:
    """Base class for HOL static types."""

    def to_truth_type(self) -> TruthType:
        return TruthType.UNKNOWN

    def pretty(self) -> str:
        return repr(self)


@dataclass(frozen=True)
class BaseHolType(HolType):
    """Named base scalar/domain/table/alias type (e.g. INT, NUMERIC, BOOL, FUZZY, TABLE, Score)."""

    name: str

    def __post_init__(self) -> None:
        raw = (self.name or "ANY").strip()
        canon = _SCALAR_TYPE_ALIASES.get(raw.upper(), raw.upper() if _is_builtin_scalar_name(raw) else raw)
        object.__setattr__(self, "name", canon)

    def to_truth_type(self) -> TruthType:
        up = self.name.upper()
        if up == "BOOL":
            return TruthType.BOOL
        if up == "FUZZY":
            return TruthType.FUZZY
        if up == "NEUTROSOPHIC":
            return TruthType.NEUTROSOPHIC
        if up in ("TABLE", "TEMPORARY TABLE"):
            return TruthType.TABLE
        if up == "STRING":
            return TruthType.STRING
        if up in ("INT", "INT8", "SHORT", "LONG", "FLOAT", "FLOAT8", "FLOAT16", "HALF", "NUMERIC"):
            return TruthType.NUMERIC
        return TruthType.UNKNOWN

    def pretty(self) -> str:
        return self.name


@dataclass(frozen=True)
class TypeVar(HolType):
    """Generic type parameter introduced by `DEFINE TYPE T` or `<T, ...>`."""

    name: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", (self.name or "T").strip())

    def to_truth_type(self) -> TruthType:
        return TruthType.UNKNOWN

    def pretty(self) -> str:
        return self.name


GenericTypeParam = TypeVar


@dataclass(frozen=True)
class ArrowType(HolType):
    """Higher-order callable type constructor (`FUNCTION`, `PREDICATE`, `RELATION`)."""

    kind: str  # "FUNCTION" | "PREDICATE" | "RELATION"
    param_types: Tuple[HolType, ...]
    return_type: HolType

    def __post_init__(self) -> None:
        k = (self.kind or "FUNCTION").strip().upper()
        if k not in ("FUNCTION", "PREDICATE", "RELATION"):
            k = "FUNCTION"
        object.__setattr__(self, "kind", k)

    def to_truth_type(self) -> TruthType:
        return TruthType.CALLABLE

    def pretty(self) -> str:
        params_s = ", ".join(p.pretty() for p in self.param_types)
        if self.kind == "FUNCTION":
            return f"FUNCTION({params_s}) RETURNS {self.return_type.pretty()}"
        return f"{self.kind}({params_s})"


@dataclass
class HolTypeEnv:
    """Scoped symbol & type-alias environment for HOL validation and lowering."""

    type_vars: Set[str] = field(default_factory=set)
    type_aliases: Dict[str, HolType] = field(default_factory=dict)
    callables: Dict[str, ArrowType] = field(default_factory=dict)
    callable_type_params: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    callable_decls: Dict[str, exp.Expression] = field(default_factory=dict)
    let_callable_types: Dict[str, ArrowType] = field(default_factory=dict)

    def resolve(self, t: HolType, _seen: Optional[Set[str]] = None) -> HolType:
        """Resolve named type aliases into their canonical `HolType` safely."""
        seen = set(_seen or ())
        if isinstance(t, ArrowType):
            return ArrowType(
                kind=t.kind,
                param_types=tuple(self.resolve(pt, seen) for pt in t.param_types),
                return_type=self.resolve(t.return_type, seen),
            )
        if isinstance(t, BaseHolType):
            key = t.name.strip().lower()
            if key in self.type_aliases and key not in seen:
                seen.add(key)
                return self.resolve(self.type_aliases[key], seen)
        return t


TypeEnv = HolTypeEnv


def _is_wild_hol_type(t: HolType) -> bool:
    return isinstance(t, TypeVar) or (isinstance(t, BaseHolType) and t.name.upper() == "ANY")


def _contains_type_var(t: HolType) -> bool:
    if isinstance(t, TypeVar):
        return True
    if isinstance(t, ArrowType):
        return any(_contains_type_var(p) for p in t.param_types) or _contains_type_var(t.return_type)
    return False


def _hol_types_compatible(t1: HolType, t2: HolType) -> bool:
    if _is_wild_hol_type(t1) or _is_wild_hol_type(t2):
        return True
    if isinstance(t1, ArrowType) and isinstance(t2, ArrowType):
        if t1.param_types and t2.param_types and len(t1.param_types) != len(t2.param_types):
            return False
        return all(_hol_types_compatible(p1, p2) for p1, p2 in zip(t1.param_types, t2.param_types)) and _hol_types_compatible(
            t1.return_type, t2.return_type
        )
    if isinstance(t1, BaseHolType) and isinstance(t2, BaseHolType):
        n1, n2 = t1.name.upper(), t2.name.upper()
        if n1 == n2:
            return True
        if n1 in _NUMERIC_BASE_NAMES and n2 in _NUMERIC_BASE_NAMES:
            return True
        if n1 in _TRUTH_COMPAT_NAMES and n2 in _TRUTH_COMPAT_NAMES:
            return True
        return False
    return False


def _merge_concrete_types(t1: HolType, t2: HolType) -> HolType:
    if _is_wild_hol_type(t1):
        return t2
    if _is_wild_hol_type(t2):
        return t1
    if isinstance(t1, BaseHolType) and isinstance(t2, BaseHolType):
        n1, n2 = t1.name.upper(), t2.name.upper()
        if n1 in _NUMERIC_BASE_NAMES and n2 in _NUMERIC_BASE_NAMES:
            if "FLOAT" in (n1, n2) or "NUMERIC" in (n1, n2):
                return BaseHolType("FLOAT") if "FLOAT" in (n1, n2) else BaseHolType("NUMERIC")
        if n1 in _TRUTH_COMPAT_NAMES and n2 in _TRUTH_COMPAT_NAMES:
            return BaseHolType("FUZZY") if "FUZZY" in (n1, n2) else BaseHolType("BOOL")
    return t1


def instantiate_hol_type(t: HolType, subst: Dict[str, HolType]) -> HolType:
    """Substitute unified `TypeVar` bindings into `t`."""
    if not subst:
        return t
    if isinstance(t, TypeVar):
        return subst.get(t.name.upper(), t)
    if isinstance(t, ArrowType):
        return ArrowType(
            kind=t.kind,
            param_types=tuple(instantiate_hol_type(p, subst) for p in t.param_types),
            return_type=instantiate_hol_type(t.return_type, subst),
        )
    return t


def unify_generic_call(
    formal_params: Tuple[HolType, ...],
    actual_arg_types: List[HolType],
    env: HolTypeEnv,
    callee_label: str,
    call_node: exp.Expression,
    query_str: str,
) -> Dict[str, HolType]:
    """
    HOL-07: Unify generic `TypeVar` parameters against concrete argument `HolType`s.
    Raises `UrsinasCompilerError` on conflicting concrete types bound to the same `TypeVar`.
    """
    bindings: Dict[str, HolType] = {}

    def _unify(fp: HolType, ap: HolType) -> None:
        rf = env.resolve(fp)
        ra = env.resolve(ap)
        if isinstance(rf, TypeVar):
            if _is_wild_hol_type(ra):
                return
            key = rf.name.upper()
            if key not in bindings:
                bindings[key] = ra
                return
            prev = bindings[key]
            if not _hol_types_compatible(prev, ra):
                l, s, e = _safe_span(call_node)
                raise UrsinasCompilerError(
                    f"HOL-07: Generic type parameter '{rf.name}' unification conflict in call to '{callee_label}': "
                    f"bound to '{prev.pretty()}' and incompatible '{ra.pretty()}'.",
                    query_str,
                    l,
                    s,
                    e,
                )
            bindings[key] = _merge_concrete_types(prev, ra)
            return
        if isinstance(rf, BaseHolType) and rf.name.upper() != "ANY" and not _is_wild_hol_type(ra):
            if not _hol_types_compatible(rf, ra):
                l, s, e = _safe_span(call_node)
                raise UrsinasCompilerError(
                    f"HOL-07: Type mismatch in call to '{callee_label}': expected '{rf.pretty()}', got '{ra.pretty()}'.",
                    query_str,
                    l,
                    s,
                    e,
                )
            return
        if isinstance(rf, ArrowType) and isinstance(ra, ArrowType):
            if rf.param_types and ra.param_types and len(rf.param_types) != len(ra.param_types):
                l, s, e = _safe_span(call_node)
                raise UrsinasCompilerError(
                    f"HOL-07: Higher-order arrow arity mismatch in '{callee_label}': "
                    f"expected {rf.pretty()}, got {ra.pretty()}.",
                    query_str,
                    l,
                    s,
                    e,
                )
            for p_f, p_a in zip(rf.param_types, ra.param_types):
                _unify(p_f, p_a)
            _unify(rf.return_type, ra.return_type)

    for fp, ap in zip(formal_params, actual_arg_types):
        _unify(fp, ap)
    return bindings


def _base_hol_from_truth(tt: TruthType) -> HolType:
    if tt == TruthType.NUMERIC:
        return BaseHolType("NUMERIC")
    if tt == TruthType.STRING:
        return BaseHolType("STRING")
    if tt == TruthType.BOOL:
        return BaseHolType("BOOL")
    if tt == TruthType.FUZZY:
        return BaseHolType("FUZZY")
    if tt == TruthType.TABLE:
        return BaseHolType("TABLE")
    return BaseHolType("ANY")


def _infer_arg_hol_type(
    arg_node: Optional[exp.Expression],
    env: HolTypeEnv,
    truth_types: Dict[int, TruthType],
    callable_specs: Dict[str, CallableSpec],
    let_callable_asts: Dict[str, exp.Expression],
    ho_param_scope: Dict[str, ArrowType],
    tv_set: Set[str],
    _depth: int = 0,
) -> HolType:
    cur = _unwrap_parens(arg_node)
    if cur is None:
        return BaseHolType("ANY")
    if isinstance(cur, (exp.Subquery, exp.Select, exp.Union, exp.Table)):
        return BaseHolType("TABLE")
    if isinstance(cur, LambdaExpr):
        params = tuple(
            parse_ast_hol_type(p.args.get("kind") if isinstance(p, exp.ColumnDef) else None, tv_set)
            for p in (cur.args.get("params") or [])
        )
        ret_tt = get_truth_type(cur.this, truth_types) if isinstance(cur.this, exp.Expression) else TruthType.UNKNOWN
        return ArrowType(kind="FUNCTION", param_types=params, return_type=_base_hol_from_truth(ret_tt))
    if isinstance(cur, exp.Literal):
        return BaseHolType("STRING") if cur.args.get("is_string") else BaseHolType("NUMERIC")
    if isinstance(cur, exp.Boolean):
        return BaseHolType("BOOL")

    bare = _extract_bare_ident_name(cur)
    if bare is not None:
        if bare in ho_param_scope:
            return env.resolve(ho_param_scope[bare])
        if bare in env.let_callable_types:
            return env.resolve(env.let_callable_types[bare])
        if bare in env.callables:
            arr = env.resolve(env.callables[bare])
            if isinstance(arr, ArrowType) and arr.kind == "PREDICATE" and bare in callable_specs:
                spec_rt = callable_specs[bare].return_type
                if spec_rt in (TruthType.BOOL, TruthType.FUZZY, TruthType.NEUTROSOPHIC):
                    return ArrowType(kind="PREDICATE", param_types=arr.param_types, return_type=_base_hol_from_truth(spec_rt))
            return arr

    if isinstance(cur, exp.Anonymous) and _depth < 6:
        fn_low = str(cur.this).strip().lower()
        target_t: Optional[HolType] = None
        if fn_low in ho_param_scope:
            target_t = env.resolve(ho_param_scope[fn_low])
        elif fn_low in env.let_callable_types:
            target_t = env.resolve(env.let_callable_types[fn_low])
        elif fn_low in env.callables:
            target_t = env.resolve(env.callables[fn_low])
        if isinstance(target_t, ArrowType):
            if any(_contains_type_var(p) for p in target_t.param_types):
                sub_args = [
                    _infer_arg_hol_type(a, env, truth_types, callable_specs, let_callable_asts, ho_param_scope, tv_set, _depth + 1)
                    for a in (cur.expressions or [])
                ]
                # Collect non-conflicting bindings for return type instantiation
                try:
                    subst = unify_generic_call(target_t.param_types, sub_args, env, str(cur.this), cur, "")
                    return env.resolve(instantiate_hol_type(target_t.return_type, subst))
                except UrsinasCompilerError:
                    return env.resolve(target_t.return_type)
            return env.resolve(target_t.return_type)

    expr_t = _infer_expr_hol_type(cur, env, ho_param_scope, tv_set)
    if not (isinstance(expr_t, BaseHolType) and expr_t.name.upper() == "ANY"):
        return expr_t
    return _base_hol_from_truth(get_truth_type(cur, truth_types))


def _is_valid_table_arg(
    arg_node: Optional[exp.Expression],
    env: HolTypeEnv,
    ho_param_scope: Dict[str, ArrowType],
    let_callable_asts: Dict[str, exp.Expression],
    tv_set: Set[str],
) -> bool:
    cur = _unwrap_parens(arg_node)
    if cur is None:
        return False
    if isinstance(cur, (exp.Subquery, exp.Select, exp.Union, exp.Table)):
        return True
    if isinstance(cur, (exp.Literal, exp.Boolean, LambdaExpr)):
        return False
    bare = _extract_bare_ident_name(cur)
    if bare is not None:
        if bare in let_callable_asts:
            return False
        if bare in ho_param_scope:
            hp = env.resolve(ho_param_scope[bare])
            return isinstance(hp, BaseHolType) and hp.name.upper() in ("TABLE", "TEMPORARY TABLE")
        if bare in env.callables:
            c = env.resolve(env.callables[bare])
            return isinstance(c, ArrowType) and c.kind == "RELATION" and not c.param_types
        return True
    if isinstance(cur, exp.Anonymous):
        fn_low = str(cur.this).strip().lower()
        if fn_low in env.callables:
            c = env.resolve(env.callables[fn_low])
            if isinstance(c, ArrowType):
                ret = env.resolve(c.return_type)
                return c.kind == "RELATION" or (isinstance(ret, BaseHolType) and ret.name.upper() in ("TABLE", "TEMPORARY TABLE"))
        return False
    return False


def _is_builtin_scalar_name(raw: str) -> bool:
    up = raw.strip().upper()
    return up in {
        "ANY",
        "INT", "INT8", "INT16", "INT32", "INT64", "INTEGER", "SHORT", "LONG", "TINYINT", "SMALLINT", "BIGINT",
        "FLOAT", "FLOAT8", "FLOAT16", "FLOAT32", "FLOAT64", "HALF", "DOUBLE", "REAL", "DECIMAL", "NUMERIC", "NUMBER",
        "BOOL", "BOOLEAN", "FUZZY", "FUZZYMV", "FUZZYMF", "NEUTROSOPHIC",
        "STRING", "VARCHAR", "CHAR", "TEXT", "STR", "TABLE", "TEMPORARY TABLE",
    }


def _safe_span(node: Optional[exp.Expression]) -> Tuple[int, int, int]:
    if node is None:
        return (1, 1, 1)
    try:
        return get_node_span(node)
    except Exception:
        return (1, 1, 1)


def _node_name(node: Any) -> str:
    if node is None:
        return ""
    if hasattr(node, "name") and callable(getattr(type(node), "name", None)) is False:
        try:
            n = node.name
            if isinstance(n, str):
                return n.strip()
        except Exception:
            pass
    if hasattr(node, "this") and isinstance(node.this, str):
        return node.this.strip()
    return str(node).strip()


def _unwrap_parens(node: Optional[exp.Expression]) -> Optional[exp.Expression]:
    cur = node
    while isinstance(cur, exp.Paren):
        cur = cur.this
    return cur


def _extract_raw_type_name(node: Optional[Any]) -> str:
    if node is None:
        return "ANY"
    if isinstance(node, exp.DataType):
        for cand in (
            node.args.get("kind"),
            node.args.get("custom"),
            node.this.value if hasattr(node.this, "value") else node.this,
        ):
            if cand is not None and str(cand).strip() and str(cand).strip().upper() != "UNKNOWN":
                return str(cand).strip()
        return "ANY"
    if isinstance(node, (exp.Identifier, exp.Column)):
        return (node.name or "").strip() or "ANY"
    if isinstance(node, exp.Literal):
        return str(node.this or "").strip() or "ANY"
    return str(node).strip() or "ANY"


def parse_ast_hol_type(
    node: Optional[Any],
    type_vars: Optional[Iterable[str]] = None,
) -> HolType:
    """Translate a SQLGlot type AST node (`HolArrowType`, `DataType`, `Identifier`) into a `HolType`."""
    tv_map: Dict[str, str] = {}
    for tv in type_vars or ():
        s = str(tv).strip()
        if s:
            tv_map[s.upper()] = s

    if node is None:
        return BaseHolType("ANY")

    if isinstance(node, HolArrowType):
        kind_n = node.args.get("kind")
        kind = (kind_n.this if isinstance(kind_n, exp.Literal) else str(kind_n or "FUNCTION")).strip().upper()
        params = tuple(parse_ast_hol_type(p, tv_map.values()) for p in (node.args.get("params") or []))
        if kind == "FUNCTION":
            ret_t = parse_ast_hol_type(node.args.get("returns"), tv_map.values())
        elif kind == "PREDICATE":
            ret_t = BaseHolType("BOOL")
        else:
            ret_t = BaseHolType("TABLE")
        return ArrowType(kind=kind, param_types=params, return_type=ret_t)

    raw = _extract_raw_type_name(node)
    if raw.upper() in tv_map and not _is_builtin_scalar_name(raw):
        return TypeVar(tv_map[raw.upper()])
    return BaseHolType(raw)


def _collect_type_ast_refs(node: Optional[Any]) -> Set[str]:
    """Collect all user-defined type identifiers referenced inside a `HolArrowType` or scalar type AST."""
    refs: Set[str] = set()
    if node is None:
        return refs
    if isinstance(node, HolArrowType):
        for p in node.args.get("params") or []:
            refs |= _collect_type_ast_refs(p)
        refs |= _collect_type_ast_refs(node.args.get("returns"))
        return refs
    raw = _extract_raw_type_name(node)
    if raw and not _is_builtin_scalar_name(raw):
        refs.add(raw.lower())
    return refs


def _collect_all_decls(ast_root: exp.Expression) -> List[Tuple[str, List[exp.Expression]]]:
    """Return `(scope_label, decl_list)` tuples covering top-level preamble and `WITH` clauses."""
    groups: List[Tuple[str, List[exp.Expression]]] = []
    inner_root = ast_root.args.get("query") if isinstance(ast_root, ConfigBlock) else ast_root
    decl_types = (LetBinding, DefineType, DefineFunction, DefinePredicate, DefineRelation, WithFunction)
    if isinstance(inner_root, FolProgram):
        groups.append(("top-level preamble", list(inner_root.args.get("expressions") or [])))
    elif isinstance(inner_root, decl_types):
        groups.append(("statement", [inner_root]))
    for with_node in ast_root.find_all(exp.With):
        params_list = [p for p in (with_node.args.get("params") or []) if isinstance(p, decl_types)]
        if params_list:
            groups.append(("WITH clause", params_list))
    return groups


def _collect_call_refs_for_recursion(node: Optional[exp.Expression], shadowed: Set[str]) -> Set[str]:
    refs: Set[str] = set()
    if node is None or not isinstance(node, exp.Expression):
        return refs
    for sub in node.walk():
        if isinstance(sub, exp.Anonymous):
            fn = str(sub.this).strip().lower()
            if fn and fn not in shadowed:
                refs.add(fn)
        elif isinstance(sub, (exp.Column, exp.Identifier)):
            if isinstance(sub, exp.Column) and sub.args.get("table") is not None:
                continue
            cname = (sub.name or "").strip().lower()
            if cname and cname not in shadowed:
                refs.add(cname)
        elif isinstance(sub, LambdaExpr):
            # Parameters introduced by an inner lambda shadow outer symbols locally
            inner_shadow = set(shadowed) | {
                _param_name(p) for p in (sub.args.get("params") or []) if _param_name(p)
            }
            if isinstance(sub.this, exp.Expression):
                refs |= _collect_call_refs_for_recursion(sub.this, inner_shadow)
    return refs


def _param_name(p: Any) -> str:
    if isinstance(p, exp.ColumnDef) and p.this is not None:
        return _node_name(p.this).lower()
    return _node_name(p).lower()


def _parse_bounded_depth(md_node: Optional[exp.Expression], label: str, query_str: str, anchor: exp.Expression) -> Optional[int]:
    if md_node is None:
        return None
    if isinstance(md_node, exp.Literal) and md_node.is_number and not md_node.args.get("is_string"):
        try:
            fval = float(md_node.this)
            ival = int(fval)
            if fval == ival and 1 <= ival <= MAX_RECURSION_DEPTH:
                return ival
        except (TypeError, ValueError):
            pass
    l, s, e = _safe_span(md_node if isinstance(md_node, exp.Expression) else anchor)
    raise UrsinasCompilerError(
        f"HOL-02: Invalid MAX_DEPTH on {label}: must be an integer constant in [1, {MAX_RECURSION_DEPTH}].",
        query_str,
        l,
        s,
        e,
    )


def _extract_bare_ident_name(node: Optional[exp.Expression]) -> Optional[str]:
    cur = _unwrap_parens(node)
    if isinstance(cur, exp.Column):
        if cur.args.get("table") is not None:
            return None
        return (cur.name or "").strip().lower() or None
    if isinstance(cur, exp.Identifier):
        return (cur.name or "").strip().lower() or None
    return None


def _call_target_and_args(call_node: exp.Expression) -> Tuple[Optional[str], int, List[Optional[exp.Expression]]]:
    """Return `(root_callee_name_lower, extra_call_depth, innermost_or_current_args)`.

    For `fn(a)` (`exp.Anonymous`), depth=1, args=`[a]`.
    For `fn(a)(b)` (`LambdaCall(this=Anonymous)`), depth=2, current args=`[b]`.
    """
    if isinstance(call_node, exp.Anonymous):
        return str(call_node.this).strip().lower(), 1, list(call_node.expressions or [])
    if isinstance(call_node, LambdaCall):
        args = list(call_node.expressions or [])
        depth = 1
        cur = _unwrap_parens(call_node.this)
        while isinstance(cur, LambdaCall):
            depth += 1
            cur = _unwrap_parens(cur.this)
        if isinstance(cur, exp.Anonymous):
            return str(cur.this).strip().lower(), depth + 1, args
        bname = _extract_bare_ident_name(cur)
        if bname:
            return bname, depth, args
        return None, depth, args
    return None, 0, []


def _apply_arrow_levels(arrow_t: HolType, levels: int) -> Optional[HolType]:
    cur: HolType = arrow_t
    for _ in range(levels):
        if isinstance(cur, ArrowType):
            cur = cur.return_type
        else:
            return None
    return cur


def _lambda_arrow_type(lam: LambdaExpr, tv_set: Set[str]) -> ArrowType:
    params = tuple(
        parse_ast_hol_type(p.args.get("kind") if isinstance(p, exp.ColumnDef) else None, tv_set)
        for p in (lam.args.get("params") or [])
    )
    return ArrowType(kind="FUNCTION", param_types=params, return_type=BaseHolType("ANY"))


def _infer_expr_hol_type(
    node: Optional[exp.Expression],
    env: HolTypeEnv,
    ho_param_scope: Dict[str, ArrowType],
    tv_set: Set[str],
) -> HolType:
    cur = _unwrap_parens(node)
    if cur is None:
        return BaseHolType("ANY")
    if isinstance(cur, LambdaExpr):
        return _lambda_arrow_type(cur, tv_set)

    bare = _extract_bare_ident_name(cur)
    if bare is not None:
        if bare in ho_param_scope:
            return env.resolve(ho_param_scope[bare])
        if bare in env.let_callable_types:
            return env.resolve(env.let_callable_types[bare])
        if bare in env.callables:
            return env.resolve(env.callables[bare])
        return BaseHolType("ANY")

    if isinstance(cur, LambdaCall):
        inner_target = _unwrap_parens(cur.this)
        if isinstance(inner_target, LambdaExpr):
            return _infer_expr_hol_type(inner_target.this, env, ho_param_scope, tv_set)
        callee_t = _infer_expr_hol_type(inner_target, env, ho_param_scope, tv_set)
        resolved = env.resolve(callee_t)
        if isinstance(resolved, ArrowType):
            return env.resolve(resolved.return_type)
        return BaseHolType("ANY")

    if isinstance(cur, exp.Anonymous):
        fn_low = str(cur.this).strip().lower()
        base_t: Optional[HolType] = None
        if fn_low in ho_param_scope:
            base_t = ho_param_scope[fn_low]
        elif fn_low in env.let_callable_types:
            base_t = env.let_callable_types[fn_low]
        elif fn_low in env.callables:
            base_t = env.callables[fn_low]
        if base_t is not None:
            resolved = env.resolve(base_t)
            if isinstance(resolved, ArrowType):
                return env.resolve(resolved.return_type)
    return BaseHolType("ANY")


def _truth_from_hol_type(hol_t: HolType, env: HolTypeEnv) -> TruthType:
    res = env.resolve(hol_t)
    if isinstance(res, ArrowType):
        return res.return_type.to_truth_type()
    return res.to_truth_type()


def _infer_callable_truth_type(
    node: Optional[exp.Expression],
    env: HolTypeEnv,
    truth_types: Dict[int, TruthType],
    callable_specs: Dict[str, CallableSpec],
    let_callable_asts: Dict[str, exp.Expression],
    ho_param_scope: Dict[str, ArrowType],
    tv_set: Set[str],
    _seen: Optional[Set[str]] = None,
) -> TruthType:
    cur = _unwrap_parens(node)
    if cur is None:
        return TruthType.UNKNOWN
    if isinstance(cur, LambdaExpr):
        if isinstance(cur.this, exp.Expression):
            tt = get_truth_type(cur.this, truth_types)
            if tt == TruthType.UNKNOWN:
                local_map = annotate_truth_types(cur, callable_specs=callable_specs)
                tt = get_truth_type(cur.this, local_map)
            return tt
        return TruthType.UNKNOWN

    bare = _extract_bare_ident_name(cur)
    if bare is not None:
        seen = set(_seen or ())
        if bare in seen:
            return TruthType.UNKNOWN
        seen.add(bare)
        if bare in let_callable_asts:
            return _infer_callable_truth_type(
                let_callable_asts[bare],
                env,
                truth_types,
                callable_specs,
                let_callable_asts,
                ho_param_scope,
                tv_set,
                seen,
            )
        if bare in ho_param_scope:
            return _truth_from_hol_type(ho_param_scope[bare], env)
        if bare in callable_specs:
            spec_ret = callable_specs[bare].return_type
            if spec_ret in (TruthType.BOOL, TruthType.FUZZY, TruthType.NEUTROSOPHIC):
                return spec_ret
        if bare in env.callables:
            ret_t = _truth_from_hol_type(env.callables[bare], env)
            if ret_t != TruthType.UNKNOWN:
                return ret_t
        if bare in callable_specs:
            return callable_specs[bare].return_type
        return TruthType.UNKNOWN

    hol_t = _infer_expr_hol_type(cur, env, ho_param_scope, tv_set)
    if isinstance(hol_t, ArrowType):
        return _truth_from_hol_type(hol_t, env)
    return TruthType.UNKNOWN


def _crisp_boolean_slot_name(node: exp.Expression) -> Optional[str]:
    """Return the enclosing crisp boolean slot name if any; stop at explicit casts / SOFT clauses."""
    child: Optional[exp.Expression] = node
    cur: Optional[exp.Expression] = node.parent
    while cur is not None:
        cname = type(cur).__name__
        if isinstance(cur, exp.Cast):
            if truth_from_type_ast(cur.args.get("to")) == TruthType.BOOL:
                return None
        if isinstance(cur, exp.Anonymous) and str(cur.this).strip().lower() == "defuzzify":
            return None
        if cname in ("SoftWhere", "SoftIf", "SoftCase"):
            return None
        if type(cur) is exp.Where and child is cur.this:
            return "WHERE"
        if isinstance(cur, exp.Having) and child is cur.this:
            return "HAVING"
        if type(cur) is exp.If and type(cur.parent).__name__ != "SoftCase" and child is cur.this:
            return "IF"
        if type(cur) is exp.Case:
            for br in cur.args.get("ifs") or []:
                if isinstance(br, exp.If) and (child is br or child is br.this):
                    return "CASE WHEN"
        if cname in ("DefineFunction", "DefinePredicate", "DefineRelation", "WithFunction", "FolProgram", "Select"):
            return None
        child = cur
        cur = cur.parent
    return None


def _check_hol01_types(ast_root: exp.Expression, query_str: str) -> HolTypeEnv:
    """HOL-01: Register `DEFINE TYPE` type variables & aliases and reject duplicates or cycles."""
    env = HolTypeEnv()
    type_decls: Dict[str, DefineType] = {}
    type_refs: Dict[str, Set[str]] = {}

    for scope_label, decls in _collect_all_decls(ast_root):
        local_names: Set[str] = set()
        for decl in decls:
            if not isinstance(decl, DefineType):
                continue
            raw_name = _node_name(decl.this)
            key = raw_name.lower()
            l, s, e = _safe_span(decl)
            if not key:
                raise UrsinasCompilerError("HOL-01: DEFINE TYPE requires a non-empty type name.", query_str, l, s, e)
            if key in local_names:
                raise UrsinasCompilerError(
                    f"HOL-01: Duplicate DEFINE TYPE '{raw_name}' in {scope_label}.",
                    query_str,
                    l,
                    s,
                    e,
                )
            local_names.add(key)
            type_decls[key] = decl
            dtype_ast = decl.args.get("dtype")
            if dtype_ast is None:
                env.type_vars.add(raw_name)
                type_refs[key] = set()
            else:
                type_refs[key] = _collect_type_ast_refs(dtype_ast)

    # Filter refs strictly to declared type aliases (type variables have empty refs)
    deps: Dict[str, Set[str]] = {
        k: {r for r in rs if r in type_decls}
        for k, rs in type_refs.items()
    }
    color: Dict[str, int] = {k: 0 for k in type_decls}
    stack: List[str] = []

    def _dfs_type(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(deps.get(u, ())):
            if color[v] == 1:
                idx = stack.index(v)
                cycle = stack[idx:] + [v]
                cycle_str = " -> ".join(cycle)
                l, s, e = _safe_span(type_decls[v])
                raise UrsinasCompilerError(
                    f"HOL-01: Cyclic DEFINE TYPE alias detected ({cycle_str}): type aliases must be acyclic.",
                    query_str,
                    l,
                    s,
                    e,
                )
            elif color[v] == 0:
                _dfs_type(v)
        stack.pop()
        color[u] = 2

    for k in sorted(type_decls):
        if color[k] == 0:
            _dfs_type(k)

    # Populate unresolved raw alias mappings first, then resolve transitively
    tv_set = set(env.type_vars)
    for k, decl in type_decls.items():
        dtype_ast = decl.args.get("dtype")
        if dtype_ast is not None:
            env.type_aliases[k] = parse_ast_hol_type(dtype_ast, tv_set)
    for k in list(env.type_aliases):
        env.type_aliases[k] = env.resolve(env.type_aliases[k])

    return env


def _register_callables_and_check_hol02(
    ast_root: exp.Expression,
    env: HolTypeEnv,
    query_str: str,
) -> Dict[str, str]:
    """Register all callable arrow signatures and enforce HOL-02 (bounded recursive DEFINE FUNCTION).

    Returns `{callable_name_lower: kind}` for all declared callables + non-callable symbol kinds (`LET`, `DOMAIN`, `TYPE`).
    """
    symbol_kinds: Dict[str, str] = {}
    callable_entries: Dict[str, Tuple[str, exp.Expression, Optional[int], Set[str]]] = {}

    for _scope_label, decls in _collect_all_decls(ast_root):
        for decl in decls:
            raw_name = _node_name(decl.this)
            key = raw_name.lower()
            if not key:
                continue
            if isinstance(decl, LetBinding):
                symbol_kinds[key] = "LET"
            elif isinstance(decl, DefineType):
                symbol_kinds[key] = "TYPE"
            elif isinstance(decl, (DefineFunction, DefinePredicate, DefineRelation, WithFunction)):
                kind = (
                    "DEFINE_FUNCTION"
                    if isinstance(decl, DefineFunction)
                    else (
                        "FUNCTION"
                        if isinstance(decl, WithFunction)
                        else ("PREDICATE" if isinstance(decl, DefinePredicate) else "RELATION")
                    )
                )
                symbol_kinds[key] = kind
                md = _parse_bounded_depth(decl.args.get("max_depth"), f"{kind} {raw_name}", query_str, decl)
                shadowed = {_param_name(p) for p in (decl.args.get("params") or []) if _param_name(p)}
                callable_entries[key] = (kind, decl, md, shadowed)

                tparams = tuple(_node_name(tp) for tp in (decl.args.get("type_params") or []) if _node_name(tp))
                local_tvs = set(env.type_vars) | set(tparams)
                param_hols = tuple(
                    parse_ast_hol_type(p.args.get("kind") if isinstance(p, exp.ColumnDef) else None, local_tvs)
                    for p in (decl.args.get("params") or [])
                )
                if isinstance(decl, DefineFunction):
                    ret_ast = decl.args.get("returns")
                    if ret_ast is not None:
                        ret_hol = parse_ast_hol_type(ret_ast, local_tvs)
                    else:
                        body_u = _unwrap_parens(decl.args.get("expression"))
                        if isinstance(body_u, LambdaExpr):
                            ret_hol = _lambda_arrow_type(body_u, local_tvs)
                        else:
                            ret_hol = BaseHolType("ANY")
                    arrow_k = "FUNCTION"
                elif isinstance(decl, DefinePredicate):
                    ret_hol = BaseHolType("BOOL")
                    arrow_k = "PREDICATE"
                elif isinstance(decl, DefineRelation):
                    ret_hol = BaseHolType("TABLE")
                    arrow_k = "RELATION"
                else:
                    ret_hol = BaseHolType("ANY")
                    arrow_k = "FUNCTION"
                env.callables[key] = env.resolve(ArrowType(kind=arrow_k, param_types=param_hols, return_type=ret_hol))
                env.callable_type_params[key] = tparams
                env.callable_decls[key] = decl

    # HOL-02: Enforce MAX_DEPTH bound on cycles involving DEFINE FUNCTION
    deps: Dict[str, Set[str]] = {}
    for key, (_k, decl, _md, shadowed) in callable_entries.items():
        refs = _collect_call_refs_for_recursion(decl.args.get("expression"), shadowed)
        deps[key] = {r for r in refs if r in callable_entries}

    color: Dict[str, int] = {k: 0 for k in callable_entries}
    stack: List[str] = []

    def _dfs_rec(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(deps.get(u, ())):
            if color[v] == 1:
                idx = stack.index(v)
                cycle = stack[idx:] + [v]
                cycle_members = cycle[:-1]
                has_define_fn = any(callable_entries[m][0] == "DEFINE_FUNCTION" for m in cycle_members)
                has_md = any(callable_entries[m][2] is not None for m in cycle_members)
                if has_define_fn and not has_md:
                    l, s, e = _safe_span(callable_entries[v][1])
                    raise UrsinasCompilerError(
                        f"HOL-02: Unbounded recursive DEFINE FUNCTION cycle detected ({' -> '.join(cycle)}): "
                        f"specify MAX_DEPTH K (1 <= K <= {MAX_RECURSION_DEPTH}).",
                        query_str,
                        l,
                        s,
                        e,
                    )
            elif color[v] == 0:
                _dfs_rec(v)
        stack.pop()
        color[u] = 2

    for k in sorted(callable_entries):
        if color[k] == 0:
            _dfs_rec(k)

    return symbol_kinds


def _check_hol03_self_application(ast_root: exp.Expression, query_str: str) -> None:
    """HOL-03: Reject self-application `f(..., f, ...)` of any lambda / callable parameter (anti-Y-combinator)."""

    def _walk(node: Optional[exp.Expression], bound_params: Set[str]) -> None:
        if node is None or not isinstance(node, exp.Expression):
            return
        if isinstance(node, (LambdaExpr, DefineFunction, DefinePredicate, DefineRelation)):
            new_params = {_param_name(p) for p in (node.args.get("params") or []) if _param_name(p)}
            _walk(node.args.get("expression") if not isinstance(node, LambdaExpr) else node.this, bound_params | new_params)
            return

        if bound_params and isinstance(node, (exp.Anonymous, LambdaCall)):
            callee, _depth, args = _call_target_and_args(node)
            if callee and callee in bound_params:
                for arg in args:
                    if _extract_bare_ident_name(arg) == callee:
                        l, s, e = _safe_span(node)
                        raise UrsinasCompilerError(
                            f"HOL-03: Self-application of higher-order parameter '{callee}' ({callee}({callee})) "
                            f"is forbidden (anti-Y-combinator strong-normalization guard).",
                            query_str,
                            l,
                            s,
                            e,
                        )

        for arg_val in node.args.values():
            if isinstance(arg_val, list):
                for ch in arg_val:
                    if isinstance(ch, exp.Expression):
                        _walk(ch, bound_params)
            elif isinstance(arg_val, exp.Expression):
                _walk(arg_val, bound_params)

    _walk(ast_root, set())


def _collect_binder_call_arities(formula: Optional[exp.Expression], binder_low: str) -> Set[int]:
    """Find every call arity with which `binder_low` is invoked inside `formula`."""
    arities: Set[int] = set()
    if formula is None or not isinstance(formula, exp.Expression) or not binder_low:
        return arities
    for sub in formula.walk():
        if isinstance(sub, exp.Anonymous) and str(sub.this).strip().lower() == binder_low:
            arities.add(len(sub.expressions or []))
        elif isinstance(sub, LambdaCall):
            target = _unwrap_parens(sub.this)
            if _extract_bare_ident_name(target) == binder_low:
                arities.add(len(sub.expressions or []))
    return arities


def _callable_kind_and_arity(
    member: Optional[exp.Expression],
    env: HolTypeEnv,
    ho_param_scope: Dict[str, ArrowType],
    tv_set: Set[str],
) -> Tuple[Optional[str], Optional[int]]:
    """Return `(kind_str, param_arity)` if `member` denotes a valid callable, else `(None, None)`."""
    cur = _unwrap_parens(member)
    if cur is None:
        return (None, None)
    if isinstance(cur, LambdaExpr):
        return ("LAMBDA", len(cur.args.get("params") or []))
    bare = _extract_bare_ident_name(cur)
    if bare is not None:
        arr: Optional[HolType] = None
        if bare in ho_param_scope:
            arr = env.resolve(ho_param_scope[bare])
        elif bare in env.let_callable_types:
            arr = env.resolve(env.let_callable_types[bare])
        elif bare in env.callables:
            arr = env.resolve(env.callables[bare])
        if isinstance(arr, ArrowType):
            if arr.kind == "RELATION" and len(arr.param_types) == 0:
                rdecl = env.callable_decls.get(bare)
                if isinstance(rdecl, DefineRelation):
                    rbody = _unwrap_parens(rdecl.args.get("expression"))
                    while isinstance(rbody, exp.Subquery):
                        rbody = _unwrap_parens(rbody.this)
                    if isinstance(rbody, exp.Union):
                        rbody = _unwrap_parens(rbody.this)
                    if isinstance(rbody, exp.Select):
                        exprs = list(rbody.expressions or [])
                        if exprs and not any(
                            isinstance(e, exp.Star) or (isinstance(e, exp.Column) and e.name == "*")
                            for e in exprs
                        ):
                            return ("RELATION", len(exprs))
            return (arr.kind, len(arr.param_types))
        return (None, None)
    inferred = env.resolve(_infer_expr_hol_type(cur, env, ho_param_scope, tv_set))
    if isinstance(inferred, ArrowType):
        return (inferred.kind, len(inferred.param_types))
    return (None, None)


def _scope_params_for_decl(decl: exp.Expression, env: HolTypeEnv) -> Dict[str, ArrowType]:
    tparams = tuple(_node_name(tp) for tp in (decl.args.get("type_params") or []) if _node_name(tp))
    local_tvs = set(env.type_vars) | set(tparams)
    scope: Dict[str, ArrowType] = {}
    for p in decl.args.get("params") or []:
        pname = _param_name(p)
        if pname and isinstance(p, exp.ColumnDef):
            pt = env.resolve(parse_ast_hol_type(p.args.get("kind"), local_tvs))
            if isinstance(pt, ArrowType):
                scope[pname] = pt
    return scope


def _scope_params_for_lambda(lam: LambdaExpr, env: HolTypeEnv, tv_set: Set[str]) -> Dict[str, ArrowType]:
    scope: Dict[str, ArrowType] = {}
    for p in lam.args.get("params") or []:
        pname = _param_name(p)
        if pname and isinstance(p, exp.ColumnDef):
            pt = env.resolve(parse_ast_hol_type(p.args.get("kind"), tv_set))
            if isinstance(pt, ArrowType):
                scope[pname] = pt
    return scope


def _check_hol04_05_06(
    ast_root: exp.Expression,
    env: HolTypeEnv,
    truth_types: Dict[int, TruthType],
    callable_specs: Dict[str, CallableSpec],
    query_str: str,
) -> None:
    """Validate HOL-04 (escaping projections), HOL-05 (GUARD-03 arrow checks), and HOL-06 (arity & family checks)."""
    tv_set = set(env.type_vars)

    # Track LET-bound lambdas / partially applied callables
    let_callable_asts: Dict[str, exp.Expression] = {}
    for _scope_label, decls in _collect_all_decls(ast_root):
        for decl in decls:
            if not isinstance(decl, LetBinding):
                continue
            lname = _node_name(decl.this).lower()
            rhs = decl.args.get("expression")
            if not lname or rhs is None:
                continue
            inferred_t = env.resolve(_infer_expr_hol_type(rhs, env, {}, tv_set))
            dtype_ast = decl.args.get("dtype")
            if isinstance(dtype_ast, HolArrowType):
                inferred_t = env.resolve(parse_ast_hol_type(dtype_ast, tv_set))
            if isinstance(inferred_t, ArrowType):
                env.let_callable_types[lname] = inferred_t
                let_callable_asts[lname] = rhs

    # HOL-05a: Declared DEFINE FUNCTION ... RETURNS BOOL cannot directly return a FUZZY body
    for name, decl in env.callable_decls.items():
        if isinstance(decl, DefineFunction):
            arrow = env.resolve(env.callables[name])
            body = decl.args.get("expression")
            if (
                isinstance(arrow, ArrowType)
                and isinstance(arrow.return_type, BaseHolType)
                and arrow.return_type.name.upper() == "BOOL"
                and isinstance(body, exp.Expression)
            ):
                if get_truth_type(body, truth_types) == TruthType.FUZZY:
                    l, s, e = _safe_span(body)
                    raise UrsinasCompilerError(
                        f"HOL-05: Implicit FUZZY -> BOOL decay in DEFINE FUNCTION '{_node_name(decl.this)}' "
                        f"declared RETURNS BOOL: add explicit CAST(... AS BOOL AT 0.5) or return FUZZY.",
                        query_str,
                        l,
                        s,
                        e,
                    )

    def _walk(node: Optional[exp.Expression], ho_param_scope: Dict[str, ArrowType]) -> None:
        if node is None or not isinstance(node, exp.Expression):
            return

        if isinstance(node, (DefineFunction, DefinePredicate, DefineRelation)):
            sub_scope = dict(ho_param_scope)
            sub_scope.update(_scope_params_for_decl(node, env))
            _walk(node.args.get("expression"), sub_scope)
            return

        if isinstance(node, LambdaExpr):
            sub_scope = dict(ho_param_scope)
            sub_scope.update(_scope_params_for_lambda(node, env, tv_set))
            _walk(node.this, sub_scope)
            return

        # HOL-04: Reject escaping lambdas, bare callables, or partial calls in SELECT projections
        if isinstance(node, exp.Select):
            for proj in node.expressions or []:
                inner = proj.this if isinstance(proj, exp.Alias) else proj
                inner_u = _unwrap_parens(inner)
                if isinstance(inner_u, LambdaExpr):
                    l, s, e = _safe_span(inner_u)
                    raise UrsinasCompilerError(
                        "HOL-04: Unapplied LAMBDA expression cannot escape into SELECT projection.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                inferred_proj = _infer_expr_hol_type(inner_u, env, ho_param_scope, tv_set)
                if isinstance(inferred_proj, ArrowType):
                    l, s, e = _safe_span(inner_u)
                    bare_p = _extract_bare_ident_name(inner_u)
                    if bare_p:
                        raise UrsinasCompilerError(
                            f"HOL-04: Unapplied higher-order callable '{bare_p}' cannot escape into SELECT projection.",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    raise UrsinasCompilerError(
                        "HOL-04: Partially applied higher-order expression returning a callable cannot escape into SELECT projection.",
                        query_str,
                        l,
                        s,
                        e,
                    )

        # HOL-05b & HOL-06a: Direct lambda call or declared callable invocation arity/type checks
        if isinstance(node, LambdaCall):
            lam_target = _unwrap_parens(node.this)
            call_args = list(node.expressions or [])
            if isinstance(lam_target, LambdaExpr):
                lam_params = list(lam_target.args.get("params") or [])
                if len(call_args) != len(lam_params):
                    l, s, e = _safe_span(node)
                    raise UrsinasCompilerError(
                        f"HOL-06: Lambda call arity mismatch: expected {len(lam_params)} argument(s), got {len(call_args)}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
            else:
                callee_t = env.resolve(
                    _infer_arg_hol_type(
                        lam_target, env, truth_types, callable_specs, let_callable_asts, ho_param_scope, tv_set
                    )
                )
                if isinstance(callee_t, ArrowType):
                    if len(call_args) != len(callee_t.param_types):
                        l, s, e = _safe_span(node)
                        raise UrsinasCompilerError(
                            f"HOL-06: Curried callable arity mismatch: expected {len(callee_t.param_types)} argument(s), got {len(call_args)}.",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    _validate_ho_args(node, "<curried>", callee_t, call_args, ho_param_scope)

        elif isinstance(node, exp.Anonymous):
            fn_low = str(node.this).strip().lower()
            call_args = list(node.expressions or [])
            target_arrow: Optional[ArrowType] = None
            if fn_low in ho_param_scope:
                target_arrow = env.resolve(ho_param_scope[fn_low])
            elif fn_low in env.let_callable_types:
                target_arrow = env.resolve(env.let_callable_types[fn_low])
            elif fn_low in env.callables:
                resolved_fn = env.resolve(env.callables[fn_low])
                if isinstance(resolved_fn, ArrowType):
                    target_arrow = resolved_fn
            if target_arrow is not None:
                if len(call_args) != len(target_arrow.param_types):
                    l, s, e = _safe_span(node)
                    raise UrsinasCompilerError(
                        f"HOL-06: Call to '{node.this}' arity mismatch: expected {len(target_arrow.param_types)} argument(s), got {len(call_args)}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                _validate_ho_args(node, str(node.this), target_arrow, call_args, ho_param_scope)

        # HOL-06b: Finite higher-order quantifier family checks (`FOR ALL P IN (...) : ...`)
        if isinstance(node, (ForAllFamily, ThereExistsFamily)):
            kw = "FOR ALL" if isinstance(node, ForAllFamily) else "THERE EXISTS"
            binder_name = _node_name(node.args.get("binder"))
            binder_low = binder_name.lower()
            family = list(node.args.get("family") or [])
            l, s, e = _safe_span(node)
            if not family:
                raise UrsinasCompilerError(
                    f"HOL-06: Finite higher-order {kw} quantifier requires a non-empty callable family.",
                    query_str,
                    l,
                    s,
                    e,
                )
            kind_n = node.args.get("kind")
            req_kind = (
                (kind_n.this if isinstance(kind_n, exp.Literal) else str(kind_n or "")).strip().upper()
                if kind_n is not None
                else ""
            )
            call_arities = _collect_binder_call_arities(node.this, binder_low)
            for member in family:
                m_l, m_s, m_e = _safe_span(member if isinstance(member, exp.Expression) else node)
                mkind, marity = _callable_kind_and_arity(member, env, ho_param_scope, tv_set)
                if mkind is None or marity is None:
                    raise UrsinasCompilerError(
                        f"HOL-06: Member '{member.sql() if hasattr(member, 'sql') else member}' in {kw} family "
                        f"for '{binder_name}' is not a declared callable or LAMBDA.",
                        query_str,
                        m_l,
                        m_s,
                        m_e,
                    )
                if req_kind:
                    if mkind == "LAMBDA" and req_kind not in ("PREDICATE", "FUNCTION"):
                        raise UrsinasCompilerError(
                            f"HOL-06: LAMBDA expression is not valid inside {kw} {req_kind} family '{binder_name}'.",
                            query_str,
                            m_l,
                            m_s,
                            m_e,
                        )
                    if mkind != "LAMBDA" and mkind != req_kind:
                        raise UrsinasCompilerError(
                            f"HOL-06: Callable kind mismatch in {kw} {req_kind} family '{binder_name}': "
                            f"got {mkind} '{member.sql() if hasattr(member, 'sql') else member}'.",
                            query_str,
                            m_l,
                            m_s,
                            m_e,
                        )
                for req_arity in call_arities:
                    if marity != req_arity:
                        raise UrsinasCompilerError(
                            f"HOL-06: Arity mismatch in {kw} family '{binder_name}': "
                            f"body invokes {binder_name}(...) with {req_arity} arg(s), but family member takes {marity}.",
                            query_str,
                            m_l,
                            m_s,
                            m_e,
                        )

        for arg_val in node.args.values():
            if isinstance(arg_val, list):
                for ch in arg_val:
                    if isinstance(ch, exp.Expression):
                        _walk(ch, ho_param_scope)
            elif isinstance(arg_val, exp.Expression):
                _walk(arg_val, ho_param_scope)

    def _validate_ho_args(
        call_node: exp.Expression,
        callee_label: str,
        target_arrow: ArrowType,
        call_args: List[exp.Expression],
        ho_param_scope: Dict[str, ArrowType],
    ) -> None:
        crisp_slot = _crisp_boolean_slot_name(call_node)
        has_generic_tv = any(_contains_type_var(env.resolve(pt)) for pt in target_arrow.param_types)
        if has_generic_tv:
            actual_types = [
                _infer_arg_hol_type(
                    arg_n, env, truth_types, callable_specs, let_callable_asts, ho_param_scope, tv_set
                )
                for arg_n in call_args
            ]
            unify_generic_call(
                tuple(env.resolve(pt) for pt in target_arrow.param_types),
                actual_types,
                env,
                callee_label,
                call_node,
                query_str,
            )

        for idx, (param_t, arg_n) in enumerate(zip(target_arrow.param_types, call_args)):
            resolved_param = env.resolve(param_t)
            if isinstance(resolved_param, BaseHolType) and resolved_param.name.upper() in ("TABLE", "TEMPORARY TABLE"):
                if not _is_valid_table_arg(arg_n, env, ho_param_scope, let_callable_asts, tv_set):
                    l, s, e = _safe_span(arg_n)
                    raise UrsinasCompilerError(
                        f"HOL-06: Argument #{idx + 1} to '{callee_label}' expects TABLE expression or table/relation name.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                continue
            if not isinstance(resolved_param, ArrowType):
                continue
            arg_kind, arg_arity = _callable_kind_and_arity(arg_n, env, ho_param_scope, tv_set)
            if arg_kind is None or arg_arity is None:
                if resolved_param.kind == "PREDICATE" and not resolved_param.param_types and isinstance(arg_n, exp.Expression):
                    expr_tt = get_truth_type(arg_n, truth_types)
                    if expr_tt == TruthType.UNKNOWN:
                        expr_tt = get_truth_type(arg_n, annotate_truth_types(arg_n, callable_specs=callable_specs))
                    if expr_tt in (TruthType.BOOL, TruthType.FUZZY):
                        if expr_tt == TruthType.FUZZY and crisp_slot is not None:
                            l, s, e = _safe_span(arg_n)
                            raise UrsinasCompilerError(
                                f"HOL-05: Implicit FUZZY -> BOOL decay passing FUZZY expression into crisp "
                                f"{resolved_param.pretty()} parameter #{idx + 1} of '{callee_label}' inside crisp {crisp_slot}: "
                                f"use explicit CAST(... AS BOOL AT 0.5) or SOFT {crisp_slot}.",
                                query_str,
                                l,
                                s,
                                e,
                            )
                        continue
                l, s, e = _safe_span(arg_n)
                raise UrsinasCompilerError(
                    f"HOL-06: Argument #{idx + 1} to '{callee_label}' expects callable type {resolved_param.pretty()}, "
                    f"got non-callable expression.",
                    query_str,
                    l,
                    s,
                    e,
                )
            if resolved_param.param_types and arg_arity != len(resolved_param.param_types):
                l, s, e = _safe_span(arg_n)
                raise UrsinasCompilerError(
                    f"HOL-06: Higher-order argument #{idx + 1} to '{callee_label}' expects {len(resolved_param.param_types)} "
                    f"parameter(s) ({resolved_param.pretty()}), got callable taking {arg_arity}.",
                    query_str,
                    l,
                    s,
                    e,
                )
            # HOL-05: FUZZY callable flowing into crisp BOOL arrow parameter
            param_ret = env.resolve(resolved_param.return_type)
            if isinstance(param_ret, BaseHolType) and param_ret.name.upper() == "BOOL":
                arg_truth = _infer_callable_truth_type(
                    arg_n, env, truth_types, callable_specs, let_callable_asts, ho_param_scope, tv_set
                )
                if arg_truth == TruthType.FUZZY:
                    must_reject = (
                        resolved_param.kind == "FUNCTION"
                        or (resolved_param.kind == "PREDICATE" and crisp_slot is not None)
                    )
                    if must_reject:
                        l, s, e = _safe_span(arg_n)
                        slot_hint = f" inside crisp {crisp_slot}" if crisp_slot else ""
                        raise UrsinasCompilerError(
                            f"HOL-05: Implicit FUZZY -> BOOL decay passing FUZZY callable into crisp "
                            f"{resolved_param.pretty()} parameter #{idx + 1} of '{callee_label}'{slot_hint}: "
                            f"use explicit CAST(... AS BOOL AT 0.5) or SOFT {crisp_slot or 'WHERE'}.",
                            query_str,
                            l,
                            s,
                            e,
                        )

    _walk(ast_root, {})


def validate_hol_guards(
    ast_root: Optional[exp.Expression],
    query_str: str = "",
    symbol_table: Optional[Dict[str, Tuple[str, exp.Expression, Optional[int], Set[str]]]] = None,
    truth_types: Optional[Dict[int, TruthType]] = None,
    callable_specs: Optional[Dict[str, CallableSpec]] = None,
) -> Dict[str, Any]:
    """
    Execute all Plan 43b Phase 0 HOL strong-normalization & type safety guards (HOL-01..HOL-06).

    Raises `UrsinasCompilerError` on any violation. Returns `{"type_env": HolTypeEnv}`.
    """
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return {"type_env": HolTypeEnv()}

    env = _check_hol01_types(ast_root, query_str=query_str)
    _register_callables_and_check_hol02(ast_root, env, query_str=query_str)

    # Enrich local CallableSpecs with resolved arrow_type metadata before inference
    specs_map: Dict[str, CallableSpec] = dict(callable_specs or {})
    if not specs_map:
        reg = CallableRegistry.from_ast(ast_root)
        for name, arrow_t in env.callables.items():
            raw_spec = reg.get(name)
            if raw_spec is not None:
                specs_map[name] = CallableSpec(
                    name=raw_spec.name,
                    kind=raw_spec.kind,
                    params=raw_spec.params,
                    return_type=raw_spec.return_type,
                    body_ast=raw_spec.body_ast,
                    max_depth=raw_spec.max_depth,
                    is_learnable=raw_spec.is_learnable,
                    type_params=env.callable_type_params.get(name, ()),
                    arrow_type=arrow_t,
                )
    else:
        for name, arrow_t in env.callables.items():
            if name in specs_map:
                sp = specs_map[name]
                specs_map[name] = CallableSpec(
                    name=sp.name,
                    kind=sp.kind,
                    params=sp.params,
                    return_type=sp.return_type,
                    body_ast=sp.body_ast,
                    max_depth=sp.max_depth,
                    is_learnable=sp.is_learnable,
                    type_params=env.callable_type_params.get(name, sp.type_params),
                    arrow_type=arrow_t,
                )

    tmap = truth_types if truth_types is not None else annotate_truth_types(ast_root, callable_specs=specs_map)

    _check_hol03_self_application(ast_root, query_str=query_str)
    _check_hol04_05_06(ast_root, env, tmap, specs_map, query_str=query_str)

    return {"type_env": env}
