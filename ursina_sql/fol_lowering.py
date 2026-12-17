"""
Plan 43 — FOL Guard Engine & Lowering Infrastructure (`ursina_sql/fol_lowering.py`).

Phase 1 provides the static verification & security safety rails (GUARD-01..04):
  1. Pure Declarative Core scoping checks (forbids mutable/duplicate LET rebinding
     and post-query declarations).
  2. Declaration DAG dependency & cycle analysis (rejects cycles in LET/FUNCTION/DOMAIN
     and rejects self/mutual recursion in DEFINE PREDICATE / DEFINE RELATION unless
     explicitly bounded by MAX_DEPTH K in [1, 256]).
  3. Cartesian-join O(N^2) DoS guard on FOR ALL / THERE EXISTS quantifiers (requires ON
     condition, declared finite DOMAIN source, or explicit CROSS_OK opt-in).
  4. Quantifier nesting bound (MAX_QUANTIFIER_DEPTH = 4) and expanded AST budget
     (MAX_EXPANDED_AST_NODES = 25000).
  5. Hygienic single-underscore CTE name allocator (`_fol_<prefix>_<idx>`, zero dunders)
     compatible with SEC-2 / SEC-5 `_validate_body_lines`.
  6. Truth-type lattice annotation & crisp/fuzzy boundary validation (GUARD-03).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from sqlglot import exp

from .fol_domains import (
    DomainSpec,
    SchemaBindingSpec,
    build_domain_check_ast,
    build_domain_hinge_loss_ast,
    extract_domain_spec,
    extract_schema_binding,
)
from .fol_types import (
    CallableRegistry,
    CallableSpec,
    TruthType,
    annotate_truth_types,
    get_truth_type,
    parse_quantifier_mode,
    truth_from_type_ast,
    validate_truth_type_boundaries,
)
from .hol_types import validate_hol_guards
from .shape_inference import UrsinasCompilerError
from .ursinasqlv2 import (
    BoundedLoop,
    ConfigBlock,
    DefineDomain,
    DefineFunction,
    DefinePredicate,
    DefineRelation,
    DefineSchema,
    DefineType,
    FolProgram,
    ForAll,
    ForAllFamily,
    LetBinding,
    ThereExists,
    ThereExistsFamily,
    UrsinaSQL,
    WithFunction,
)

MAX_QUANTIFIER_DEPTH = 4
MAX_EXPANDED_AST_NODES = 25000
MAX_RECURSION_DEPTH = 256
MAX_PREDICATE_EXPAND_DEPTH = 32

_QUANTIFIER_NODE_TYPES = (ForAll, ThereExists, ForAllFamily, ThereExistsFamily, exp.Exists, exp.All, exp.Any)
_COMPOUND_SUBST_NODES = (
    exp.Add,
    exp.Sub,
    exp.Mul,
    exp.Div,
    exp.Mod,
    exp.Pow,
    exp.And,
    exp.Or,
    exp.Neg,
    exp.Not,
    exp.If,
    exp.Case,
    exp.EQ,
    exp.NEQ,
    exp.LT,
    exp.LTE,
    exp.GT,
    exp.GTE,
)
_BUILTIN_SCHEMA_TYPES = frozenset({
    "INT", "INT8", "INT16", "INT32", "INT64", "INTEGER", "SHORT", "LONG", "TINYINT", "SMALLINT", "BIGINT",
    "FLOAT", "FLOAT8", "FLOAT16", "FLOAT32", "FLOAT64", "FLOAT8E4", "FLOAT8E5", "HALF", "DOUBLE", "REAL",
    "DECIMAL", "NUMERIC", "NUMBER", "BOOL", "BOOLEAN", "FUZZY", "FUZZYMV", "FUZZYMF",
    "STRING", "VARCHAR", "CHAR", "TEXT", "TABLE", "TEMPORARY TABLE",
})

__all__ = [
    "MAX_QUANTIFIER_DEPTH",
    "MAX_EXPANDED_AST_NODES",
    "MAX_RECURSION_DEPTH",
    "MAX_PREDICATE_EXPAND_DEPTH",
    "allocate_fol_cte_name",
    "validate_fol_guards",
    "lower_fol_phase2",
    "lower_fol_phase3",
]


def _count_ast_nodes(node: Optional[exp.Expression]) -> int:
    if node is None or not isinstance(node, exp.Expression):
        return 0
    return sum(1 for _ in node.walk())


def _safe_node_span(node: Optional[exp.Expression]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Iterative span lookup immune to deep AST RecursionError."""
    if node is None or not isinstance(node, exp.Expression):
        return None, None, None
    for idx, sub in enumerate(node.walk()):
        meta = getattr(sub, "meta", None)
        if meta and "line" in meta:
            return meta.get("line"), meta.get("col"), meta.get("end", meta.get("col"))
        if idx >= 128:
            break
    return None, None, None


def allocate_fol_cte_name(prefix: str, used_names: Set[str]) -> str:
    """
    Allocate a unique hygienic single-underscore CTE name (`_fol_<clean>_<idx>`).
    Never produces leading/trailing double underscores (`__`), complying with SEC-2/SEC-5.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", (prefix or "q").strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_") or "q"
    idx = 0
    while True:
        cand = f"_fol_{cleaned}_{idx}"
        if cand.lower() not in used_names:
            used_names.add(cand.lower())
            return cand
        idx += 1


def _parse_bounded_max_depth(
    node: Optional[exp.Expression],
    label: str,
    query_str: str,
    err_node: Optional[exp.Expression],
) -> Optional[int]:
    if node is None:
        return None
    span_target = node if isinstance(node, exp.Expression) else err_node
    l, s, e = _safe_node_span(span_target) if span_target is not None else (None, None, None)

    val: Optional[int] = None
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        try:
            f = -float(node.this.this)
            if f.is_integer():
                val = int(f)
        except (TypeError, ValueError):
            val = None
    elif isinstance(node, exp.Literal) and node.is_number:
        try:
            f = float(node.this)
            if f.is_integer():
                val = int(f)
        except (TypeError, ValueError):
            val = None

    if val is None or val < 1 or val > MAX_RECURSION_DEPTH:
        node_desc = node.sql(dialect=UrsinaSQL) if isinstance(node, exp.Expression) else repr(node)
        raise UrsinasCompilerError(
            f"{label} MAX_DEPTH must be a static integer in [1, {MAX_RECURSION_DEPTH}], got {node_desc}.",
            query_str,
            l,
            s,
            e,
        )
    return val


def _decl_name(node: exp.Expression) -> str:
    if node.this is None:
        return ""
    return (node.this.name if hasattr(node.this, "name") else str(node.this)).strip()


def _decl_param_names(node: exp.Expression) -> Set[str]:
    names: Set[str] = set()
    for p in node.args.get("params") or []:
        if isinstance(p, exp.ColumnDef) and p.this is not None:
            names.add((p.this.name if hasattr(p.this, "name") else str(p.this)).strip().lower())
        elif p is not None:
            names.add((p.name if hasattr(p, "name") else str(p)).strip().lower())
    return names


def _collect_symbol_refs(node: Optional[exp.Expression], shadowed: Set[str]) -> Set[str]:
    refs: Set[str] = set()
    if node is None or not isinstance(node, exp.Expression):
        return refs
    for sub in node.walk():
        if isinstance(sub, exp.Anonymous):
            refs.add(str(sub.this).strip().lower())
        elif isinstance(sub, exp.Table) and sub.name:
            refs.add(sub.name.strip().lower())
        elif isinstance(sub, exp.Column) and not sub.table and not sub.db:
            cname = (sub.name or "").strip().lower()
            if cname and cname not in shadowed:
                refs.add(cname)
        elif isinstance(sub, exp.Var) and sub.name:
            refs.add(sub.name.strip().lower())
    return refs


def _max_quantifier_depth_in_ast(
    node: Any,
    symbol_table: Dict[str, Tuple[str, exp.Expression, Optional[int], Set[str]]],
    depth_cache: Dict[str, int],
    visiting_preds: Optional[Set[str]] = None,
) -> int:
    if node is None or not isinstance(node, exp.Expression):
        return 0
    if visiting_preds is None:
        visiting_preds = set()

    if isinstance(node, exp.Anonymous):
        fn_key = str(node.this).strip().lower()
        pred_d = 0
        if fn_key in symbol_table and symbol_table[fn_key][0] == "PREDICATE" and fn_key not in visiting_preds:
            if fn_key not in depth_cache:
                visiting_preds.add(fn_key)
                body = symbol_table[fn_key][1].args.get("expression")
                depth_cache[fn_key] = _max_quantifier_depth_in_ast(body, symbol_table, depth_cache, visiting_preds)
                visiting_preds.remove(fn_key)
            pred_d = depth_cache[fn_key]
        arg_d = max(
            (_max_quantifier_depth_in_ast(arg, symbol_table, depth_cache, visiting_preds) for arg in (node.expressions or [])),
            default=0,
        )
        return max(pred_d, arg_d)

    child_max = 0
    for arg_val in node.args.values():
        if isinstance(arg_val, list):
            for ch in arg_val:
                if isinstance(ch, exp.Expression):
                    child_max = max(
                        child_max,
                        _max_quantifier_depth_in_ast(ch, symbol_table, depth_cache, visiting_preds),
                    )
        elif isinstance(arg_val, exp.Expression):
            child_max = max(
                child_max,
                _max_quantifier_depth_in_ast(arg_val, symbol_table, depth_cache, visiting_preds),
            )

    if isinstance(node, _QUANTIFIER_NODE_TYPES):
        return 1 + child_max
    return child_max


def validate_fol_guards(
    ast_root: Optional[exp.Expression],
    query_str: str = "",
    schema_meta: Optional[Dict[str, Any]] = None,
    known_domains: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Execute all Plan 43 Phase 1 compiler & security guards on a parsed SQLGlot AST.

    Raises `UrsinasCompilerError` on any violation of GUARD-01..GUARD-04.
    """
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return {
            "symbols": {},
            "callable_specs": {},
            "domains": set(),
            "truth_types": {},
            "max_quantifier_depth": 0,
            "ast_node_count": 0,
        }

    # 1. Expanded AST node budget guard (GUARD-04 / DoS protection)
    node_count = _count_ast_nodes(ast_root)
    if node_count > MAX_EXPANDED_AST_NODES:
        l, s, e = _safe_node_span(ast_root)
        raise UrsinasCompilerError(
            f"Query AST exceeded MAX_EXPANDED_AST_NODES budget ({node_count} > {MAX_EXPANDED_AST_NODES}).",
            query_str,
            l,
            s,
            e,
        )

    inner_root = ast_root.args.get("query") if isinstance(ast_root, ConfigBlock) else ast_root

    # 2. GUARD-01: Reject declarations placed after the trailing query
    if isinstance(inner_root, FolProgram):
        trailing = inner_root.args.get("trailing_decls") or []
        if trailing:
            bad = trailing[0]
            l, s, e = _safe_node_span(bad)
            raise UrsinasCompilerError(
                f"Post-query declaration '{bad.sql(dialect=UrsinaSQL)}' is forbidden in Pure Declarative Core; "
                f"place all LET / DECLARE / DEFINE statements before the query.",
                query_str,
                l,
                s,
                e,
            )

    # 3. Collect declarations per scope & enforce immutable LET / unique declaration names (GUARD-01)
    let_bindings: Dict[str, LetBinding] = {}
    domains: Set[str] = {str(d).strip().lower() for d in (known_domains or []) if str(d).strip()}
    schemas: Dict[str, DefineSchema] = {}
    # symbol_table[key] = (kind, ast_node, max_depth_int_or_None, shadowed_params)
    symbol_table: Dict[str, Tuple[str, exp.Expression, Optional[int], Set[str]]] = {}

    def _register_decl_list(decls: List[exp.Expression], scope_label: str) -> None:
        local_callables: Set[str] = set()
        for decl in decls:
            raw_name = _decl_name(decl)
            key = raw_name.lower()
            l, s, e = _safe_node_span(decl)

            if isinstance(decl, LetBinding):
                if not key:
                    raise UrsinasCompilerError("LET binding requires a non-empty identifier.", query_str, l, s, e)
                if key in let_bindings:
                    raise UrsinasCompilerError(
                        f"Mutable or duplicate LET rebinding of '{raw_name}' is forbidden in Pure Declarative Core.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                let_bindings[key] = decl
                symbol_table[key] = ("LET", decl, None, set())
            elif isinstance(decl, DefineDomain):
                if not key:
                    raise UrsinasCompilerError("DEFINE DOMAIN requires a non-empty domain name.", query_str, l, s, e)
                if key in symbol_table and symbol_table[key][0] == "DOMAIN":
                    raise UrsinasCompilerError(
                        f"Duplicate DEFINE DOMAIN '{raw_name}' in {scope_label}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                domains.add(key)
                symbol_table[key] = ("DOMAIN", decl, None, {"value"})
            elif isinstance(decl, DefineSchema):
                if not key:
                    raise UrsinasCompilerError("DEFINE SCHEMA ON requires a non-empty target name.", query_str, l, s, e)
                if key in schemas:
                    raise UrsinasCompilerError(
                        f"Duplicate DEFINE SCHEMA ON '{raw_name}' in {scope_label}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                schemas[key] = decl
            elif isinstance(decl, DefineType):
                if not key:
                    raise UrsinasCompilerError("DEFINE TYPE requires a non-empty type name.", query_str, l, s, e)
                if key in symbol_table and symbol_table[key][0] == "TYPE":
                    raise UrsinasCompilerError(
                        f"HOL-01: Duplicate DEFINE TYPE '{raw_name}' in {scope_label}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                symbol_table[key] = ("TYPE", decl, None, set())
            elif isinstance(decl, (DefineRelation, DefinePredicate, DefineFunction, WithFunction)):
                kind = (
                    "RELATION"
                    if isinstance(decl, DefineRelation)
                    else (
                        "PREDICATE"
                        if isinstance(decl, DefinePredicate)
                        else ("DEFINE_FUNCTION" if isinstance(decl, DefineFunction) else "FUNCTION")
                    )
                )
                label_kind = "FUNCTION" if kind == "DEFINE_FUNCTION" else kind
                if not key:
                    raise UrsinasCompilerError(f"DEFINE {label_kind} requires a non-empty name.", query_str, l, s, e)
                if key in local_callables:
                    raise UrsinasCompilerError(
                        f"Duplicate declaration of '{raw_name}' in {scope_label}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                local_callables.add(key)
                md_label = f"HOL-02 DEFINE FUNCTION {raw_name}" if kind == "DEFINE_FUNCTION" else f"{label_kind} {raw_name}"
                md = _parse_bounded_max_depth(decl.args.get("max_depth"), md_label, query_str, decl)
                symbol_table[key] = (kind, decl, md, _decl_param_names(decl))

    if isinstance(inner_root, FolProgram):
        _register_decl_list(list(inner_root.args.get("expressions") or []), "top-level preamble")
    elif isinstance(inner_root, (LetBinding, DefineDomain, DefineSchema, DefineType, DefineFunction, DefineRelation, DefinePredicate)):
        _register_decl_list([inner_root], "statement")

    for with_node in ast_root.find_all(exp.With):
        params_list = [
            p
            for p in (with_node.args.get("params") or [])
            if isinstance(p, (LetBinding, DefineDomain, DefineSchema, DefineType, DefineFunction, DefineRelation, DefinePredicate, WithFunction))
        ]
        _register_decl_list(params_list, "WITH clause")

    # 3b. Validate domain references inside DEFINE SCHEMA ON bindings
    for tbl_key, schema_node in schemas.items():
        tbl_raw = _decl_name(schema_node) or tbl_key
        for col_def in schema_node.args.get("expressions") or []:
            if not isinstance(col_def, exp.ColumnDef) or col_def.this is None:
                continue
            col_raw = col_def.this.name if hasattr(col_def.this, "name") else str(col_def.this)
            kind_node = col_def.args.get("kind")
            raw_type = ""
            if isinstance(kind_node, exp.DataType):
                cand = (
                    kind_node.args.get("kind")
                    or kind_node.args.get("custom")
                    or (kind_node.this.value if hasattr(kind_node.this, "value") else kind_node.this)
                )
                raw_type = str(cand or "").strip()
            elif kind_node is not None:
                raw_type = (kind_node.name if hasattr(kind_node, "name") else str(kind_node)).strip()
            if raw_type and raw_type.upper() not in _BUILTIN_SCHEMA_TYPES and raw_type.lower() not in domains:
                l, s, e = _safe_node_span(col_def)
                raise UrsinasCompilerError(
                    f"Undefined domain '{raw_type}' referenced in DEFINE SCHEMA ON {tbl_raw} (column '{col_raw}').",
                    query_str,
                    l,
                    s,
                    e,
                )

    # 4. GUARD-04a: Dependency DAG & Cycle Detection
    deps: Dict[str, Set[str]] = {}
    for key, (kind, decl, _md, shadowed) in symbol_table.items():
        if kind == "TYPE":
            deps[key] = set()
            continue
        refs: Set[str] = set()
        if isinstance(decl, LetBinding):
            refs |= _collect_symbol_refs(decl.args.get("expression"), shadowed)
        elif isinstance(decl, DefineDomain):
            refs |= _collect_symbol_refs(decl.args.get("check"), shadowed)
            q_refs = _collect_symbol_refs(decl.args.get("query"), shadowed)
            # Allow `DEFINE DOMAIN T AS (SELECT * FROM T)` to wrap the catalog table T without false self-cycle
            q_refs.discard(key)
            refs |= q_refs
        else:
            refs |= _collect_symbol_refs(decl.args.get("expression"), shadowed)
        deps[key] = {r for r in refs if r in symbol_table and symbol_table[r][0] != "TYPE"}

    color: Dict[str, int] = {k: 0 for k in symbol_table}  # 0=unvisited, 1=visiting, 2=done
    stack: List[str] = []

    def _dfs_cycle(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(deps.get(u, ())):
            if color[v] == 1:
                idx = stack.index(v)
                cycle = stack[idx:] + [v]
                cycle_members = cycle[:-1]
                non_rec_kinds = [
                    (m, symbol_table[m][0])
                    for m in cycle_members
                    if symbol_table[m][0] in ("LET", "FUNCTION", "DOMAIN")
                ]
                cycle_str = " -> ".join(cycle)
                anchor = symbol_table[v][1]
                l, s, e = _safe_node_span(anchor)
                if non_rec_kinds:
                    bad_name, bad_kind = non_rec_kinds[0]
                    raise UrsinasCompilerError(
                        f"Cyclic dependency forbidden in {bad_kind} '{bad_name}': {cycle_str}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                has_max_depth = any(symbol_table[m][2] is not None for m in cycle_members)
                if not has_max_depth:
                    has_define_fn = any(symbol_table[m][0] == "DEFINE_FUNCTION" for m in cycle_members)
                    if has_define_fn:
                        raise UrsinasCompilerError(
                            f"HOL-02: Unbounded recursive DEFINE FUNCTION cycle detected ({cycle_str}): specify MAX_DEPTH K (1 <= K <= {MAX_RECURSION_DEPTH}).",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    raise UrsinasCompilerError(
                        f"Unbounded recursive FOL cycle detected ({cycle_str}): specify MAX_DEPTH K (1 <= K <= {MAX_RECURSION_DEPTH}).",
                        query_str,
                        l,
                        s,
                        e,
                    )
            elif color[v] == 0:
                _dfs_cycle(v)
        stack.pop()
        color[u] = 2

    for sym_key in sorted(symbol_table):
        if color[sym_key] == 0:
            _dfs_cycle(sym_key)

    # 5. Truth-type lattice annotation & crisp/fuzzy boundary validation (GUARD-03) + HOL Guards
    callable_specs: Dict[str, CallableSpec] = {}
    for key, (kind, decl, md, _shadowed) in symbol_table.items():
        if kind in ("FUNCTION", "DEFINE_FUNCTION", "PREDICATE", "RELATION"):
            spec_kind = "FUNCTION" if kind == "DEFINE_FUNCTION" else kind
            if spec_kind == "RELATION":
                ret_t = TruthType.TABLE
            elif kind == "DEFINE_FUNCTION":
                explicit_ret = truth_from_type_ast(decl.args.get("returns"))
                ret_t = explicit_ret if explicit_ret != TruthType.UNKNOWN else TruthType.UNKNOWN
            else:
                ret_t = TruthType.UNKNOWN  # inferred from body below when annotated
            tparams = tuple(
                (tp.name if hasattr(tp, "name") else str(tp)).strip()
                for tp in (decl.args.get("type_params") or [])
                if tp is not None
            )
            params_t = tuple(
                (
                    (p.this.name if hasattr(p, "this") and hasattr(p.this, "name") else str(p)).lower(),
                    p.args["kind"].sql(dialect=UrsinaSQL) if isinstance(p, exp.ColumnDef) and p.args.get("kind") else "ANY",
                )
                for p in (decl.args.get("params") or [])
            )
            body_ast = decl.args.get("expression")
            callable_specs[key] = CallableSpec(
                name=key,
                kind=spec_kind,
                params=params_t,
                return_type=ret_t,
                body_ast=body_ast,
                max_depth=md,
                is_learnable=CallableRegistry.is_learnable_body(body_ast),
                type_params=tparams,
            )

    truth_types = annotate_truth_types(ast_root, schema_meta=schema_meta, callable_specs=None)
    # Refine CallableSpec return types with inferred body truth types
    for key, spec in list(callable_specs.items()):
        if spec.kind in ("PREDICATE", "FUNCTION") and spec.body_ast is not None:
            sym_entry = symbol_table.get(key)
            if sym_entry and sym_entry[0] == "DEFINE_FUNCTION":
                explicit_ret = truth_from_type_ast(sym_entry[1].args.get("returns"))
            else:
                explicit_ret = TruthType.UNKNOWN
            inferred_ret = (
                explicit_ret
                if explicit_ret != TruthType.UNKNOWN
                else get_truth_type(spec.body_ast, truth_types)
            )
            if inferred_ret in (TruthType.UNKNOWN, TruthType.TABLE) and spec.kind == "PREDICATE":
                inferred_ret = TruthType.BOOL
            callable_specs[key] = CallableSpec(
                name=spec.name,
                kind=spec.kind,
                params=spec.params,
                return_type=inferred_ret,
                body_ast=spec.body_ast,
                max_depth=spec.max_depth,
                is_learnable=spec.is_learnable,
                type_params=spec.type_params,
                arrow_type=spec.arrow_type,
            )
    callable_reg = CallableRegistry()
    for spec in callable_specs.values():
        callable_reg.register(spec)
    if callable_specs:
        truth_types = annotate_truth_types(ast_root, schema_meta=schema_meta, callable_specs=callable_specs)

    validate_truth_type_boundaries(ast_root, truth_types, query_str=query_str)
    hol_info = validate_hol_guards(
        ast_root,
        query_str=query_str,
        symbol_table=symbol_table,
        truth_types=truth_types,
        callable_specs=callable_specs,
    )

    # 6. GUARD-04b: Cartesian-join quantifier safety validation
    for qnode in ast_root.walk():
        if isinstance(qnode, (ForAll, ThereExists)):
            source = qnode.args.get("source")
            on_expr = qnode.args.get("on")
            cross_ok = bool(qnode.args.get("cross_ok"))
            src_name = ""
            if isinstance(source, exp.Table):
                src_name = (source.name or "").strip().lower()
            elif source is not None:
                src_name = str(source).strip().lower()
            is_bounded_domain = src_name in domains
            if on_expr is None and not cross_ok and not is_bounded_domain:
                l, s, e = _safe_node_span(qnode)
                kw = "FOR ALL" if isinstance(qnode, ForAll) else "THERE EXISTS"
                raise UrsinasCompilerError(
                    f"Unjoined Cartesian {kw} over '{src_name or source}' is forbidden: "
                    f"add an ON <join_condition> predicate, quantify over a DEFINE DOMAIN source, or opt in explicitly with CROSS_OK.",
                    query_str,
                    l,
                    s,
                    e,
                )

    # 7. GUARD-04c: Quantifier nesting depth validation (including transitive predicate calls)
    depth_cache: Dict[str, int] = {}
    max_q_depth = _max_quantifier_depth_in_ast(ast_root, symbol_table, depth_cache)
    if max_q_depth > MAX_QUANTIFIER_DEPTH:
        l, s, e = _safe_node_span(ast_root)
        raise UrsinasCompilerError(
            f"Quantifier nesting depth {max_q_depth} exceeded MAX_QUANTIFIER_DEPTH ({MAX_QUANTIFIER_DEPTH}).",
            query_str,
            l,
            s,
            e,
        )

    return {
        "symbols": symbol_table,
        "callable_specs": callable_specs,
        "callable_registry": callable_reg,
        "domains": domains,
        "schemas": schemas,
        "truth_types": truth_types,
        "hol_type_env": hol_info["type_env"],
        "max_quantifier_depth": max_q_depth,
        "ast_node_count": node_count,
    }


# ---------------------------------------------------------------------------
# Phase 2 Lowering: LET, DEFINE DOMAIN, DEFINE SCHEMA ON, DEFINE RELATION
# ---------------------------------------------------------------------------


def _extract_config_settings(tree: exp.Expression, query_str: str) -> Dict[str, Any]:
    """Read domain_mode, model_mode, domain_penalty_weight, and quantifier settings from ConfigBlock."""
    settings: Dict[str, Any] = {
        "domain_mode": "strict",
        "model_mode": "",
        "domain_penalty_weight": 1.0,
        "quantifier_mode": "pmean",
        "quantifier_p": 2.0,
        "quantifier_tau": 0.2,
    }
    if not isinstance(tree, ConfigBlock):
        return settings

    for prop in tree.expressions or []:
        if prop.__class__.__name__ != "ConfigProperty":
            continue
        k = (prop.this.name if hasattr(prop.this, "name") else str(prop.this)).strip().lower()
        val_node = prop.expression
        if k == "domain_mode":
            raw = (
                str(val_node.this)
                if isinstance(val_node, exp.Literal)
                else (val_node.name if hasattr(val_node, "name") else str(val_node))
            )
            dm = raw.strip().strip("'\"").lower()
            if dm not in ("strict", "filter", "soft"):
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(
                    f"Unsupported domain_mode '{dm}'. Expected 'strict', 'filter', or 'soft'.",
                    query_str,
                    l,
                    s,
                    e,
                )
            settings["domain_mode"] = dm
        elif k == "model_mode":
            raw = str(val_node.this) if isinstance(val_node, exp.Literal) else str(val_node or "")
            settings["model_mode"] = raw.strip().strip("'\"").lower()
        elif k == "domain_penalty_weight":
            try:
                if isinstance(val_node, exp.Neg) and isinstance(val_node.this, exp.Literal):
                    w = -float(val_node.this.this)
                else:
                    w = float(val_node.this if isinstance(val_node, exp.Literal) else str(val_node))
            except (TypeError, ValueError) as exc:
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(
                    f"domain_penalty_weight must be a non-negative float literal.",
                    query_str,
                    l,
                    s,
                    e,
                ) from exc
            if w < 0.0:
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(
                    f"domain_penalty_weight must be >= 0.0, got {w}.",
                    query_str,
                    l,
                    s,
                    e,
                )
            settings["domain_penalty_weight"] = w
        elif k == "quantifier_mode":
            raw = (
                str(val_node.this)
                if isinstance(val_node, exp.Literal)
                else (val_node.name if hasattr(val_node, "name") else str(val_node))
            )
            try:
                settings["quantifier_mode"] = parse_quantifier_mode(raw)
            except ValueError as exc:
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(str(exc), query_str, l, s, e) from exc
        elif k in ("quantifier_p", "quantifier_tau"):
            try:
                if isinstance(val_node, exp.Neg) and isinstance(val_node.this, exp.Literal):
                    fval = -float(val_node.this.this)
                else:
                    fval = float(val_node.this if isinstance(val_node, exp.Literal) else str(val_node))
            except (TypeError, ValueError) as exc:
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(f"{k} must be a positive float literal.", query_str, l, s, e) from exc
            if fval <= 0.0:
                l, s, e = _safe_node_span(prop)
                raise UrsinasCompilerError(f"{k} must be > 0.0, got {fval}.", query_str, l, s, e)
            settings[k] = fval
    return settings


def _inject_loss_id(tree: exp.Expression, loss_cte_name: str) -> None:
    """Append `loss_cte_name` to ConfigBlock's `loss_id` (or `loss_var_name`) property."""
    if not isinstance(tree, ConfigBlock):
        return
    for prop in tree.expressions or []:
        if prop.__class__.__name__ != "ConfigProperty":
            continue
        k = (prop.this.name if hasattr(prop.this, "name") else str(prop.this)).strip().lower()
        if k not in ("loss_id", "loss_var_name"):
            continue
        cur = prop.expression
        new_lit = exp.Literal.string(loss_cte_name)
        if isinstance(cur, exp.Array):
            existing = list(cur.expressions or [])
            if not any(isinstance(x, exp.Literal) and str(x.this) == loss_cte_name for x in existing):
                cur.set("expressions", existing + [new_lit])
        else:
            prop.set("expression", exp.Array(expressions=[cur.copy(), new_lit]))
        return


def _unwrap_subquery_or_paren(node: Optional[exp.Expression]) -> Optional[exp.Expression]:
    cur = node
    while isinstance(cur, (exp.Paren, exp.Subquery)):
        cur = cur.this
    return cur


def _is_table_let(let_node: LetBinding, rhs_unwrapped: Optional[exp.Expression], downstream_ast: List[exp.Expression]) -> bool:
    if not isinstance(rhs_unwrapped, (exp.Select, exp.Union)):
        return False
    dtype_node = let_node.args.get("dtype")
    if dtype_node is not None:
        raw_dt = (
            dtype_node.args.get("kind")
            or dtype_node.args.get("custom")
            or (dtype_node.this.value if hasattr(dtype_node.this, "value") else dtype_node.this)
        )
        if str(raw_dt or "").strip().upper() in ("TABLE", "TEMPORARY TABLE"):
            return True
    name_key = _decl_name(let_node).lower()
    for root in downstream_ast:
        if not isinstance(root, exp.Expression):
            continue
        for tbl in root.find_all(exp.Table):
            if (tbl.name or "").strip().lower() == name_key:
                return True
    if isinstance(rhs_unwrapped, exp.Union):
        return True
    projs = list(rhs_unwrapped.expressions or [])
    if len(projs) != 1 or any(isinstance(p, exp.Star) or (isinstance(p, exp.Column) and p.name == "*") for p in projs):
        return True
    return False


def _is_inside_param_decl(node: exp.Expression) -> bool:
    p = node.parent
    while p is not None:
        if p.__class__.__name__ in ("ParameterDecl", "WithParameters"):
            return True
        p = p.parent
    return False


def _subst_unqualified_symbol(
    node: Optional[exp.Expression],
    sym_key: str,
    replacement: exp.Expression,
    orig_col_name: Optional[str] = None,
    preserve_select_alias: bool = True,
    shadowed: Optional[Set[str]] = None,
) -> Optional[exp.Expression]:
    """Hygienically replace unqualified `exp.Column(sym_key)` occurrences."""
    if node is None or not isinstance(node, exp.Expression):
        return node
    if shadowed and sym_key in shadowed:
        return node

    def _xform(cur: exp.Expression) -> exp.Expression:
        if (
            isinstance(cur, exp.Column)
            and cur.args.get("table") is None
            and cur.args.get("db") is None
            and (cur.name or "").strip().lower() == sym_key
        ):
            if _is_inside_param_decl(cur):
                return cur
            # Respect inner formal parameters of nested FUNCTION / PREDICATE / RELATION declarations
            anc = cur.parent
            while anc is not None:
                if isinstance(anc, (WithFunction, DefinePredicate, DefineRelation)):
                    if sym_key in _decl_param_names(anc):
                        return cur
                anc = anc.parent

            rep = replacement.copy()
            parent = cur.parent
            if (
                preserve_select_alias
                and orig_col_name
                and isinstance(parent, exp.Select)
                and cur.arg_key == "expressions"
            ):
                return exp.Alias(this=rep, alias=exp.Identifier(this=orig_col_name, quoted=False))
            if isinstance(rep, _COMPOUND_SUBST_NODES):
                if parent is None or isinstance(parent, _COMPOUND_SUBST_NODES + (exp.Dot, exp.Bracket)):
                    return exp.Paren(this=rep)
            return rep
        return cur

    return node.transform(_xform)


def _subst_param_map(
    node: Optional[exp.Expression],
    param_map: Dict[str, exp.Expression],
    shadowed: Optional[Set[str]] = None,
) -> Optional[exp.Expression]:
    """Simultaneous capture-avoiding parameter substitution in a single AST traversal."""
    if node is None or not isinstance(node, exp.Expression) or not param_map:
        return node
    active_map = {k: v for k, v in param_map.items() if not shadowed or k not in shadowed}
    if not active_map:
        return node

    def _xform(cur: exp.Expression) -> exp.Expression:
        if (
            isinstance(cur, exp.Column)
            and cur.args.get("table") is None
            and cur.args.get("db") is None
        ):
            ckey = (cur.name or "").strip().lower()
            if ckey in active_map and not _is_inside_param_decl(cur):
                anc = cur.parent
                while anc is not None:
                    if isinstance(anc, (WithFunction, DefinePredicate, DefineRelation)):
                        if ckey in _decl_param_names(anc):
                            return cur
                    anc = anc.parent
                rep = active_map[ckey].copy()
                parent = cur.parent
                if isinstance(rep, _COMPOUND_SUBST_NODES):
                    if parent is None or isinstance(parent, _COMPOUND_SUBST_NODES + (exp.Dot, exp.Bracket)):
                        return exp.Paren(this=rep)
                return rep
        return cur

    return node.transform(_xform)


def _attach_scalar_cte_joins(root: exp.Expression, scalar_cte_cols: Dict[str, str]) -> None:
    """No-op placeholder retained cleanly; scalar CTE columns resolve via qualified `cte._fol_v_*`."""
    _ = (root, scalar_cte_cols)


def _rewrite_domain_calls(
    node: Optional[exp.Expression],
    domain_specs: Dict[str, DomainSpec],
    query_str: str,
) -> Optional[exp.Expression]:
    """Rewrite `CHECK_DOMAIN(expr, dom)` and `DOMAIN_LOSS(expr, dom[, w])` calls to concrete ASTs."""
    if node is None or not isinstance(node, exp.Expression):
        return node

    def _extract_dom_key(arg: exp.Expression, fn_label: str) -> str:
        if isinstance(arg, exp.Literal):
            return str(arg.this).strip().lower()
        if isinstance(arg, (exp.Column, exp.Identifier, exp.Var)):
            return (arg.name if hasattr(arg, "name") else str(arg.this)).strip().lower()
        l, s, e = _safe_node_span(arg)
        raise UrsinasCompilerError(
            f"{fn_label} expects a domain name as its second argument, got '{arg.sql(dialect=UrsinaSQL)}'.",
            query_str,
            l,
            s,
            e,
        )

    def _xform(cur: exp.Expression) -> exp.Expression:
        if isinstance(cur, exp.Anonymous):
            fn_u = str(cur.this).strip().upper()
            if fn_u == "CHECK_DOMAIN":
                args = list(cur.expressions or [])
                if len(args) != 2:
                    l, s, e = _safe_node_span(cur)
                    raise UrsinasCompilerError(
                        f"CHECK_DOMAIN(expr, domain) requires 2 arguments, got {len(args)}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                dk = _extract_dom_key(args[1], "CHECK_DOMAIN")
                spec = domain_specs.get(dk)
                if spec is None:
                    l, s, e = _safe_node_span(cur)
                    raise UrsinasCompilerError(f"Undefined domain '{dk}' in CHECK_DOMAIN.", query_str, l, s, e)
                return build_domain_check_ast(args[0], spec, query_str=query_str)
            if fn_u == "DOMAIN_LOSS":
                args = list(cur.expressions or [])
                if len(args) not in (2, 3):
                    l, s, e = _safe_node_span(cur)
                    raise UrsinasCompilerError(
                        f"DOMAIN_LOSS(expr, domain[, weight]) requires 2 or 3 arguments, got {len(args)}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                dk = _extract_dom_key(args[1], "DOMAIN_LOSS")
                spec = domain_specs.get(dk)
                if spec is None:
                    l, s, e = _safe_node_span(cur)
                    raise UrsinasCompilerError(f"Undefined domain '{dk}' in DOMAIN_LOSS.", query_str, l, s, e)
                w_ast = args[2] if len(args) == 3 else None
                return build_domain_hinge_loss_ast(args[0], spec, weight_ast=w_ast, query_str=query_str)
        return cur

    return node.transform(_xform)


def _rebind_table_references(
    node: Optional[exp.Expression],
    old_name: str,
    new_cte_name: str,
    preserve_alias: bool = True,
) -> Optional[exp.Expression]:
    """Rebind `exp.Table(old_name)` to `new_cte_name` cleanly while keeping column qualification working."""
    if node is None or not isinstance(node, exp.Expression):
        return node
    old_key = old_name.strip().lower()
    cloned = node.copy()

    has_unaliased = False
    explicit_aliases: Set[str] = set()
    for tbl in cloned.find_all(exp.Table):
        if isinstance(tbl.this, exp.Anonymous):
            continue
        tname = (tbl.name or "").strip().lower()
        alias_node = tbl.args.get("alias")
        if alias_node is not None and alias_node.this is not None:
            alias_str = (alias_node.this.name if hasattr(alias_node.this, "name") else str(alias_node.this)).strip().lower()
            explicit_aliases.add(alias_str)
        if tname == old_key:
            tbl.set("this", exp.Identifier(this=new_cte_name, quoted=False))
            if alias_node is None:
                has_unaliased = True
                if preserve_alias:
                    tbl.set("alias", exp.TableAlias(this=exp.Identifier(this=old_name, quoted=False)))

    if not preserve_alias and (has_unaliased or old_key not in explicit_aliases):
        for col in cloned.find_all(exp.Column):
            t_ref = col.args.get("table")
            if t_ref is not None:
                tstr = (t_ref.name if hasattr(t_ref, "name") else str(t_ref)).strip().lower()
                if tstr == old_key:
                    col.set("table", exp.Identifier(this=new_cte_name, quoted=False))
    return cloned


def _unroll_recursive_relation_ctes(
    orig_name: str,
    cte_name: str,
    union_body: exp.Union,
    max_depth: int,
    used_names: Set[str],
    budget: List[int],
    query_str: str,
    err_node: exp.Expression,
) -> List[exp.CTE]:
    """Unroll a bounded recursive `DEFINE RELATION` (`MAX_DEPTH K`) with per-step DISTINCT & multi-branch UNION."""
    union_flags: List[bool] = []
    branches: List[exp.Expression] = []

    def _flatten_union(n: Optional[exp.Expression]) -> None:
        if isinstance(n, exp.Union):
            union_flags.append(bool(n.args.get("distinct", True)))
            _flatten_union(n.this)
            _flatten_union(n.expression)
        elif isinstance(n, exp.Expression):
            branches.append(n)

    _flatten_union(union_body)
    use_distinct = any(union_flags) if union_flags else bool(union_body.args.get("distinct", True))
    orig_key = orig_name.strip().lower()

    def _branch_refs_self(b: exp.Expression) -> bool:
        for tbl in b.find_all(exp.Table):
            if not isinstance(tbl.this, exp.Anonymous) and (tbl.name or "").strip().lower() == orig_key:
                return True
        return False

    base_branches = [b for b in branches if not _branch_refs_self(b)]
    step_branches = [b for b in branches if _branch_refs_self(b)]
    if not base_branches or not step_branches:
        base_branches = [union_body.this]
        step_branches = [union_body.expression]

    clean_key = re.sub(r"[^a-zA-Z0-9_]+", "_", orig_name.lower()).strip("_") or "rel"
    s0_name = allocate_fol_cte_name(f"rel_{clean_key}_s0", used_names)
    if len(base_branches) == 1:
        s0_expr = base_branches[0].copy()
        if use_distinct and isinstance(s0_expr, exp.Select) and not s0_expr.args.get("distinct"):
            s0_expr.set("distinct", exp.Distinct())
    else:
        s0_expr = base_branches[0].copy()
        for nxt in base_branches[1:]:
            s0_expr = exp.Union(this=s0_expr, expression=nxt.copy(), distinct=use_distinct)

    ctes: List[exp.CTE] = [
        exp.CTE(this=s0_expr, alias=exp.TableAlias(this=exp.Identifier(this=s0_name, quoted=False)))
    ]

    prev_name = s0_name
    for step_idx in range(1, max_depth + 1):
        out_name = cte_name if step_idx == max_depth else allocate_fol_cte_name(f"rel_{clean_key}_s{step_idx}", used_names)
        acc: exp.Expression = exp.Select(
            expressions=[exp.Star()],
            from_=exp.From(this=exp.Table(this=exp.Identifier(this=prev_name, quoted=False))),
        )
        for sb in step_branches:
            rebound_step = _rebind_table_references(sb, orig_name, prev_name, preserve_alias=False)
            acc = exp.Union(this=acc, expression=rebound_step, distinct=use_distinct)
        budget[0] += _count_ast_nodes(acc)
        if budget[0] > MAX_EXPANDED_AST_NODES:
            l, s, e = _safe_node_span(err_node)
            raise UrsinasCompilerError(
                f"Expanded recursive RELATION '{orig_name}' exceeded AST node limit ({MAX_EXPANDED_AST_NODES}).",
                query_str,
                l,
                s,
                e,
            )
        ctes.append(exp.CTE(this=acc, alias=exp.TableAlias(this=exp.Identifier(this=out_name, quoted=False))))
        prev_name = out_name

    return ctes


def _infer_relation_output_arity(body: Optional[exp.Expression]) -> Optional[int]:
    cur = _unwrap_subquery_or_paren(body)
    if isinstance(cur, exp.Union):
        cur = _unwrap_subquery_or_paren(cur.this)
    elif isinstance(cur, BoundedLoop):
        cur = _unwrap_subquery_or_paren(cur.args.get("this"))
    if isinstance(cur, exp.Select):
        exprs = list(cur.expressions or [])
        if any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and e.name == "*") for e in exprs):
            return None
        return len(exprs)
    return None


def lower_fol_phase2(ast_root: Optional[exp.Expression], query_str: str = "") -> Optional[exp.Expression]:
    """
    Lower Plan 43 Phase 2 declarations (`LET`, `DEFINE DOMAIN`, `DEFINE SCHEMA ON`,
    `DEFINE RELATION`, `CHECK_DOMAIN`, `DOMAIN_LOSS`) into pure acyclic CTEs & tensor ops.
    """
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return ast_root

    tree = ast_root.copy()
    config_settings = _extract_config_settings(tree, query_str)
    inner_root = tree.args.get("query") if isinstance(tree, ConfigBlock) else tree

    preamble_decls: List[exp.Expression] = []
    if isinstance(inner_root, FolProgram):
        preamble_decls = list(inner_root.args.get("expressions") or [])
        actual_query = inner_root.args.get("query")
        if actual_query is None:
            return tree
        if isinstance(tree, ConfigBlock):
            tree.set("query", actual_query)
        else:
            tree = actual_query
    else:
        actual_query = inner_root

    if not isinstance(actual_query, (exp.Select, exp.Union)):
        return tree

    with_node = actual_query.args.get("with_") or actual_query.args.get("with")
    with_params = list(with_node.args.get("params") or []) if with_node is not None else []
    kept_params: List[exp.Expression] = []
    with_fol_decls: List[exp.Expression] = []
    for item in with_params:
        if isinstance(item, (LetBinding, DefineDomain, DefineSchema, DefineRelation, DefinePredicate)):
            with_fol_decls.append(item)
        else:
            kept_params.append(item)

    all_decls: List[exp.Expression] = preamble_decls + with_fol_decls
    has_quantifiers = any(isinstance(n, _QUANTIFIER_NODE_TYPES) for n in actual_query.walk())
    if not all_decls and not has_quantifiers:
        return tree

    if with_node is not None:
        with_node.set("params", kept_params)

    existing_ctes: List[exp.CTE] = list(with_node.expressions or []) if with_node is not None else []
    used_names: Set[str] = {
        c.alias.lower()
        for c in existing_ctes
        if isinstance(c, exp.CTE) and c.alias
    }
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            used_names.add(tbl.name.strip().lower())
    for d in all_decls:
        dname = _decl_name(d).lower()
        if dname:
            used_names.add(dname)

    budget = [_count_ast_nodes(tree)]

    # 1. Extract declarations preserving order
    domain_specs: Dict[str, DomainSpec] = {}
    schemas: List[SchemaBindingSpec] = []
    schema_keys_seen: Set[str] = set()
    relations: Dict[str, DefineRelation] = {}
    predicates: Dict[str, DefinePredicate] = {}
    ordered_lets: List[LetBinding] = []

    for decl in all_decls:
        if isinstance(decl, DefineDomain):
            spec = extract_domain_spec(decl, query_str=query_str)
            domain_specs[spec.key] = spec
        elif isinstance(decl, DefineSchema):
            sb = extract_schema_binding(decl)
            if sb.target_key not in schema_keys_seen:
                schema_keys_seen.add(sb.target_key)
                schemas.append(sb)
        elif isinstance(decl, DefineRelation):
            relations[_decl_name(decl).lower()] = decl
        elif isinstance(decl, DefinePredicate):
            predicates[_decl_name(decl).lower()] = decl
        elif isinstance(decl, LetBinding):
            ordered_lets.append(decl)

    # 2. Lower CHECK_DOMAIN / DOMAIN_LOSS calls across all declarations & query
    for idx, let_decl in enumerate(ordered_lets):
        expr = let_decl.args.get("expression")
        if expr is not None:
            let_decl.set("expression", _rewrite_domain_calls(expr, domain_specs, query_str))
    for rk, rdecl in relations.items():
        expr = rdecl.args.get("expression")
        if expr is not None:
            rdecl.set("expression", _rewrite_domain_calls(expr, domain_specs, query_str))
    for pk, pdecl in predicates.items():
        expr = pdecl.args.get("expression")
        if expr is not None:
            pdecl.set("expression", _rewrite_domain_calls(expr, domain_specs, query_str))
    for item in kept_params:
        if isinstance(item, WithFunction) and item.args.get("expression") is not None:
            item.set("expression", _rewrite_domain_calls(item.args.get("expression"), domain_specs, query_str))
    for cte in existing_ctes:
        if isinstance(cte, exp.CTE) and cte.this is not None:
            cte.set("this", _rewrite_domain_calls(cte.this, domain_specs, query_str))
    for clause_k in ("expressions", "where", "group", "having", "order", "qualify"):
        val = actual_query.args.get(clause_k)
        if isinstance(val, list):
            actual_query.set(clause_k, [_rewrite_domain_calls(v, domain_specs, query_str) for v in val])
        elif isinstance(val, exp.Expression):
            actual_query.set(clause_k, _rewrite_domain_calls(val, domain_specs, query_str))

    # 3. Lower immutable LET bindings sequentially (Table, Scalar Subquery, Scalar Expression)
    prepended_ctes: List[exp.CTE] = []
    for idx, let_decl in enumerate(ordered_lets):
        raw_name = _decl_name(let_decl)
        sym_key = raw_name.lower()
        clean_name = re.sub(r"[^a-zA-Z0-9_]+", "_", sym_key).strip("_") or "v"
        rhs_raw = let_decl.args.get("expression")
        rhs_unwrapped = _unwrap_subquery_or_paren(rhs_raw)

        downstream_roots: List[exp.Expression] = [actual_query] + [c for c in existing_ctes] + [
            r for r in relations.values()
        ] + [p for p in predicates.values()] + [l for l in ordered_lets[idx + 1 :]] + [
            p for p in kept_params if isinstance(p, WithFunction)
        ]

        if _is_table_let(let_decl, rhs_unwrapped, downstream_roots):
            used_names.add(sym_key)
            cte_node = exp.CTE(
                this=rhs_unwrapped.copy(),
                alias=exp.TableAlias(this=exp.Identifier(this=raw_name, quoted=False)),
            )
            prepended_ctes.append(cte_node)
            continue

        if isinstance(rhs_unwrapped, exp.Select):
            cte_name = allocate_fol_cte_name(f"let_{clean_name}", used_names)
            col_alias = f"fol_v_{clean_name}"
            sel_clone = rhs_unwrapped.copy()
            sole = sel_clone.expressions[0]
            if isinstance(sole, exp.Alias):
                sole.set("alias", exp.Identifier(this=col_alias, quoted=False))
            else:
                sel_clone.set("expressions", [exp.Alias(this=sole, alias=exp.Identifier(this=col_alias, quoted=False))])
            prepended_ctes.append(
                exp.CTE(this=sel_clone, alias=exp.TableAlias(this=exp.Identifier(this=cte_name, quoted=False)))
            )
            rep_expr = exp.Column(
                this=exp.Identifier(this=col_alias, quoted=False),
                table=exp.Identifier(this=cte_name, quoted=False),
            )
        else:
            rep_expr = rhs_unwrapped.copy() if isinstance(rhs_unwrapped, exp.Expression) else rhs_raw.copy()

        # Substitute into later LETs, relations, kept functions/predicates, CTEs, and outer query
        for later_let in ordered_lets[idx + 1 :]:
            if later_let.args.get("expression") is not None:
                later_let.set(
                    "expression",
                    _subst_unqualified_symbol(later_let.args.get("expression"), sym_key, rep_expr, orig_col_name=raw_name),
                )
        for rel_decl in relations.values():
            if rel_decl.args.get("expression") is not None:
                rel_decl.set(
                    "expression",
                    _subst_unqualified_symbol(
                        rel_decl.args.get("expression"),
                        sym_key,
                        rep_expr,
                        orig_col_name=raw_name,
                        shadowed=_decl_param_names(rel_decl),
                    ),
                )
        for pred_decl in predicates.values():
            if pred_decl.args.get("expression") is not None:
                pred_decl.set(
                    "expression",
                    _subst_unqualified_symbol(
                        pred_decl.args.get("expression"),
                        sym_key,
                        rep_expr,
                        orig_col_name=raw_name,
                        shadowed=_decl_param_names(pred_decl),
                    ),
                )
        for kp in kept_params:
            if isinstance(kp, WithFunction) and kp.args.get("expression") is not None:
                kp.set(
                    "expression",
                    _subst_unqualified_symbol(
                        kp.args.get("expression"),
                        sym_key,
                        rep_expr,
                        orig_col_name=raw_name,
                        shadowed=_decl_param_names(kp),
                    ),
                )
        for cte in prepended_ctes + existing_ctes:
            if isinstance(cte, exp.CTE) and cte.this is not None:
                cte.set("this", _subst_unqualified_symbol(cte.this, sym_key, rep_expr, orig_col_name=raw_name))
        for clause_k in ("from_", "from", "joins", "where", "expressions", "group", "having", "order", "qualify"):
            val = actual_query.args.get(clause_k)
            if isinstance(val, list):
                actual_query.set(
                    clause_k,
                    [_subst_unqualified_symbol(v, sym_key, rep_expr, orig_col_name=raw_name) for v in val],
                )
            elif isinstance(val, exp.Expression):
                actual_query.set(
                    clause_k,
                    _subst_unqualified_symbol(val, sym_key, rep_expr, orig_col_name=raw_name),
                )

        # Also substitute inside already extracted DomainSpec CHECK/query ASTs if a LET constant was used
        for dk, spec in list(domain_specs.items()):
            if spec.check_ast is not None or spec.query_ast is not None:
                new_chk = _subst_unqualified_symbol(spec.check_ast, sym_key, rep_expr, preserve_select_alias=False) if spec.check_ast else None
                new_lo = _subst_unqualified_symbol(spec.low_ast, sym_key, rep_expr, preserve_select_alias=False) if spec.low_ast else None
                new_hi = _subst_unqualified_symbol(spec.high_ast, sym_key, rep_expr, preserve_select_alias=False) if spec.high_ast else None
                new_qa = _subst_unqualified_symbol(spec.query_ast, sym_key, rep_expr) if spec.query_ast else None
                domain_specs[dk] = DomainSpec(
                    name=spec.name,
                    key=spec.key,
                    kind=spec.kind,
                    base_type=spec.base_type,
                    low_ast=new_lo,
                    high_ast=new_hi,
                    pattern=spec.pattern,
                    case_sensitive=spec.case_sensitive,
                    in_query=spec.in_query,
                    in_values=spec.in_values,
                    check_ast=new_chk,
                    query_ast=new_qa,
                )

    # Materialize query-backed `DEFINE DOMAIN <name> AS (SELECT ...)` declarations as CTEs
    existing_cte_keys = {
        (c.alias or "").strip().lower()
        for c in (prepended_ctes + existing_ctes)
        if isinstance(c, exp.CTE) and c.alias
    }
    for spec in domain_specs.values():
        if spec.kind in ("table_query", "query") and spec.query_ast is not None and spec.key not in existing_cte_keys:
            q_body = _unwrap_subquery_or_paren(spec.query_ast)
            if isinstance(q_body, (exp.Select, exp.Union)):
                dom_sel = q_body.copy()
                if (
                    isinstance(dom_sel, exp.Select)
                    and type(dom_sel.args.get("where")) is exp.Where
                    and not dom_sel.args.get("joins")
                    and not dom_sel.args.get("group")
                ):
                    d_from = dom_sel.args.get("from_") or dom_sel.args.get("from")
                    if d_from is not None and isinstance(d_from.this, exp.Table):
                        src_tbl = d_from.this.copy()
                        orig_alias = src_tbl.alias or src_tbl.name
                        clean_dk = re.sub(r"[^a-zA-Z0-9_]+", "_", spec.key).strip("_") or "dom"
                        domf_name = allocate_fol_cte_name(f"domf_{clean_dk}", used_names)
                        domf_call = exp.Anonymous(
                            this="FOL_FILTER_DOMAIN",
                            expressions=[
                                exp.Column(
                                    this=exp.Star(),
                                    table=exp.Identifier(this=orig_alias, quoted=False),
                                ),
                                dom_sel.args.get("where").this.copy(),
                            ],
                        )
                        domf_sel = exp.Select(
                            expressions=[domf_call],
                            from_=exp.From(this=src_tbl),
                        )
                        prepended_ctes.append(
                            exp.CTE(
                                this=domf_sel,
                                alias=exp.TableAlias(this=exp.Identifier(this=domf_name, quoted=False)),
                            )
                        )
                        dom_sel.set(
                            "from_",
                            exp.From(
                                this=exp.Table(
                                    this=exp.Identifier(this=domf_name, quoted=False),
                                    alias=exp.TableAlias(this=exp.Identifier(this=orig_alias, quoted=False)),
                                )
                            ),
                        )
                        dom_sel.set("where", None)
                prepended_ctes.append(
                    exp.CTE(
                        this=dom_sel,
                        alias=exp.TableAlias(this=exp.Identifier(this=spec.name, quoted=False)),
                    )
                )
                existing_cte_keys.add(spec.key)

    # 3.5 Lower first-class DEFINE PREDICATE definitions (formula, neural, & existential SELECT)
    all_ctes: List[exp.CTE] = prepended_ctes + existing_ctes
    pred_ctes_emitted: List[exp.CTE] = []
    pred_memo: Dict[Tuple[str, str], str] = {}

    def _unwrap_all_parens(n: Optional[exp.Expression]) -> Optional[exp.Expression]:
        while isinstance(n, exp.Paren):
            n = n.this
        return n

    def _flatten_and(n: Optional[exp.Expression]) -> List[exp.Expression]:
        n = _unwrap_all_parens(n)
        if n is None:
            return []
        if isinstance(n, exp.And):
            return _flatten_and(n.left) + _flatten_and(n.right)
        return [n]

    _CMP_AST_MAP = {
        exp.EQ: ("eq", "eq"),
        exp.NEQ: ("neq", "neq"),
        exp.GT: ("gt", "lt"),
        exp.GTE: ("gte", "lte"),
        exp.LT: ("lt", "gt"),
        exp.LTE: ("lte", "gte"),
    }

    def _refs_outer_keys(expr: Optional[exp.Expression], outer_keys: Set[str]) -> bool:
        if expr is None or not isinstance(expr, exp.Expression) or not outer_keys:
            return False
        for c in expr.find_all(exp.Column):
            if c.args.get("table") is None and c.args.get("db") is None:
                if (c.name or "").strip().lower() in outer_keys:
                    return True
        return False

    def _materialize_existential_predicate(
        pred_key: str,
        orig_name: str,
        body_sel: exp.Select,
        param_names: List[str],
        expanded_args: List[exp.Expression],
        call_node: exp.Expression,
    ) -> exp.Expression:
        outer_params: Dict[str, exp.Expression] = {}
        const_params: Dict[str, exp.Expression] = {}
        for p_k, arg_e in zip(param_names, expanded_args):
            has_col = any(True for _ in arg_e.find_all(exp.Column))
            if has_col:
                outer_params[p_k] = arg_e
            else:
                const_params[p_k] = arg_e

        outer_keys = set(outer_params.keys())
        sel_clone = body_sel.copy()
        where_node = sel_clone.args.get("where")
        conjuncts = _flatten_and(where_node.this) if where_node is not None else []

        inner_filters: List[exp.Expression] = []
        correlated_pairs: List[Tuple[exp.Expression, str, exp.Expression]] = []

        for conj in conjuncts:
            if not _refs_outer_keys(conj, outer_keys):
                filt = _subst_param_map(conj.copy(), const_params)
                if filt is not None:
                    inner_filters.append(filt)
                continue

            cmp_entry = _CMP_AST_MAP.get(type(conj))
            if cmp_entry is None:
                l, s, e = _safe_node_span(conj)
                raise UrsinasCompilerError(
                    f"Correlated condition in existential PREDICATE '{orig_name}' must be a binary comparison (EQ/NEQ/GT/GTE/LT/LTE).",
                    query_str,
                    l,
                    s,
                    e,
                )
            op_normal, op_flipped = cmp_entry
            lhs_outer = _refs_outer_keys(conj.left, outer_keys)
            rhs_outer = _refs_outer_keys(conj.right, outer_keys)
            if lhs_outer == rhs_outer:
                l, s, e = _safe_node_span(conj)
                raise UrsinasCompilerError(
                    f"Correlated condition in existential PREDICATE '{orig_name}' cannot compare outer parameter against outer parameter.",
                    query_str,
                    l,
                    s,
                    e,
                )
            if rhs_outer:
                inner_expr = _subst_param_map(conj.left.copy(), const_params)
                outer_expr = _subst_param_map(conj.right.copy(), outer_params)
                op_code = op_normal
            else:
                inner_expr = _subst_param_map(conj.right.copy(), const_params)
                outer_expr = _subst_param_map(conj.left.copy(), outer_params)
                op_code = op_flipped
            correlated_pairs.append((inner_expr, op_code, outer_expr))

        clean_pk = re.sub(r"[^a-zA-Z0-9_]+", "_", pred_key).strip("_") or "pred"
        filt_sql = " AND ".join(f.sql(dialect=UrsinaSQL) for f in inner_filters)
        proj_sql = ", ".join(f"{ie.sql(dialect=UrsinaSQL)}" for ie, _, _ in correlated_pairs)
        memo_key = (pred_key, f"{sel_clone.args.get('from_') or sel_clone.args.get('from')}|{filt_sql}|{proj_sql}")

        if memo_key in pred_memo:
            witness_cte = pred_memo[memo_key]
        else:
            from_node = sel_clone.args.get("from_") or sel_clone.args.get("from")
            joins = list(sel_clone.args.get("joins") or [])
            if from_node is None:
                l, s, e = _safe_node_span(sel_clone)
                raise UrsinasCompilerError(
                    f"Existential SELECT in PREDICATE '{orig_name}' requires a FROM clause.",
                    query_str,
                    l,
                    s,
                    e,
                )

            src_cte_name: Optional[str] = None
            if inner_filters:
                cond_ast = inner_filters[0]
                for f in inner_filters[1:]:
                    cond_ast = exp.And(this=cond_ast, expression=f)
                filt_cte_name = allocate_fol_cte_name(f"pred_{clean_pk}_f", used_names)
                from_tbl = from_node.this
                star_target = exp.Star()
                if not joins and isinstance(from_tbl, exp.Table):
                    ref_name = from_tbl.alias or from_tbl.name
                    if ref_name:
                        star_target = exp.Column(this=exp.Star(), table=exp.Identifier(this=ref_name, quoted=False))
                filt_sel = exp.Select(
                    expressions=[exp.Anonymous(this="FOL_FILTER_DOMAIN", expressions=[star_target, cond_ast])],
                    from_=from_node.copy(),
                    joins=[j.copy() for j in joins],
                )
                pred_ctes_emitted.append(
                    exp.CTE(this=filt_sel, alias=exp.TableAlias(this=exp.Identifier(this=filt_cte_name, quoted=False)))
                )
                budget[0] += _count_ast_nodes(pred_ctes_emitted[-1])
                src_cte_name = filt_cte_name

            witness_cte = allocate_fol_cte_name(f"pred_{clean_pk}", used_names)
            pred_memo[memo_key] = witness_cte

            if correlated_pairs:
                proj_exprs = [
                    exp.Alias(this=ie.copy(), alias=exp.Identifier(this=f"fol_k{i}", quoted=False))
                    for i, (ie, _, _) in enumerate(correlated_pairs)
                ]
            else:
                proj_exprs = [exp.Star()]

            if src_cte_name is not None:
                from_tbl = from_node.this
                alias_id = None
                if not joins and isinstance(from_tbl, exp.Table) and from_tbl.alias:
                    alias_id = exp.TableAlias(this=exp.Identifier(this=from_tbl.alias, quoted=False))
                w_from = exp.From(
                    this=exp.Table(this=exp.Identifier(this=src_cte_name, quoted=False), alias=alias_id)
                )
                w_sel = exp.Select(expressions=proj_exprs, from_=w_from)
            else:
                w_sel = exp.Select(expressions=proj_exprs, from_=from_node.copy(), joins=[j.copy() for j in joins])

            pred_ctes_emitted.append(
                exp.CTE(this=w_sel, alias=exp.TableAlias(this=exp.Identifier(this=witness_cte, quoted=False)))
            )
            budget[0] += _count_ast_nodes(pred_ctes_emitted[-1])
            if budget[0] > MAX_EXPANDED_AST_NODES:
                l, s, e = _safe_node_span(call_node)
                raise UrsinasCompilerError(
                    f"Expanded PREDICATE '{orig_name}' exceeded AST node budget ({MAX_EXPANDED_AST_NODES}).",
                    query_str,
                    l,
                    s,
                    e,
                )

        if not correlated_pairs:
            return exp.Anonymous(
                this="FOL_NON_EMPTY",
                expressions=[exp.Table(this=exp.Identifier(this=witness_cte, quoted=False))],
            )

        op_codes = [op for _, op, _ in correlated_pairs]
        outer_args = [oe.copy() for _, _, oe in correlated_pairs]
        if all(op == "eq" for op in op_codes):
            return exp.Anonymous(
                this="FOL_TUPLE_IN",
                expressions=[exp.Table(this=exp.Identifier(this=witness_cte, quoted=False)), *outer_args],
            )
        return exp.Anonymous(
            this="FOL_EXISTS_CMP",
            expressions=[
                exp.Table(this=exp.Identifier(this=witness_cte, quoted=False)),
                exp.Literal.string(",".join(op_codes)),
                *outer_args,
            ],
        )

    def _expand_predicate_calls(
        node: Optional[exp.Expression],
        call_stack: Tuple[str, ...] = (),
    ) -> Optional[exp.Expression]:
        if node is None or not isinstance(node, exp.Expression) or not predicates:
            return node

        def _xform(cur: exp.Expression) -> exp.Expression:
            if isinstance(cur, exp.Anonymous) and not isinstance(cur.parent, exp.Table):
                fn_name = str(cur.this).strip()
                pk = fn_name.lower()
                if pk in predicates:
                    pdecl = predicates[pk]
                    orig_name = _decl_name(pdecl)
                    md_val = _parse_bounded_max_depth(pdecl.args.get("max_depth"), f"PREDICATE {orig_name}", query_str, pdecl)
                    rec_depth = call_stack.count(pk)
                    if md_val is not None:
                        if rec_depth >= md_val:
                            return exp.Boolean(this=False)
                    elif pk in call_stack:
                        l, s, e = _safe_node_span(cur)
                        cycle_s = " -> ".join(call_stack + (pk,))
                        raise UrsinasCompilerError(
                            f"Unbounded recursive PREDICATE call detected ({cycle_s}): specify MAX_DEPTH K.",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    if len(call_stack) + 1 > MAX_PREDICATE_EXPAND_DEPTH:
                        l, s, e = _safe_node_span(cur)
                        raise UrsinasCompilerError(
                            f"PREDICATE expansion depth exceeded limit ({MAX_PREDICATE_EXPAND_DEPTH}).",
                            query_str,
                            l,
                            s,
                            e,
                        )

                    param_nodes = list(pdecl.args.get("params") or [])
                    param_names = [
                        (p.this.name if isinstance(p, exp.ColumnDef) and p.this is not None else (p.name if hasattr(p, "name") else str(p))).strip().lower()
                        for p in param_nodes
                    ]
                    actual_args = list(cur.expressions or [])
                    if len(actual_args) != len(param_names):
                        l, s, e = _safe_node_span(cur)
                        raise UrsinasCompilerError(
                            f"PREDICATE '{orig_name}' expects {len(param_names)} argument(s), got {len(actual_args)}.",
                            query_str,
                            l,
                            s,
                            e,
                        )

                    expanded_args = [_expand_predicate_calls(a, call_stack) for a in actual_args]
                    body = _unwrap_subquery_or_paren(pdecl.args.get("expression"))
                    if body is None:
                        l, s, e = _safe_node_span(pdecl)
                        raise UrsinasCompilerError(
                            f"PREDICATE '{orig_name}' requires a formula or SELECT body.",
                            query_str,
                            l,
                            s,
                            e,
                        )

                    if (
                        isinstance(body, exp.Select)
                        and (body.args.get("from_") or body.args.get("from")) is None
                        and not body.args.get("joins")
                        and len(body.expressions or []) == 1
                    ):
                        sole = body.expressions[0]
                        if isinstance(sole, exp.Alias):
                            sole = sole.this
                        while isinstance(sole, exp.Paren):
                            sole = sole.this
                        if isinstance(sole, exp.Exists) and isinstance(sole.this, exp.Select):
                            body = sole.this

                    if isinstance(body, exp.Select):
                        return _materialize_existential_predicate(
                            pk, orig_name, body, param_names, expanded_args, cur
                        )

                    param_map = dict(zip(param_names, expanded_args))
                    substituted = _subst_param_map(body.copy(), param_map)
                    expanded_body = _expand_predicate_calls(substituted, call_stack + (pk,))
                    budget[0] += _count_ast_nodes(expanded_body)
                    if budget[0] > MAX_EXPANDED_AST_NODES:
                        l, s, e = _safe_node_span(cur)
                        raise UrsinasCompilerError(
                            f"Expanded PREDICATE '{orig_name}' exceeded AST node limit ({MAX_EXPANDED_AST_NODES}).",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    if isinstance(expanded_body, _COMPOUND_SUBST_NODES):
                        parent = cur.parent
                        if parent is None or isinstance(parent, _COMPOUND_SUBST_NODES + (exp.Dot, exp.Bracket, exp.Alias)):
                            return exp.Paren(this=expanded_body)
                    return expanded_body
            return cur

        return node.transform(_xform)

    if predicates:
        for rk, rdecl in list(relations.items()):
            if rdecl.args.get("expression") is not None:
                rdecl.set("expression", _expand_predicate_calls(rdecl.args.get("expression")))
        for kp in kept_params:
            if isinstance(kp, WithFunction) and kp.args.get("expression") is not None:
                kp.set("expression", _expand_predicate_calls(kp.args.get("expression")))
        for cte in all_ctes:
            if isinstance(cte, exp.CTE) and cte.this is not None:
                cte.set("this", _expand_predicate_calls(cte.this))
        for clause_k in ("from_", "from", "joins", "where", "expressions", "group", "having", "order", "qualify"):
            val = actual_query.args.get(clause_k)
            if isinstance(val, list):
                actual_query.set(clause_k, [_expand_predicate_calls(v) for v in val])
            elif isinstance(val, exp.Expression):
                actual_query.set(clause_k, _expand_predicate_calls(val))
        if pred_ctes_emitted:
            all_ctes = prepended_ctes + pred_ctes_emitted + existing_ctes

    # 4. Lower DEFINE RELATION table calls & membership predicates (with DP memoization)
    rel_ctes_emitted: List[exp.CTE] = []
    rel_memo: Dict[Tuple[str, str], str] = {}
    materializing_stack: Set[str] = set()

    def _materialize_relation(rel_key: str, actual_args: Optional[List[exp.Expression]], call_node: exp.Expression) -> str:
        rdecl = relations[rel_key]
        orig_name = _decl_name(rdecl)
        param_nodes = list(rdecl.args.get("params") or [])
        param_names = [
            (p.this.name if isinstance(p, exp.ColumnDef) and p.this is not None else (p.name if hasattr(p, "name") else str(p))).strip().lower()
            for p in param_nodes
        ]

        args_key = ""
        if actual_args is not None:
            if len(actual_args) != len(param_names):
                l, s, e = _safe_node_span(call_node)
                raise UrsinasCompilerError(
                    f"RELATION '{orig_name}' expects {len(param_names)} argument(s), got {len(actual_args)}.",
                    query_str,
                    l,
                    s,
                    e,
                )
            args_key = "|".join(a.sql(dialect=UrsinaSQL) for a in actual_args)
        memo_key = (rel_key, args_key)
        if memo_key in rel_memo:
            return rel_memo[memo_key]

        body = _unwrap_subquery_or_paren(rdecl.args.get("expression"))
        if body is None:
            l, s, e = _safe_node_span(rdecl)
            raise UrsinasCompilerError(f"RELATION '{orig_name}' requires a SELECT body.", query_str, l, s, e)
        body_clone = body.copy()

        if actual_args:
            pmap = dict(zip(param_names, actual_args))
            body_clone = _subst_param_map(body_clone, pmap)

        # Recursively expand any inner relation references BEFORE allocating this CTE (skip self-recursion edge)
        if rel_key not in materializing_stack:
            materializing_stack.add(rel_key)
            body_clone = _rewrite_relation_calls(body_clone, skip_rel=rel_key)
            materializing_stack.remove(rel_key)

        cte_name = allocate_fol_cte_name(f"rel_{rel_key}", used_names)
        rel_memo[memo_key] = cte_name

        md_val = _parse_bounded_max_depth(rdecl.args.get("max_depth"), f"RELATION {orig_name}", query_str, rdecl)
        if isinstance(body_clone, exp.Union) and md_val is not None:
            rel_ctes_emitted.extend(
                _unroll_recursive_relation_ctes(orig_name, cte_name, body_clone, md_val, used_names, budget, query_str, rdecl)
            )
        else:
            rel_ctes_emitted.append(
                exp.CTE(this=body_clone, alias=exp.TableAlias(this=exp.Identifier(this=cte_name, quoted=False)))
            )

        budget[0] += _count_ast_nodes(rel_ctes_emitted[-1])
        if budget[0] > MAX_EXPANDED_AST_NODES:
            l, s, e = _safe_node_span(call_node)
            raise UrsinasCompilerError(
                f"Expanded RELATION '{orig_name}' exceeded AST node limit ({MAX_EXPANDED_AST_NODES}).",
                query_str,
                l,
                s,
                e,
            )
        return cte_name

    def _rewrite_relation_calls(node: Optional[exp.Expression], skip_rel: Optional[str] = None) -> Optional[exp.Expression]:
        if node is None or not isinstance(node, exp.Expression):
            return node

        def _xform(cur: exp.Expression) -> exp.Expression:
            if isinstance(cur, exp.Table):
                if isinstance(cur.this, exp.Anonymous):
                    rk = str(cur.this.this).strip().lower()
                    if rk in relations and rk != skip_rel:
                        args = [_rewrite_relation_calls(a, skip_rel=skip_rel) for a in (cur.this.expressions or [])]
                        cte_name = _materialize_relation(rk, args, cur)
                        cur_copy = cur.copy()
                        cur_copy.set("this", exp.Identifier(this=cte_name, quoted=False))
                        if cur_copy.args.get("alias") is None:
                            cur_copy.set("alias", exp.TableAlias(this=exp.Identifier(this=str(cur.this.this), quoted=False)))
                        return cur_copy
                else:
                    rk = (cur.name or "").strip().lower()
                    if rk in relations and rk != skip_rel:
                        cte_name = _materialize_relation(rk, None, cur)
                        cur_copy = cur.copy()
                        orig_alias = cur_copy.name
                        cur_copy.set("this", exp.Identifier(this=cte_name, quoted=False))
                        if cur_copy.args.get("alias") is None and orig_alias:
                            cur_copy.set("alias", exp.TableAlias(this=exp.Identifier(this=orig_alias, quoted=False)))
                        return cur_copy

            if isinstance(cur, exp.Anonymous) and not isinstance(cur.parent, exp.Table):
                rk = str(cur.this).strip().lower()
                if rk in relations and rk != skip_rel:
                    rdecl = relations[rk]
                    args = [_rewrite_relation_calls(a, skip_rel=skip_rel) for a in (cur.expressions or [])]
                    expected_arity = _infer_relation_output_arity(rdecl.args.get("expression"))
                    if expected_arity is None:
                        expected_arity = len(rdecl.args.get("params") or []) or None
                    if expected_arity is not None and len(args) != expected_arity:
                        l, s, e = _safe_node_span(cur)
                        raise UrsinasCompilerError(
                            f"Relation predicate '{cur.this}' expects {expected_arity} argument(s), got {len(args)}.",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    cte_name = _materialize_relation(rk, None, cur)
                    return exp.Anonymous(
                        this="FOL_TUPLE_IN",
                        expressions=[exp.Table(this=exp.Identifier(this=cte_name, quoted=False)), *args],
                    )
            return cur

        return node.transform(_xform)

    if relations:
        for cte in all_ctes:
            if isinstance(cte, exp.CTE) and cte.this is not None:
                cte.set("this", _rewrite_relation_calls(cte.this))
        for clause_k in ("from_", "from", "joins", "where", "expressions", "group", "having", "order", "qualify"):
            val = actual_query.args.get(clause_k)
            if isinstance(val, list):
                actual_query.set(clause_k, [_rewrite_relation_calls(v) for v in val])
            elif isinstance(val, exp.Expression):
                actual_query.set(clause_k, _rewrite_relation_calls(val))
        all_ctes = rel_ctes_emitted + all_ctes

        rel_cte_names: Set[str] = {
            (c.alias or "").strip().lower()
            for c in rel_ctes_emitted
            if isinstance(c, exp.CTE) and c.alias
        }
        for rel_cte in rel_ctes_emitted:
            if isinstance(rel_cte, exp.CTE) and rel_cte.this is not None:
                for join_node in rel_cte.this.find_all(exp.Join):
                    join_node.set("fol_exact_m2m", True)
        if rel_cte_names:
            for scope_node in [*all_ctes, actual_query]:
                if isinstance(scope_node, exp.Expression):
                    for join_node in scope_node.find_all(exp.Join):
                        rhs_tbl = join_node.this
                        if isinstance(rhs_tbl, exp.Table) and (rhs_tbl.name or "").strip().lower() in rel_cte_names:
                            join_node.set("fol_exact_m2m", True)

    # 5. Lower DEFINE SCHEMA ON <target> (strict assertion, filter rewrite, or train hinge penalty)
    domain_mode = config_settings["domain_mode"]
    model_mode = config_settings["model_mode"]
    penalty_weight = float(config_settings["domain_penalty_weight"])
    is_train_soft = (model_mode in ("train", "compile")) or (domain_mode == "soft")

    def _find_cte_index(target_k: str) -> Optional[int]:
        for idx_c, c in enumerate(all_ctes):
            if isinstance(c, exp.CTE) and (c.alias or "").strip().lower() == target_k:
                return idx_c
        return None

    def _rebind_downstream(start_idx: int, old_target: str, new_cte_name: str) -> None:
        for idx_c in range(start_idx, len(all_ctes)):
            c = all_ctes[idx_c]
            if isinstance(c, exp.CTE) and c.this is not None:
                c.set("this", _rebind_table_references(c.this, old_target, new_cte_name, preserve_alias=True))
        for clause_k in ("from_", "from", "joins", "where", "expressions", "group", "having", "order", "qualify"):
            val = actual_query.args.get(clause_k)
            if isinstance(val, list):
                actual_query.set(
                    clause_k,
                    [_rebind_table_references(v, old_target, new_cte_name, preserve_alias=True) for v in val],
                )
            elif isinstance(val, exp.Expression):
                actual_query.set(
                    clause_k,
                    _rebind_table_references(val, old_target, new_cte_name, preserve_alias=True),
                )

    for sb in schemas:
        constrained: List[Tuple[str, DomainSpec]] = []
        for col_name, type_or_dom in sb.columns:
            dk = type_or_dom.strip().lower()
            spec = domain_specs.get(dk)
            if spec is not None and spec.kind != "base_only":
                constrained.append((col_name, spec))
        if not constrained:
            continue

        cte_pos = _find_cte_index(sb.target_key)
        is_cte = cte_pos is not None

        if is_cte and is_train_soft:
            hinge_terms: List[exp.Expression] = []
            w_lit = exp.Literal.number(penalty_weight)
            for col_name, spec in constrained:
                if spec.kind == "range":
                    col_ref = exp.Column(
                        this=exp.Identifier(this=col_name, quoted=False),
                        table=exp.Identifier(this=sb.target_name, quoted=False),
                    )
                    hinge_terms.append(build_domain_hinge_loss_ast(col_ref, spec, weight_ast=w_lit, query_str=query_str))
            if hinge_terms:
                combined_hinge = hinge_terms[0]
                for t in hinge_terms[1:]:
                    combined_hinge = exp.Add(this=combined_hinge, expression=t)
                loss_cte_name = allocate_fol_cte_name(f"dom_loss_{sb.target_key}", used_names)
                loss_sel = exp.Select(
                    expressions=[exp.Alias(this=combined_hinge, alias=exp.Identifier(this=loss_cte_name, quoted=False))],
                    from_=exp.From(this=exp.Table(this=exp.Identifier(this=sb.target_name, quoted=False))),
                )
                all_ctes.append(
                    exp.CTE(this=loss_sel, alias=exp.TableAlias(this=exp.Identifier(this=loss_cte_name, quoted=False)))
                )
                _inject_loss_id(tree, loss_cte_name)
                continue

        if domain_mode == "filter":
            filt_cte_name = allocate_fol_cte_name(f"dom_{sb.target_key}", used_names)
            preds: List[exp.Expression] = []
            for col_name, spec in constrained:
                col_ref = exp.Column(
                    this=exp.Identifier(this=col_name, quoted=False),
                    table=exp.Identifier(this=sb.target_name, quoted=False),
                )
                preds.append(build_domain_check_ast(col_ref, spec, query_str=query_str))
            where_cond = preds[0]
            for p in preds[1:]:
                where_cond = exp.And(this=where_cond, expression=p)
            filt_call = exp.Anonymous(
                this="FOL_FILTER_DOMAIN",
                expressions=[
                    exp.Column(this=exp.Star(), table=exp.Identifier(this=sb.target_name, quoted=False)),
                    where_cond,
                ],
            )
            filt_sel = exp.Select(
                expressions=[filt_call],
                from_=exp.From(this=exp.Table(this=exp.Identifier(this=sb.target_name, quoted=False))),
            )
            filt_cte = exp.CTE(this=filt_sel, alias=exp.TableAlias(this=exp.Identifier(this=filt_cte_name, quoted=False)))
            insert_at = (cte_pos + 1) if cte_pos is not None else 0
            all_ctes.insert(insert_at, filt_cte)
            _rebind_downstream(insert_at + 1, sb.target_name, filt_cte_name)
        else:
            # strict mode (default): chain non-dropping assertion CTEs preserving full schema & metadata
            insert_at = (cte_pos + 1) if cte_pos is not None else 0
            prev_src = sb.target_name
            for col_name, spec in constrained:
                chk_cte_name = allocate_fol_cte_name(f"chk_{sb.target_key}", used_names)
                col_ref = exp.Column(
                    this=exp.Identifier(this=col_name, quoted=False),
                    table=exp.Identifier(this=prev_src, quoted=False),
                )
                check_expr = build_domain_check_ast(col_ref, spec, query_str=query_str)
                assert_call = exp.Anonymous(
                    this="FOL_ASSERT_DOMAIN",
                    expressions=[
                        exp.Column(this=exp.Star(), table=exp.Identifier(this=prev_src, quoted=False)),
                        check_expr,
                        exp.Literal.string(sb.target_name),
                        exp.Literal.string(col_name),
                        exp.Literal.string(spec.name),
                    ],
                )
                chk_sel = exp.Select(
                    expressions=[assert_call],
                    from_=exp.From(this=exp.Table(this=exp.Identifier(this=prev_src, quoted=False))),
                )
                chk_cte = exp.CTE(this=chk_sel, alias=exp.TableAlias(this=exp.Identifier(this=chk_cte_name, quoted=False)))
                all_ctes.insert(insert_at, chk_cte)
                insert_at += 1
                prev_src = chk_cte_name
            _rebind_downstream(insert_at, sb.target_name, prev_src)

    # 6. Lower standard SQL EXISTS / ALL / ANY subqueries (BUG-03) and FOR ALL / THERE EXISTS quantifiers (Phase 4)
    param_namespaces: Set[str] = set()
    for kp in kept_params:
        if kp.__class__.__name__ == "WithParameters" and kp.this is not None:
            pname = (kp.this.this if hasattr(kp.this, "this") else str(kp.this)).strip().lower()
            if pname:
                param_namespaces.add(pname)
    schema_meta: Dict[str, Dict[str, str]] = {
        sb.target_key: {c: t for c, t in sb.columns}
        for sb in schemas
    }
    all_ctes, actual_query = _lower_all_quantifiers(
        all_ctes=all_ctes,
        actual_query=actual_query,
        used_names=used_names,
        config_settings=config_settings,
        schema_meta=schema_meta,
        param_namespaces=param_namespaces,
        domains=set(domain_specs.keys()),
        query_str=query_str,
    )

    # 7. Attach updated CTEs onto WITH clause and sync root query reference cleanly
    if isinstance(tree, ConfigBlock):
        tree.set("query", actual_query)
    else:
        tree = actual_query

    if all_ctes or kept_params:
        if with_node is None:
            with_node = exp.With(expressions=all_ctes, params=kept_params, recursive=False)
        else:
            with_node.set("expressions", all_ctes)
            with_node.set("params", kept_params)
        actual_query.set("with_", with_node)
    elif with_node is not None:
        actual_query.set("with_", None)

    final_count = _count_ast_nodes(tree)
    if final_count > MAX_EXPANDED_AST_NODES:
        l, s, e = _safe_node_span(tree)
        raise UrsinasCompilerError(
            f"Expanded Phase 2-4 FOL AST exceeded MAX_EXPANDED_AST_NODES budget ({final_count} > {MAX_EXPANDED_AST_NODES}).",
            query_str,
            l,
            s,
            e,
        )

    return tree


# ---------------------------------------------------------------------------
# Phase 4 Lowering: Standard SQL Subquery Quantifiers (BUG-03) & FOR ALL / THERE EXISTS
# ---------------------------------------------------------------------------

_CMP_TYPE_TO_CODE = {
    exp.EQ: "eq",
    exp.NEQ: "neq",
    exp.GT: "gt",
    exp.GTE: "gte",
    exp.LT: "lt",
    exp.LTE: "lte",
}

_FLIP_CMP_CODE = {
    "eq": "eq",
    "neq": "neq",
    "gt": "lt",
    "gte": "lte",
    "lt": "gt",
    "lte": "gte",
}

_FLIP_CMP_CLASS = {
    exp.EQ: exp.EQ,
    exp.NEQ: exp.NEQ,
    exp.GT: exp.LT,
    exp.GTE: exp.LTE,
    exp.LT: exp.GT,
    exp.LTE: exp.GTE,
}

_PAIR_COL_RE = re.compile(r"^(?:fo|fi)\d+_", re.I)


def _extract_top_conjuncts(expr_node: Optional[exp.Expression]) -> List[exp.Expression]:
    """Flatten top-level `AND` / parenthesized conjunctions into a list of conjuncts."""
    if expr_node is None:
        return []
    cur = expr_node
    while isinstance(cur, exp.Paren):
        cur = cur.this
    if isinstance(cur, exp.And):
        return _extract_top_conjuncts(cur.this) + _extract_top_conjuncts(cur.expression)
    return [cur]


def _combine_conjuncts(exprs: List[exp.Expression]) -> Optional[exp.Expression]:
    """Combine conjunct expressions left-to-right with `exp.And`."""
    if not exprs:
        return None
    acc = exprs[0].copy()
    for nxt in exprs[1:]:
        acc = exp.And(this=acc, expression=nxt.copy())
    return acc


def _collect_col_tables_respecting_scope(
    node: Optional[exp.Expression],
    param_namespaces: Set[str],
) -> Tuple[Set[str], bool]:
    """Collect referenced table qualifiers (excluding param namespaces & nested inner scopes) and unqualified flag."""
    tables: Set[str] = set()
    has_unqualified = False
    if node is None:
        return tables, False

    def _visit(n: Any, shadowed_inner: Set[str], in_nested_quant: bool) -> None:
        nonlocal has_unqualified
        if not isinstance(n, exp.Expression):
            return
        if isinstance(n, (ForAll, ThereExists)):
            src = n.args.get("source")
            sub_inner: Set[str] = set()
            if isinstance(src, exp.Table):
                if src.name:
                    sub_inner.add(src.name.strip().lower())
                if src.alias:
                    sub_inner.add(src.alias.strip().lower())
            next_shadow = shadowed_inner | sub_inner
            _visit(n.args.get("on"), next_shadow, True)
            _visit(n.this, next_shadow, True)
            return
        if isinstance(n, exp.Table):
            return
        if isinstance(n, exp.Column):
            tbl = (n.table or "").strip().lower()
            cname = (n.name or "").strip().lower()
            if tbl:
                if tbl not in param_namespaces and tbl not in shadowed_inner:
                    tables.add(tbl)
            elif not in_nested_quant:
                if _PAIR_COL_RE.match(cname):
                    tables.add("__parent_pair__")
                else:
                    has_unqualified = True
            elif _PAIR_COL_RE.match(cname):
                tables.add("__parent_pair__")
            return
        for _, child_v in n.args.items():
            if isinstance(child_v, list):
                for item in child_v:
                    _visit(item, shadowed_inner, in_nested_quant)
            elif isinstance(child_v, exp.Expression):
                _visit(child_v, shadowed_inner, in_nested_quant)

    _visit(node, set(), False)
    return tables, has_unqualified


def _collect_select_aliases(sel: exp.Select) -> Set[str]:
    aliases: Set[str] = set()
    from_n = sel.args.get("from_") or sel.args.get("from")
    if from_n and isinstance(from_n.this, exp.Table):
        if from_n.this.name:
            aliases.add(from_n.this.name.strip().lower())
        if from_n.this.alias:
            aliases.add(from_n.this.alias.strip().lower())
    for j in sel.args.get("joins") or []:
        if isinstance(j, exp.Join) and isinstance(j.this, exp.Table):
            if j.this.name:
                aliases.add(j.this.name.strip().lower())
            if j.this.alias:
                aliases.add(j.this.alias.strip().lower())
    return aliases


def _normalize_sql_quantifiers_in_node(
    node: Optional[exp.Expression],
    outer_aliases: Set[str],
    param_namespaces: Set[str],
    query_str: str,
) -> Optional[exp.Expression]:
    """Rewrite standard SQL `EXISTS` and `<cmp> ALL/ANY (SELECT ...)` into `ThereExists`/`ForAll`."""
    if node is None or not isinstance(node, exp.Expression):
        return node

    if isinstance(node, exp.Select):
        local_aliases = outer_aliases | _collect_select_aliases(node)
        for k in ("from_", "from", "joins", "where", "expressions", "group", "having", "order", "qualify"):
            val = node.args.get(k)
            if isinstance(val, list):
                node.set(
                    k,
                    [_normalize_sql_quantifiers_in_node(v, local_aliases, param_namespaces, query_str) for v in val],
                )
            elif isinstance(val, exp.Expression):
                node.set(k, _normalize_sql_quantifiers_in_node(val, local_aliases, param_namespaces, query_str))
        return node

    for k, val in list(node.args.items()):
        if isinstance(val, list):
            node.set(
                k,
                [
                    _normalize_sql_quantifiers_in_node(v, outer_aliases, param_namespaces, query_str)
                    if isinstance(v, exp.Expression)
                    else v
                    for v in val
                ],
            )
        elif isinstance(val, exp.Expression):
            node.set(k, _normalize_sql_quantifiers_in_node(val, outer_aliases, param_namespaces, query_str))

    def _validate_simple_subquery(sub_raw: Optional[exp.Expression], kind_label: str, err_node: exp.Expression) -> exp.Select:
        sub = _unwrap_subquery_or_paren(sub_raw)
        if not isinstance(sub, exp.Select):
            l, s, e = _safe_node_span(err_node)
            raise UrsinasCompilerError(f"Quantified {kind_label} subquery must be a SELECT statement.", query_str, l, s, e)
        if sub.args.get("joins") or sub.args.get("group"):
            l, s, e = _safe_node_span(err_node)
            raise UrsinasCompilerError(
                f"Quantified {kind_label} subquery with JOIN or GROUP BY is not supported directly; materialize it as a CTE/DEFINE RELATION first.",
                query_str,
                l,
                s,
                e,
            )
        f_node = sub.args.get("from_") or sub.args.get("from")
        if f_node is None or not isinstance(f_node.this, exp.Table):
            l, s, e = _safe_node_span(err_node)
            raise UrsinasCompilerError(
                f"Quantified {kind_label} subquery requires a FROM <table> source.",
                query_str,
                l,
                s,
                e,
            )
        return sub

    if isinstance(node, exp.Exists):
        sub = _validate_simple_subquery(node.this, "EXISTS", node)
        src_tbl = (sub.args.get("from_") or sub.args.get("from")).this.copy()
        sub_where = sub.args.get("where")
        if sub_where is not None and sub_where.this is not None:
            on_expr = _normalize_sql_quantifiers_in_node(
                sub_where.this.copy(), outer_aliases, param_namespaces, query_str
            )
        else:
            on_expr = None
        corr_c: List[exp.Expression] = []
        inner_c: List[exp.Expression] = []
        for conj in _extract_top_conjuncts(on_expr):
            trefs, _ = _collect_col_tables_respecting_scope(conj, param_namespaces)
            if trefs & outer_aliases or "__parent_pair__" in trefs:
                corr_c.append(conj)
            else:
                inner_c.append(conj)
        if corr_c:
            combined_on = _combine_conjuncts(corr_c)
            formula = _combine_conjuncts(inner_c) if inner_c else exp.Boolean(this=True)
            return ThereExists(
                this=formula,
                source=src_tbl,
                on=combined_on,
                cross_ok=False,
                syntax=exp.Literal.string("exists_subquery"),
            )
        formula = _combine_conjuncts(inner_c) if inner_c else exp.Boolean(this=True)
        return ThereExists(
            this=formula,
            source=src_tbl,
            on=None,
            cross_ok=True,
            syntax=exp.Literal.string("exists_subquery"),
        )

    cmp_cls = type(node)
    if cmp_cls in _CMP_TYPE_TO_CODE:
        lhs = node.this
        rhs = node.expression
        q_sub_node = None
        flipped = False
        if isinstance(rhs, (exp.All, exp.Any)):
            q_sub_node = rhs
            cmp_expr = lhs
        elif isinstance(lhs, (exp.All, exp.Any)):
            q_sub_node = lhs
            cmp_expr = rhs
            flipped = True

        if q_sub_node is not None:
            is_all = isinstance(q_sub_node, exp.All)
            sub = _validate_simple_subquery(q_sub_node.this, "ALL" if is_all else "ANY", node)
            src_tbl = (sub.args.get("from_") or sub.args.get("from")).this.copy()
            proj_list = list(sub.expressions or [])
            if len(proj_list) != 1:
                l, s, e = _safe_node_span(node)
                raise UrsinasCompilerError(
                    f"Quantified {'ALL' if is_all else 'ANY'} subquery must project exactly 1 column.",
                    query_str,
                    l,
                    s,
                    e,
                )
            proj = proj_list[0].this if isinstance(proj_list[0], exp.Alias) else proj_list[0]
            out_cmp_cls = _FLIP_CMP_CLASS[cmp_cls] if flipped else cmp_cls
            formula = out_cmp_cls(this=cmp_expr.copy(), expression=proj.copy())

            sub_where = sub.args.get("where")
            on_expr = None
            if sub_where is not None and sub_where.this is not None:
                on_expr = _normalize_sql_quantifiers_in_node(
                    sub_where.this.copy(), outer_aliases, param_namespaces, query_str
                )
            klass = ForAll if is_all else ThereExists
            return klass(
                this=formula,
                source=src_tbl,
                on=on_expr,
                cross_ok=(on_expr is None),
                syntax=exp.Literal.string("all_subquery" if is_all else "any_subquery"),
            )

    return node


def _split_cross_comparison(
    conj: exp.Expression,
    outer_aliases: Set[str],
    inner_aliases: Set[str],
    param_namespaces: Set[str],
) -> Optional[Tuple[str, exp.Expression, exp.Expression]]:
    """Return `(op_code, outer_side, inner_side)` for binary comparisons cleanly separating outer and inner sides."""
    unwrapped = conj
    while isinstance(unwrapped, exp.Paren):
        unwrapped = unwrapped.this
    op_code = _CMP_TYPE_TO_CODE.get(type(unwrapped))
    if op_code is None:
        return None
    lt_tables, lt_unqual = _collect_col_tables_respecting_scope(unwrapped.this, param_namespaces)
    rt_tables, rt_unqual = _collect_col_tables_respecting_scope(unwrapped.expression, param_namespaces)

    def _side_role(tables: Set[str], unqual: bool) -> Optional[str]:
        touches_outer = bool(tables & outer_aliases or "__parent_pair__" in tables)
        touches_inner = bool(tables & inner_aliases)
        if not tables and unqual:
            return None
        if touches_outer and not touches_inner:
            return "outer"
        if touches_inner and not touches_outer:
            return "inner"
        return None

    lr = _side_role(lt_tables, lt_unqual)
    rr = _side_role(rt_tables, rt_unqual)
    if lr == "outer" and rr == "inner":
        return (op_code, unwrapped.this.copy(), unwrapped.expression.copy())
    if lr == "inner" and rr == "outer":
        return (_FLIP_CMP_CODE[op_code], unwrapped.expression.copy(), unwrapped.this.copy())
    return None


def _rewrite_formula_columns(
    node: Optional[exp.Expression],
    outer_prefix_map: Dict[str, str],
    inner_aliases: Set[str],
    o_pfx: str,
    i_pfx: str,
    param_namespaces: Set[str],
    outer_pair_cols: Set[str],
    single_outer_fallback: bool,
) -> Optional[exp.Expression]:
    """Rewrite table-scoped and unqualified column references into flat pair-CTE columns cleanly."""
    if node is None or not isinstance(node, exp.Expression):
        return node

    def _walk(cur: Any, shadowed_nested: Set[str], inside_nested_quant: bool) -> Any:
        if not isinstance(cur, exp.Expression):
            return cur
        if isinstance(cur, (ForAll, ThereExists)):
            src = cur.args.get("source")
            sub_inner: Set[str] = set()
            if isinstance(src, exp.Table):
                if src.name:
                    sub_inner.add(src.name.strip().lower())
                if src.alias:
                    sub_inner.add(src.alias.strip().lower())
            next_shadow = shadowed_nested | sub_inner
            cur_copy = cur.copy()
            if cur_copy.args.get("on") is not None:
                cur_copy.set("on", _walk(cur_copy.args.get("on"), next_shadow, True))
            if cur_copy.this is not None:
                cur_copy.set("this", _walk(cur_copy.this, next_shadow, True))
            return cur_copy
        if isinstance(cur, exp.Table):
            return cur.copy()
        if isinstance(cur, exp.Column):
            tbl = (cur.table or "").strip().lower()
            cname = cur.name
            cname_l = cname.strip().lower()
            if tbl:
                if tbl in param_namespaces or tbl in shadowed_nested:
                    return cur.copy()
                if tbl in inner_aliases:
                    return exp.Column(this=exp.Identifier(this=f"{i_pfx}{cname}", quoted=False))
                if tbl in outer_prefix_map:
                    prev_pfx = outer_prefix_map[tbl]
                    return exp.Column(this=exp.Identifier(this=f"{o_pfx}{prev_pfx}{cname}", quoted=False))
                return cur.copy()
            if cname_l == "fol_oid" or cname_l in outer_pair_cols or _PAIR_COL_RE.match(cname_l):
                return exp.Column(this=exp.Identifier(this=f"{o_pfx}{cname}", quoted=False))
            if not inside_nested_quant:
                if inner_aliases or not single_outer_fallback:
                    return exp.Column(this=exp.Identifier(this=f"{i_pfx}{cname}", quoted=False))
                return exp.Column(this=exp.Identifier(this=f"{o_pfx}{cname}", quoted=False))
            return cur.copy()

        copy_node = cur.copy()
        for k, val in list(copy_node.args.items()):
            if isinstance(val, list):
                copy_node.set(
                    k,
                    [_walk(v, shadowed_nested, inside_nested_quant) if isinstance(v, exp.Expression) else v for v in val],
                )
            elif isinstance(val, exp.Expression):
                copy_node.set(k, _walk(val, shadowed_nested, inside_nested_quant))
        return copy_node

    return _walk(node, set(), False)


def _infer_quantifier_fuzzy_hint(
    qnode: exp.Expression,
    schema_meta: Dict[str, Dict[str, str]],
) -> str:
    local_tt = annotate_truth_types(qnode, schema_meta=schema_meta, callable_specs=None)
    q_tt = get_truth_type(qnode, local_tt)
    if q_tt in (TruthType.FUZZY, TruthType.NEUTROSOPHIC):
        return "true"
    if q_tt == TruthType.BOOL:
        return "false"
    return "auto"


def _lower_all_quantifiers(
    all_ctes: List[exp.CTE],
    actual_query: exp.Expression,
    used_names: Set[str],
    config_settings: Dict[str, Any],
    schema_meta: Dict[str, Dict[str, str]],
    param_namespaces: Set[str],
    domains: Set[str],
    query_str: str,
) -> Tuple[List[exp.CTE], exp.Expression]:
    """Normalize SQL EXISTS/ALL/ANY and lower all FOR ALL / THERE EXISTS quantifiers bottom-up."""
    q_mode = config_settings.get("quantifier_mode", "pmean")
    q_p = float(config_settings.get("quantifier_p", 2.0))
    q_tau = float(config_settings.get("quantifier_tau", 0.2))
    q_counter = [0]
    pair_cte_cols: Dict[str, Set[str]] = {}

    def _next_q_idx() -> int:
        q_counter[0] += 1
        return q_counter[0]

    def _build_quant_expr(
        qnode: exp.Expression,
        outer_src_name: str,
        outer_prefix_map: Dict[str, str],
        emit_cte_fn: Any,
    ) -> exp.Expression:
        is_all = isinstance(qnode, ForAll)
        q_kind = "ALL" if is_all else "EXISTS"
        fuzzy_hint = _infer_quantifier_fuzzy_hint(qnode, schema_meta)
        formula = qnode.this.copy() if qnode.this is not None else exp.Boolean(this=True)
        src_node = qnode.args.get("source")
        on_expr = qnode.args.get("on")

        if isinstance(src_node, exp.Table):
            inner_tbl_name = src_node.name or str(src_node)
            inner_alias = src_node.alias or inner_tbl_name
            inner_tbl_ref = src_node.copy()
        else:
            inner_tbl_name = str(src_node)
            inner_alias = inner_tbl_name
            inner_tbl_ref = exp.Table(this=exp.Identifier(this=inner_tbl_name, quoted=False))

        inner_aliases: Set[str] = {inner_tbl_name.strip().lower(), inner_alias.strip().lower()}
        effective_param_ns = param_namespaces - inner_aliases
        effective_outer_map = {k: v for k, v in outer_prefix_map.items() if k not in inner_aliases}
        effective_outer_aliases = set(effective_outer_map.keys())
        outer_pair_cols = pair_cte_cols.get(outer_src_name.lower(), set())

        inner_only_c: List[exp.Expression] = []
        cross_cmp_specs: List[Tuple[str, exp.Expression, exp.Expression]] = []
        residual_corr_c: List[exp.Expression] = []

        for conj in _extract_top_conjuncts(on_expr):
            trefs, _ = _collect_col_tables_respecting_scope(conj, effective_param_ns)
            touches_outer = bool((trefs & effective_outer_aliases) or "__parent_pair__" in trefs)
            touches_inner = bool(trefs & inner_aliases)
            if touches_inner and not touches_outer:
                inner_only_c.append(conj)
            else:
                split = _split_cross_comparison(conj, effective_outer_aliases, inner_aliases, effective_param_ns)
                if split is not None:
                    cross_cmp_specs.append(split)
                else:
                    residual_corr_c.append(conj)

        effective_inner_name = inner_tbl_name
        if inner_only_c:
            qfilt_name = allocate_fol_cte_name("qfilt", used_names)
            inner_filter_cond = _combine_conjuncts(inner_only_c)
            filt_call = exp.Anonymous(
                this="FOL_FILTER_DOMAIN",
                expressions=[
                    exp.Column(
                        this=exp.Star(),
                        table=exp.Identifier(this=inner_alias, quoted=False),
                    ),
                    inner_filter_cond,
                ],
            )
            filt_sel = exp.Select(
                expressions=[filt_call],
                from_=exp.From(this=inner_tbl_ref.copy()),
            )
            emit_cte_fn(exp.CTE(this=filt_sel, alias=exp.TableAlias(this=exp.Identifier(this=qfilt_name, quoted=False))))
            effective_inner_name = qfilt_name
            inner_tbl_ref = exp.Table(
                this=exp.Identifier(this=qfilt_name, quoted=False),
                alias=exp.TableAlias(this=exp.Identifier(this=inner_alias, quoted=False)),
            )

        f_tables, _ = _collect_col_tables_respecting_scope(formula, effective_param_ns)
        formula_refs_outer = bool((f_tables & effective_outer_aliases) or "__parent_pair__" in f_tables)

        if not cross_cmp_specs and not residual_corr_c and not formula_refs_outer:
            eval_name = allocate_fol_cte_name("qeval", used_names)
            global_formula = formula
            if isinstance(global_formula, exp.Boolean):
                global_formula = exp.Anonymous(
                    this="FOL_CONST_MASK",
                    expressions=[
                        exp.Table(this=exp.Identifier(this=effective_inner_name, quoted=False)),
                        exp.Literal.number(1 if bool(global_formula.this) else 0),
                    ],
                )
            eval_sel = exp.Select(
                expressions=[
                    exp.Alias(this=global_formula, alias=exp.Identifier(this="fol_qval", quoted=False)),
                ],
                from_=exp.From(this=inner_tbl_ref.copy()),
            )
            eval_sel = _lower_select_or_union(
                eval_sel,
                parent_alias_prefix={k: "" for k in inner_aliases},
                emit_cte_fn=emit_cte_fn,
            )
            emit_cte_fn(exp.CTE(this=eval_sel, alias=exp.TableAlias(this=exp.Identifier(this=eval_name, quoted=False))))
            return exp.Anonymous(
                this="FOL_QUANT_GLOBAL",
                expressions=[
                    exp.Table(this=exp.Identifier(this=outer_src_name, quoted=False)),
                    exp.Table(this=exp.Identifier(this=eval_name, quoted=False)),
                    exp.Literal.string(q_kind),
                    exp.Literal.string(fuzzy_hint),
                    exp.Literal.string(q_mode),
                    exp.Literal.number(q_p),
                    exp.Literal.number(q_tau),
                ],
            )

        k_idx = _next_q_idx()
        o_pfx = f"fo{k_idx}_"
        i_pfx = f"fi{k_idx}_"
        pairs_name = allocate_fol_cte_name("qpairs", used_names)

        ops_spec = ",".join(spec[0] for spec in cross_cmp_specs)
        outer_key_exprs: List[exp.Expression] = []
        inner_key_exprs: List[exp.Expression] = []
        for _, ok_e, ik_e in cross_cmp_specs:
            def _prefix_outer_key(n: Any) -> Any:
                if isinstance(n, exp.Column):
                    tb = (n.table or "").strip().lower()
                    cn = n.name
                    if tb and tb in effective_outer_map and effective_outer_map[tb]:
                        return exp.Column(this=exp.Identifier(this=f"{effective_outer_map[tb]}{cn}", quoted=False))
                return n

            ok_rewritten = ok_e.transform(_prefix_outer_key) if isinstance(ok_e, exp.Expression) else ok_e
            outer_key_exprs.append(ok_rewritten)
            inner_key_exprs.append(ik_e.copy() if isinstance(ik_e, exp.Expression) else ik_e)

        pairs_call = exp.Anonymous(
            this="FOL_QUANT_PAIRS",
            expressions=[
                exp.Table(this=exp.Identifier(this=outer_src_name, quoted=False)),
                exp.Table(this=exp.Identifier(this=effective_inner_name, quoted=False)),
                exp.Literal.string(o_pfx),
                exp.Literal.string(i_pfx),
                exp.Literal.string(ops_spec),
                *outer_key_exprs,
                *inner_key_exprs,
            ],
        )
        pairs_sel = exp.Select(expressions=[pairs_call])
        emit_cte_fn(exp.CTE(this=pairs_sel, alias=exp.TableAlias(this=exp.Identifier(this=pairs_name, quoted=False))))

        pairs_known: Set[str] = {"fol_oid"} | {f"{o_pfx}{c}" for c in outer_pair_cols}
        pair_cte_cols[pairs_name.lower()] = pairs_known

        pairs_eval_src = pairs_name
        single_outer_fb = len(effective_outer_aliases) <= 1

        if residual_corr_c:
            rewritten_res_conds = [
                _rewrite_formula_columns(
                    c,
                    effective_outer_map,
                    inner_aliases,
                    o_pfx,
                    i_pfx,
                    effective_param_ns,
                    outer_pair_cols,
                    single_outer_fb,
                )
                for c in residual_corr_c
            ]
            res_where = _combine_conjuncts([c for c in rewritten_res_conds if c is not None])
            qpf_name = allocate_fol_cte_name("qpf", used_names)
            qpf_expr = (
                exp.Anonymous(
                    this="FOL_FILTER_DOMAIN",
                    expressions=[
                        exp.Column(
                            this=exp.Star(),
                            table=exp.Identifier(this=pairs_name, quoted=False),
                        ),
                        res_where,
                    ],
                )
                if res_where is not None
                else exp.Star()
            )
            qpf_sel = exp.Select(
                expressions=[qpf_expr],
                from_=exp.From(this=exp.Table(this=exp.Identifier(this=pairs_name, quoted=False))),
            )
            emit_cte_fn(exp.CTE(this=qpf_sel, alias=exp.TableAlias(this=exp.Identifier(this=qpf_name, quoted=False))))
            pair_cte_cols[qpf_name.lower()] = pairs_known
            pairs_eval_src = qpf_name

        rewritten_formula = _rewrite_formula_columns(
            formula,
            effective_outer_map,
            inner_aliases,
            o_pfx,
            i_pfx,
            effective_param_ns,
            outer_pair_cols,
            single_outer_fb,
        )
        if isinstance(rewritten_formula, exp.Boolean):
            if bool(rewritten_formula.this):
                rewritten_formula = exp.GTE(
                    this=exp.Column(this=exp.Identifier(this="fol_oid", quoted=False)),
                    expression=exp.Neg(this=exp.Literal.number(1)),
                )
            else:
                rewritten_formula = exp.LT(
                    this=exp.Column(this=exp.Identifier(this="fol_oid", quoted=False)),
                    expression=exp.Neg(this=exp.Literal.number(1)),
                )

        child_alias_prefix: Dict[str, str] = {}
        for oa, opfx in effective_outer_map.items():
            child_alias_prefix[oa] = f"{o_pfx}{opfx}"
        for ia in inner_aliases:
            child_alias_prefix[ia] = i_pfx

        eval_name = allocate_fol_cte_name("qeval", used_names)
        eval_sel = exp.Select(
            expressions=[
                exp.Column(this=exp.Identifier(this="fol_oid", quoted=False)),
                exp.Alias(this=rewritten_formula, alias=exp.Identifier(this="fol_qval", quoted=False)),
            ],
            from_=exp.From(this=exp.Table(this=exp.Identifier(this=pairs_eval_src, quoted=False))),
        )
        eval_sel = _lower_select_or_union(
            eval_sel,
            parent_alias_prefix=child_alias_prefix,
            emit_cte_fn=emit_cte_fn,
        )
        emit_cte_fn(exp.CTE(this=eval_sel, alias=exp.TableAlias(this=exp.Identifier(this=eval_name, quoted=False))))

        return exp.Anonymous(
            this="FOL_QUANT_AGG",
            expressions=[
                exp.Table(this=exp.Identifier(this=outer_src_name, quoted=False)),
                exp.Table(this=exp.Identifier(this=eval_name, quoted=False)),
                exp.Literal.string(q_kind),
                exp.Literal.string(fuzzy_hint),
                exp.Literal.string(q_mode),
                exp.Literal.number(q_p),
                exp.Literal.number(q_tau),
            ],
        )

    def _lower_expr_quantifiers(
        expr_node: Optional[exp.Expression],
        outer_src_name: str,
        outer_prefix_map: Dict[str, str],
        emit_cte_fn: Any,
    ) -> Optional[exp.Expression]:
        if expr_node is None or not isinstance(expr_node, exp.Expression):
            return expr_node
        if isinstance(expr_node, (ForAll, ThereExists)):
            return _build_quant_expr(expr_node, outer_src_name, outer_prefix_map, emit_cte_fn)
        copy_n = expr_node.copy()
        for k, val in list(copy_n.args.items()):
            if k in ("with", "with_"):
                continue
            if isinstance(val, list):
                copy_n.set(
                    k,
                    [
                        _lower_expr_quantifiers(v, outer_src_name, outer_prefix_map, emit_cte_fn)
                        if isinstance(v, exp.Expression)
                        else v
                        for v in val
                    ],
                )
            elif isinstance(val, exp.Expression):
                copy_n.set(k, _lower_expr_quantifiers(val, outer_src_name, outer_prefix_map, emit_cte_fn))
        return copy_n

    def _lower_select_or_union(
        node: exp.Expression,
        parent_alias_prefix: Dict[str, str],
        emit_cte_fn: Any,
    ) -> exp.Expression:
        if isinstance(node, exp.Union):
            out_u = node.copy()
            if out_u.this is not None:
                out_u.set("this", _lower_select_or_union(out_u.this, parent_alias_prefix, emit_cte_fn))
            if out_u.expression is not None:
                out_u.set("expression", _lower_select_or_union(out_u.expression, parent_alias_prefix, emit_cte_fn))
            return out_u
        if not isinstance(node, exp.Select):
            return node

        has_q = any(
            isinstance(sub, (ForAll, ThereExists))
            for k in ("where", "expressions", "having", "order", "qualify")
            if node.args.get(k) is not None
            for sub in (
                [x for item in node.args.get(k) if isinstance(item, exp.Expression) for x in item.walk()]
                if isinstance(node.args.get(k), list)
                else node.args.get(k).walk()
            )
        )
        if not has_q:
            return node

        sel = node.copy()

        from_n = sel.args.get("from_") or sel.args.get("from")
        if from_n is None or not isinstance(from_n.this, exp.Table):
            return sel

        cur_alias_map = dict(parent_alias_prefix)
        outer_tbl = from_n.this
        outer_src_name = outer_tbl.name or str(outer_tbl)
        outer_alias = outer_tbl.alias or outer_src_name
        if outer_src_name.strip().lower() not in cur_alias_map:
            cur_alias_map[outer_src_name.strip().lower()] = ""
        if outer_alias.strip().lower() not in cur_alias_map:
            cur_alias_map[outer_alias.strip().lower()] = ""

        joins = list(sel.args.get("joins") or [])
        if joins:
            for j in joins:
                if isinstance(j, exp.Join) and isinstance(j.this, exp.Table):
                    jt = j.this
                    jn = (jt.name or "").strip().lower()
                    ja = (jt.alias or jn).strip().lower()
                    if jn and jn not in cur_alias_map:
                        cur_alias_map[jn] = ""
                    if ja and ja not in cur_alias_map:
                        cur_alias_map[ja] = ""
            qbase_name = allocate_fol_cte_name("qbase", used_names)
            base_sel = exp.Select(
                expressions=[exp.Star()],
                from_=exp.From(this=outer_tbl.copy()),
                joins=[j.copy() for j in joins],
            )
            emit_cte_fn(exp.CTE(this=base_sel, alias=exp.TableAlias(this=exp.Identifier(this=qbase_name, quoted=False))))
            sel.set("joins", [])
            sel.set(
                "from_",
                exp.From(
                    this=exp.Table(
                        this=exp.Identifier(this=qbase_name, quoted=False),
                        alias=exp.TableAlias(this=exp.Identifier(this=outer_alias, quoted=False)),
                    )
                ),
            )
            outer_src_name = qbase_name

        where_node = sel.args.get("where")
        if where_node is not None and where_node.this is not None:
            new_where_expr = _lower_expr_quantifiers(
                where_node.this, outer_src_name, cur_alias_map, emit_cte_fn
            )
            where_node.set("this", new_where_expr)

        proj_has_q = any(
            isinstance(sub, (ForAll, ThereExists))
            for k in ("expressions", "having", "order", "qualify")
            if sel.args.get(k) is not None
            for sub in (
                [x for item in sel.args.get(k) if isinstance(item, exp.Expression) for x in item.walk()]
                if isinstance(sel.args.get(k), list)
                else sel.args.get(k).walk()
            )
        )
        if not proj_has_q:
            return sel

        if where_node is not None and type(where_node) is exp.Where:
            qflt_name = allocate_fol_cte_name("qflt", used_names)
            flt_sel = exp.Select(
                expressions=[exp.Star()],
                from_=exp.From(
                    this=exp.Table(
                        this=exp.Identifier(this=outer_src_name, quoted=False),
                        alias=exp.TableAlias(this=exp.Identifier(this=outer_alias, quoted=False)),
                    )
                ),
                where=where_node.copy(),
            )
            emit_cte_fn(exp.CTE(this=flt_sel, alias=exp.TableAlias(this=exp.Identifier(this=qflt_name, quoted=False))))
            if outer_src_name.lower() in pair_cte_cols:
                pair_cte_cols[qflt_name.lower()] = pair_cte_cols[outer_src_name.lower()]
            outer_src_name = qflt_name
            sel.set(
                "from_",
                exp.From(
                    this=exp.Table(
                        this=exp.Identifier(this=qflt_name, quoted=False),
                        alias=exp.TableAlias(this=exp.Identifier(this=outer_alias, quoted=False)),
                    )
                ),
            )
            sel.set("where", None)

        for k in ("expressions", "having", "order", "qualify"):
            val = sel.args.get(k)
            if isinstance(val, list):
                sel.set(
                    k,
                    [_lower_expr_quantifiers(v, outer_src_name, cur_alias_map, emit_cte_fn) for v in val],
                )
            elif isinstance(val, exp.Expression):
                sel.set(k, _lower_expr_quantifiers(val, outer_src_name, cur_alias_map, emit_cte_fn))

        return sel

    norm_ctes: List[exp.CTE] = []
    for cte in all_ctes:
        if isinstance(cte, exp.CTE) and cte.this is not None:
            cte_copy = cte.copy()
            cte_copy.set(
                "this",
                _normalize_sql_quantifiers_in_node(cte_copy.this, set(), param_namespaces, query_str),
            )
            norm_ctes.append(cte_copy)
        else:
            norm_ctes.append(cte)

    norm_query = _normalize_sql_quantifiers_in_node(actual_query, set(), param_namespaces, query_str)

    final_ctes: List[exp.CTE] = []

    def _emit_cte(c: exp.CTE) -> None:
        final_ctes.append(c)

    for cte in norm_ctes:
        if isinstance(cte, exp.CTE) and cte.this is not None:
            lowered_body = _lower_select_or_union(cte.this, parent_alias_prefix={}, emit_cte_fn=_emit_cte)
            cte_out = cte.copy()
            cte_out.set("this", lowered_body)
            final_ctes.append(cte_out)
        else:
            final_ctes.append(cte)

    final_query = _lower_select_or_union(norm_query, parent_alias_prefix={}, emit_cte_fn=_emit_cte)
    return final_ctes, final_query


lower_fol_phase3 = lower_fol_phase2
lower_fol_phase4 = lower_fol_phase2
