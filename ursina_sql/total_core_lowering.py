"""
Phase 2c Total-Core Lowering Pass for UrsinaSQL.

Transforms:
  1. Pure Differentiable Stored Functions (`WITH FUNCTION f(x, ...) AS (expr)`)
     via hygienic, cycle-checked, applicative-order AST macro expansion.
  2. Bounded Recursion & Static Sequence Unrolling:
     - `WITH RECURSIVE state AS (base UNION ALL step) MAX_DEPTH K`
     - `state AS (base REPEAT K [AS t] step)`
     - `state AS (base SCAN K [AS t] step)`
     into a flat, statically terminating, acyclic CTE DAG (0 runtime loops).

Totality & Security Guarantees:
  - Rejects unbounded `WITH RECURSIVE` CTEs (missing `MAX_DEPTH K`).
  - Enforces `1 <= K <= MAX_RECURSION_DEPTH` (default 256).
  - Rejects direct and mutually recursive `FUNCTION` macros and depth > 32.
  - Enforces expanded AST node budget (`MAX_EXPANDED_AST_NODES = 25000`).
  - Emits single-underscore hygienic CTE names (`_rec_<name>_s<i>`) so SEC-2 dunder
    and AST safety checks remain satisfied.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
from sqlglot import exp

from .fol_lowering import lower_fol_phase2, validate_fol_guards
from .hol_lowering import lower_hol
from .shape_inference import UrsinasCompilerError, get_node_span
from .ursinasqlv2 import BoundedLoop, ConfigBlock, FolProgram, Matmul, SoftCase, SoftIf, WithFunction


MAX_RECURSION_DEPTH = 256
MAX_MACRO_DEPTH = 32
MAX_EXPANDED_AST_NODES = 25000

_COMPOUND_PRECEDENCE_NODES = (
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
    Matmul,
    SoftIf,
    SoftCase,
)


def _count_ast_nodes(node: Optional[exp.Expression]) -> int:
    if node is None or not isinstance(node, exp.Expression):
        return 0
    return sum(1 for _ in node.walk())


def _parse_positive_int(
    node: Optional[exp.Expression],
    label: str,
    query_str: str,
    err_node: Optional[exp.Expression] = None,
) -> int:
    span_target = node if node is not None else err_node
    l, s, e = get_node_span(span_target) if span_target is not None else (None, None, None)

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
        raise UrsinasCompilerError(
            f"{label} bound must be a static integer in [1, {MAX_RECURSION_DEPTH}], got {node.sql() if isinstance(node, exp.Expression) else node!r}.",
            query_str,
            l,
            s,
            e,
        )
    return val


def _extract_macros(
    with_node: exp.With,
    query_str: str,
) -> Tuple[Dict[str, Tuple[List[str], exp.Expression, WithFunction]], List[exp.Expression]]:
    macros: Dict[str, Tuple[List[str], exp.Expression, WithFunction]] = {}
    kept_params: List[exp.Expression] = []

    for item in list(with_node.args.get("params") or []):
        if isinstance(item, WithFunction):
            name_node = item.this
            raw_name = name_node.name if hasattr(name_node, "name") else str(name_node)
            fn_key = raw_name.strip().lower()
            if not fn_key:
                l, s, e = get_node_span(item)
                raise UrsinasCompilerError("FUNCTION macro name cannot be empty.", query_str, l, s, e)
            if fn_key in macros:
                l, s, e = get_node_span(item)
                raise UrsinasCompilerError(f"Duplicate FUNCTION macro declaration '{raw_name}'.", query_str, l, s, e)

            param_names: List[str] = []
            seen_p: Set[str] = set()
            for p_node in (item.args.get("params") or []):
                p_name = p_node.name if hasattr(p_node, "name") else str(p_node)
                p_key = p_name.strip().lower()
                if p_key in seen_p:
                    l, s, e = get_node_span(item)
                    raise UrsinasCompilerError(
                        f"Duplicate parameter '{p_name}' in FUNCTION '{raw_name}'.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                seen_p.add(p_key)
                param_names.append(p_key)

            body = item.args.get("expression")
            if body is None or not isinstance(body, exp.Expression):
                l, s, e = get_node_span(item)
                raise UrsinasCompilerError(
                    f"FUNCTION '{raw_name}' requires a valid expression body.",
                    query_str,
                    l,
                    s,
                    e,
                )
            macros[fn_key] = (param_names, body, item)
        else:
            kept_params.append(item)

    return macros, kept_params


def _substitute_macro_params(
    body: exp.Expression,
    param_map: Dict[str, exp.Expression],
) -> exp.Expression:
    """Replace unqualified Column(param) occurrences with cloned actual arguments cleanly."""

    def _xform(node: exp.Expression) -> exp.Expression:
        if (
            isinstance(node, exp.Column)
            and node.args.get("table") is None
            and node.args.get("db") is None
        ):
            col_key = node.name.lower()
            if col_key in param_map:
                arg_clone = param_map[col_key].copy()
                if isinstance(arg_clone, _COMPOUND_PRECEDENCE_NODES):
                    parent = node.parent
                    # Wrap compound expressions in Paren when used inside compound/postfix AST contexts
                    if parent is None or isinstance(
                        parent,
                        _COMPOUND_PRECEDENCE_NODES + (exp.Dot, exp.Bracket),
                    ):
                        return exp.Paren(this=arg_clone)
                return arg_clone
        return node

    return body.transform(_xform)


def _expand_macros_in_node(
    node: exp.Expression,
    macros: Dict[str, Tuple[List[str], exp.Expression, WithFunction]],
    call_stack: Tuple[str, ...],
    budget: List[int],
    query_str: str,
) -> exp.Expression:
    if not macros or node is None:
        return node

    def _xform(cur: exp.Expression) -> exp.Expression:
        if isinstance(cur, exp.Anonymous):
            fn_name = str(cur.this)
            fn_key = fn_name.lower()
            if fn_key in macros:
                if fn_key in call_stack:
                    l, s, e = get_node_span(cur)
                    cycle = " -> ".join(call_stack + (fn_key,))
                    raise UrsinasCompilerError(
                        f"Cyclic/recursive FUNCTION macro call detected: {cycle}.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                if len(call_stack) + 1 > MAX_MACRO_DEPTH:
                    l, s, e = get_node_span(cur)
                    raise UrsinasCompilerError(
                        f"FUNCTION macro expansion depth exceeded limit ({MAX_MACRO_DEPTH}).",
                        query_str,
                        l,
                        s,
                        e,
                    )

                param_names, body_tpl, _ = macros[fn_key]
                actual_args = list(cur.expressions or [])
                if len(actual_args) != len(param_names):
                    l, s, e = get_node_span(cur)
                    raise UrsinasCompilerError(
                        f"FUNCTION '{fn_name}' expects {len(param_names)} argument(s), got {len(actual_args)}.",
                        query_str,
                        l,
                        s,
                        e,
                    )

                expanded_args = [
                    _expand_macros_in_node(arg, macros, call_stack, budget, query_str)
                    for arg in actual_args
                ]
                param_map = dict(zip(param_names, expanded_args))
                substituted = _substitute_macro_params(body_tpl.copy(), param_map)
                budget[0] += _count_ast_nodes(substituted)
                if budget[0] > MAX_EXPANDED_AST_NODES:
                    l, s, e = get_node_span(cur)
                    raise UrsinasCompilerError(
                        f"Expanded SQL AST exceeded node limit ({MAX_EXPANDED_AST_NODES}).",
                        query_str,
                        l,
                        s,
                        e,
                    )
                return _expand_macros_in_node(
                    substituted,
                    macros,
                    call_stack + (fn_key,),
                    budget,
                    query_str,
                )
        return cur

    return node.transform(_xform)


def _references_table(node: Optional[exp.Expression], target_key: str) -> bool:
    if node is None:
        return False
    for tbl in node.find_all(exp.Table):
        tname = tbl.this.name if hasattr(tbl.this, "name") else str(tbl.this)
        if tname.lower() == target_key:
            return True
    for col in node.find_all(exp.Column):
        tbl_ref = col.args.get("table")
        if tbl_ref is not None:
            tname = tbl_ref.name if hasattr(tbl_ref, "name") else str(tbl_ref)
            if tname.lower() == target_key:
                return True
    return False


def _allocate_step_prefix(cte_name: str, used_names: Set[str]) -> str:
    candidate = f"_rec_{cte_name}"
    if not any(u.startswith(f"{candidate.lower()}_s") for u in used_names):
        return candidate
    suffix = 1
    while any(u.startswith(f"{candidate.lower()}_{suffix}_s") for u in used_names):
        suffix += 1
    return f"{candidate}_{suffix}"


def _subst_step_var(node: exp.Expression, step_var_key: str, step_idx: int) -> exp.Expression:
    def _xform(cur: exp.Expression) -> exp.Expression:
        if (
            isinstance(cur, exp.Column)
            and cur.args.get("table") is None
            and cur.args.get("db") is None
            and cur.name.lower() == step_var_key
        ):
            return exp.Literal.number(step_idx)
        return cur

    return node.transform(_xform)


def _rebind_cte_reference(
    step_select: exp.Expression,
    cte_name: str,
    prev_step_name: str,
) -> exp.Expression:
    cte_key = cte_name.lower()
    cloned = step_select.copy()

    has_unaliased = False
    explicit_aliases: Set[str] = set()
    for tbl in cloned.find_all(exp.Table):
        tname = tbl.this.name if hasattr(tbl.this, "name") else str(tbl.this)
        alias_node = tbl.args.get("alias")
        if alias_node is not None and alias_node.this is not None:
            alias_str = alias_node.this.name if hasattr(alias_node.this, "name") else str(alias_node.this)
            explicit_aliases.add(alias_str.lower())
        if tname.lower() == cte_key:
            tbl.set("this", exp.Identifier(this=prev_step_name, quoted=False))
            if alias_node is None:
                has_unaliased = True

    if has_unaliased or cte_key not in explicit_aliases:
        for col in cloned.find_all(exp.Column):
            tbl_node = col.args.get("table")
            if tbl_node is not None:
                tref = tbl_node.name if hasattr(tbl_node, "name") else str(tbl_node)
                if tref.lower() == cte_key:
                    col.set("table", exp.Identifier(this=prev_step_name, quoted=False))

    return cloned


def _unroll_bounded_cte(
    cte_name: str,
    base_select: exp.Expression,
    step_select: exp.Expression,
    steps: int,
    step_var: Optional[exp.Expression],
    used_names: Set[str],
    budget: List[int],
    query_str: str,
    err_node: exp.Expression,
) -> List[exp.CTE]:
    prefix = _allocate_step_prefix(cte_name, used_names)
    step_var_key: Optional[str] = None
    if step_var is not None:
        vname = step_var.name if hasattr(step_var, "name") else str(step_var)
        step_var_key = vname.strip().lower()

    step0_name = f"{prefix}_s0"
    used_names.add(step0_name.lower())
    unrolled: List[exp.CTE] = [
        exp.CTE(this=base_select.copy(), alias=exp.TableAlias(this=exp.Identifier(this=step0_name, quoted=False)))
    ]

    prev_name = step0_name
    for i in range(1, steps + 1):
        out_name = cte_name if i == steps else f"{prefix}_s{i}"
        used_names.add(out_name.lower())
        step_body = _rebind_cte_reference(step_select, cte_name, prev_name)
        if step_var_key is not None:
            step_body = _subst_step_var(step_body, step_var_key, i - 1)
        budget[0] += _count_ast_nodes(step_body)
        if budget[0] > MAX_EXPANDED_AST_NODES:
            l, s, e = get_node_span(err_node)
            raise UrsinasCompilerError(
                f"Expanded recursive CTE '{cte_name}' exceeded AST node limit ({MAX_EXPANDED_AST_NODES}).",
                query_str,
                l,
                s,
                e,
            )
        unrolled.append(
            exp.CTE(this=step_body, alias=exp.TableAlias(this=exp.Identifier(this=out_name, quoted=False)))
        )
        prev_name = out_name

    return unrolled


def lower_total_core(ast_root: exp.Expression, query_str: str = "") -> exp.Expression:
    """
    Lower Phase 2c Total-Core constructs (`FUNCTION` macros, `WITH RECURSIVE ... MAX_DEPTH K`,
    `REPEAT K`, `SCAN K`) into a flat, finite, acyclic UrsinaSQL AST.
    """
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return ast_root

    tree = ast_root.copy()
    validate_fol_guards(tree, query_str=query_str)
    tree = lower_hol(tree, query_str=query_str)
    tree = lower_fol_phase2(tree, query_str=query_str)
    select_root = tree.args.get("query") if isinstance(tree, ConfigBlock) else tree
    if isinstance(select_root, FolProgram):
        select_root = select_root.args.get("query")
    if not isinstance(select_root, exp.Select):
        return tree

    with_node = select_root.args.get("with_") or select_root.args.get("with")
    if with_node is None:
        return tree

    budget = [_count_ast_nodes(tree)]
    macros, kept_params = _extract_macros(with_node, query_str)
    if macros:
        with_node.set("params", kept_params)
        for cte in list(with_node.expressions or []):
            if isinstance(cte, exp.CTE) and cte.this is not None:
                cte.set("this", _expand_macros_in_node(cte.this, macros, (), budget, query_str))
        # Expand outer SELECT clauses after CTE bodies (without re-walking with_)
        for k in ("expressions", "where", "group", "having", "order", "qualify"):
            val = select_root.args.get(k)
            if isinstance(val, list):
                select_root.set(k, [_expand_macros_in_node(v, macros, (), budget, query_str) for v in val])
            elif isinstance(val, exp.Expression):
                select_root.set(k, _expand_macros_in_node(val, macros, (), budget, query_str))
        for j in (select_root.args.get("joins") or []):
            if isinstance(j, exp.Expression):
                for jk in ("on", "match", "method", "coeff"):
                    jv = j.args.get(jk)
                    if isinstance(jv, list):
                        j.set(jk, [_expand_macros_in_node(x, macros, (), budget, query_str) for x in jv])
                    elif isinstance(jv, exp.Expression):
                        j.set(jk, _expand_macros_in_node(jv, macros, (), budget, query_str))

    is_recursive_with = bool(with_node.args.get("recursive"))
    used_names: Set[str] = {
        c.alias.lower()
        for c in (with_node.expressions or [])
        if isinstance(c, exp.CTE) and c.alias
    }

    new_ctes: List[exp.CTE] = []
    for cte in list(with_node.expressions or []):
        if not isinstance(cte, exp.CTE):
            continue
        cte_name = cte.alias or f"cte_{len(new_ctes)}"
        cte_key = cte_name.lower()
        body = cte.this
        max_depth_node = cte.args.get("max_depth")

        if isinstance(body, BoundedLoop):
            mode = body.args.get("mode") or "REPEAT"
            steps = _parse_positive_int(body.args.get("steps"), mode, query_str, cte)
            if max_depth_node is not None:
                md = _parse_positive_int(max_depth_node, "MAX_DEPTH", query_str, cte)
                steps = min(steps, md)
            base_sel = body.args.get("this")
            step_sel = body.args.get("expression")
            step_var = body.args.get("step_var")
            if base_sel is None or step_sel is None:
                l, s, e = get_node_span(cte)
                raise UrsinasCompilerError(
                    f"{mode} CTE '{cte_name}' requires both a base SELECT and a step SELECT.",
                    query_str,
                    l,
                    s,
                    e,
                )
            new_ctes.extend(
                _unroll_bounded_cte(cte_name, base_sel, step_sel, steps, step_var, used_names, budget, query_str, cte)
            )
        elif isinstance(body, exp.Union) and (
            max_depth_node is not None
            or is_recursive_with
            or _references_table(body.expression, cte_key)
        ):
            if max_depth_node is None:
                l, s, e = get_node_span(cte)
                raise UrsinasCompilerError(
                    f"Unbounded recursive CTE '{cte_name}' is forbidden in Total Inner Core: specify MAX_DEPTH K (1 <= K <= {MAX_RECURSION_DEPTH}).",
                    query_str,
                    l,
                    s,
                    e,
                )
            steps = _parse_positive_int(max_depth_node, "MAX_DEPTH", query_str, cte)
            base_sel = body.this
            step_sel = body.expression
            new_ctes.extend(
                _unroll_bounded_cte(cte_name, base_sel, step_sel, steps, None, used_names, budget, query_str, cte)
            )
        elif is_recursive_with and _references_table(body, cte_key):
            l, s, e = get_node_span(cte)
            raise UrsinasCompilerError(
                f"Unbounded recursive CTE '{cte_name}' requires UNION ALL with MAX_DEPTH K (1 <= K <= {MAX_RECURSION_DEPTH}).",
                query_str,
                l,
                s,
                e,
            )
        else:
            if max_depth_node is not None:
                _parse_positive_int(max_depth_node, "MAX_DEPTH", query_str, cte)
                cte.set("max_depth", None)
            new_ctes.append(cte)

    with_node.set("expressions", new_ctes)
    with_node.set("recursive", False)
    return tree
