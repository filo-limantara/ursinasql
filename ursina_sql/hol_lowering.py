"""
Plan 43b Phase 1 — Capture-Avoiding Beta-Reduction & Closure Inlining (`ursina_sql/hol_lowering.py`).

Statically compiles Phase 1 Higher-Order Logic constructs into flat first-order SQL / FOL ASTs
right before `fol_lowering.lower_fol_phase2`:
  - Inline `LAMBDA (x, ...) [->] expr` expressions and anonymous `CallableSpec` registration
  - Higher-order `DEFINE FUNCTION` and higher-order `DEFINE PREDICATE` inlining (excluding `RETURNS TABLE`)
  - First-class named `FUNCTION` / `PREDICATE` arguments & pre-applied bare `PREDICATE` combinators
  - Currying, partial application, and `LET`-bound specialized closures
  - Capture-avoiding substitution with hygienic single-underscore alpha-renaming (`_hol_a...`, SEC-2 safe)
  - Bounded recursive `DEFINE FUNCTION` expansion (`MAX_DEPTH K`) with dead-branch literal folding
  - Autograd-preserving `Optimized Tensor` (`p.*`) reference preservation through nested closures
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from sqlglot import exp

from .fol_types import CallableRegistry, CallableSpec, TruthType, truth_from_type_ast
from .hol_types import (
    ArrowType,
    BaseHolType,
    HolType,
    HolTypeEnv,
    _check_hol01_types,
    _extract_bare_ident_name,
    _node_name,
    _param_name,
    _unwrap_parens,
    parse_ast_hol_type,
)
from .shape_inference import UrsinasCompilerError, get_node_span
from .ursinasqlv2 import (
    ConfigBlock,
    DefineDomain,
    DefineFunction,
    DefinePredicate,
    DefineRelation,
    DefineSchema,
    DefineType,
    Equivalent,
    FolProgram,
    ForAllFamily,
    FuzzyAnd,
    FuzzyIS,
    FuzzyIsNot,
    FuzzyOr,
    HolArrowType,
    Iff,
    Implies,
    LambdaCall,
    LambdaExpr,
    LetBinding,
    ThereExistsFamily,
    UrsinaSQL,
    WithFunction,
    XOR,
)

MAX_EXPANDED_AST_NODES = 25000
MAX_HOL_BETA_STEPS = 512

_DECL_TYPES = (
    LetBinding,
    DefineDomain,
    DefineSchema,
    DefineRelation,
    DefinePredicate,
    DefineType,
    DefineFunction,
)

_COMPOUND_WRAP_TYPES = (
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
    Implies,
    Equivalent,
    Iff,
    XOR,
    FuzzyAnd,
    FuzzyOr,
    FuzzyIS,
    FuzzyIsNot,
)

_BINARY_OP_PRECEDENCE_PARENTS = (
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
    exp.EQ,
    exp.NEQ,
    exp.LT,
    exp.LTE,
    exp.GT,
    exp.GTE,
    exp.Dot,
    exp.Bracket,
    exp.Cast,
    Implies,
    Equivalent,
    Iff,
    XOR,
    FuzzyAnd,
    FuzzyOr,
)

__all__ = [
    "MAX_HOL_BETA_STEPS",
    "allocate_hol_cte_name",
    "lower_hol",
    "lower_hol_with_metadata",
]


@dataclass(frozen=True)
class _HolCallableDecl:
    name: str
    kind: str  # "DEFINE_FUNCTION" | "HO_PREDICATE"
    param_names: Tuple[str, ...]
    param_hol_types: Tuple[HolType, ...]
    body: exp.Expression
    max_depth: Optional[int]
    is_bool_return: bool


@dataclass(frozen=True)
class _HolTableFnDecl:
    name: str
    param_names: Tuple[str, ...]
    param_hol_types: Tuple[HolType, ...]
    body: exp.Expression
    max_depth: Optional[int]
    decl_node: DefineFunction


def allocate_hol_cte_name(prefix: str, used_names: Set[str]) -> str:
    """Allocate a collision-free single-underscore CTE name (`_hol_<prefix>_<idx>`, SEC-2 safe)."""
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", (prefix or "cte").strip().lower()).strip("_") or "cte"
    idx = 0
    while True:
        cand = f"_hol_{clean}_{idx}"
        if cand.lower() not in used_names:
            used_names.add(cand.lower())
            return cand
        idx += 1


def _safe_span(node: Optional[exp.Expression]) -> Tuple[int, int, int]:
    if node is None:
        return (1, 1, 1)
    try:
        return get_node_span(node)
    except Exception:
        return (1, 1, 1)


def _count_ast_nodes(node: Optional[exp.Expression]) -> int:
    if node is None or not isinstance(node, exp.Expression):
        return 0
    return sum(1 for _ in node.walk())


def _is_inside_param_decl(node: exp.Expression) -> bool:
    p = node.parent
    while p is not None:
        if type(p).__name__ in ("ParameterDecl", "WithParameters"):
            return True
        p = p.parent
    return False


def _has_hol_or_let_constructs(ast_root: exp.Expression) -> bool:
    for node in ast_root.walk():
        if isinstance(
            node,
            (
                DefineType,
                DefineFunction,
                LambdaExpr,
                LambdaCall,
                HolArrowType,
                LetBinding,
                ForAllFamily,
                ThereExistsFamily,
            ),
        ):
            return True
    return False


def _parse_optional_max_depth(md_node: Optional[exp.Expression]) -> Optional[int]:
    if md_node is None:
        return None
    if isinstance(md_node, exp.Literal) and md_node.is_number and not md_node.args.get("is_string"):
        try:
            fval = float(md_node.this)
            ival = int(fval)
            if fval == ival:
                return ival
        except (TypeError, ValueError):
            pass
    return None


def _unwrap_trivial_scalar_select(body: Optional[exp.Expression]) -> Optional[exp.Expression]:
    """Unwrap `SELECT <expr>` (no FROM/JOIN/WHERE/GROUP) inside scalar DEFINE FUNCTION / PREDICATE bodies."""
    cur = body
    while isinstance(cur, (exp.Paren, exp.Subquery)):
        cur = cur.this
    if isinstance(cur, exp.Select):
        has_from = (cur.args.get("from_") or cur.args.get("from")) is not None
        if (
            not has_from
            and not cur.args.get("joins")
            and cur.args.get("where") is None
            and cur.args.get("group") is None
            and cur.args.get("having") is None
            and len(cur.expressions or []) == 1
        ):
            sole = cur.expressions[0]
            if isinstance(sole, exp.Alias):
                return sole.this
            return sole
    return body


def _is_table_returning_define_function(
    decl: DefineFunction, env: HolTypeEnv, local_tvs: Set[str]
) -> bool:
    ret_ast = decl.args.get("returns")
    if ret_ast is None:
        return False
    resolved = env.resolve(parse_ast_hol_type(ret_ast, local_tvs))
    return isinstance(resolved, BaseHolType) and resolved.name.upper() in ("TABLE", "TEMPORARY TABLE")


def _is_higher_order_predicate(
    decl: DefinePredicate, env: HolTypeEnv, local_tvs: Set[str]
) -> bool:
    for p in decl.args.get("params") or []:
        if isinstance(p, exp.ColumnDef) and p.args.get("kind") is not None:
            resolved = env.resolve(parse_ast_hol_type(p.args.get("kind"), local_tvs))
            if isinstance(resolved, ArrowType):
                return True
    return False


def _free_vars(node: Optional[exp.Expression]) -> Set[str]:
    """Collect free unqualified variable/callable names inside `node`, respecting lambda/family binders."""
    if node is None or not isinstance(node, exp.Expression):
        return set()
    if isinstance(node, LambdaExpr):
        bound = {_param_name(p) for p in (node.args.get("params") or []) if _param_name(p)}
        return _free_vars(node.this) - bound
    if isinstance(node, (ForAllFamily, ThereExistsFamily)):
        fvs: Set[str] = set()
        for m in node.args.get("family") or []:
            fvs |= _free_vars(m)
        b = _node_name(node.args.get("binder")).lower()
        body_fvs = _free_vars(node.this)
        if b:
            body_fvs.discard(b)
        return fvs | body_fvs

    fvs: Set[str] = set()
    if isinstance(node, exp.Anonymous) and not isinstance(node.parent, exp.Table):
        fn = str(node.this).strip().lower()
        if fn:
            fvs.add(fn)
    elif isinstance(node, exp.Column):
        if node.args.get("table") is None and node.args.get("db") is None:
            cname = (node.name or "").strip().lower()
            if cname and not _is_inside_param_decl(node):
                fvs.add(cname)
        return fvs

    for k, arg_val in node.args.items():
        if k == "alias" and isinstance(node, exp.Alias):
            continue
        if isinstance(arg_val, list):
            for ch in arg_val:
                if isinstance(ch, exp.Expression):
                    fvs |= _free_vars(ch)
        elif isinstance(arg_val, exp.Expression):
            fvs |= _free_vars(arg_val)
    return fvs


def _fresh_alpha_name(base: str, forbidden: Set[str], counter: List[int]) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "_", base).strip("_") or "v"
    while True:
        cand = f"_hol_a{counter[0]}_{clean}"
        counter[0] += 1
        if cand.lower() not in forbidden:
            forbidden.add(cand.lower())
            return cand


def _rename_param_in_param_node(p: Any, new_name: str) -> Any:
    new_id = exp.Identifier(this=new_name, quoted=False)
    if isinstance(p, exp.ColumnDef):
        p_copy = p.copy()
        p_copy.set("this", new_id)
        return p_copy
    return new_id


def _subst_capture_avoiding(
    node: Optional[exp.Expression],
    param_map: Dict[str, exp.Expression],
    forbidden: Set[str],
    alpha_counter: List[int],
    budget: List[int],
    query_str: str,
) -> Optional[exp.Expression]:
    """Simultaneous capture-avoiding substitution with hygienic single-underscore alpha-renaming."""
    if node is None or not isinstance(node, exp.Expression) or not param_map:
        return node

    def _xform(cur: exp.Expression, active_map: Dict[str, exp.Expression]) -> exp.Expression:
        if not active_map:
            return cur

        if isinstance(cur, LambdaExpr):
            lam_params = list(cur.args.get("params") or [])
            lam_pnames = [_param_name(p) for p in lam_params if _param_name(p)]
            lam_pset = set(lam_pnames)
            inner_map = {k: v for k, v in active_map.items() if k not in lam_pset}
            if not inner_map:
                return cur

            fv_repl: Set[str] = set()
            for v in inner_map.values():
                fv_repl |= _free_vars(v)

            lam_copy = cur.copy()
            collisions = [p for p in lam_pnames if p in fv_repl]
            if collisions:
                alpha_map: Dict[str, exp.Expression] = {}
                new_params: List[Any] = []
                body_fv = _free_vars(lam_copy.this)
                local_forbid = forbidden | fv_repl | body_fv | lam_pset
                for p in lam_params:
                    pn = _param_name(p)
                    if pn in collisions:
                        fresh = _fresh_alpha_name(pn, local_forbid, alpha_counter)
                        alpha_map[pn] = exp.Column(this=exp.Identifier(this=fresh, quoted=False))
                        new_params.append(_rename_param_in_param_node(p, fresh))
                    else:
                        new_params.append(p.copy() if isinstance(p, exp.Expression) else p)
                lam_copy.set("params", new_params)
                renamed_body = _subst_capture_avoiding(
                    lam_copy.this, alpha_map, local_forbid, alpha_counter, budget, query_str
                )
                lam_copy.set("this", renamed_body)

            new_body = _subst_capture_avoiding(
                lam_copy.this, inner_map, forbidden, alpha_counter, budget, query_str
            )
            lam_copy.set("this", new_body)
            return lam_copy

        if isinstance(cur, (ForAllFamily, ThereExistsFamily)):
            binder_name = _node_name(cur.args.get("binder"))
            binder_low = binder_name.lower()
            cloned = cur.copy()
            new_fam = [
                _xform(m, active_map) if isinstance(m, exp.Expression) else m
                for m in (cloned.args.get("family") or [])
            ]
            cloned.set("family", new_fam)
            inner_map = {k: v for k, v in active_map.items() if k != binder_low}
            if inner_map and isinstance(cloned.this, exp.Expression):
                fv_repl: Set[str] = set()
                for v in inner_map.values():
                    fv_repl |= _free_vars(v)
                if binder_low and binder_low in fv_repl:
                    local_forbid = forbidden | fv_repl | _free_vars(cloned.this)
                    fresh = _fresh_alpha_name(binder_low, local_forbid, alpha_counter)
                    cloned.set("binder", exp.Identifier(this=fresh, quoted=False))
                    alpha_map = {binder_low: exp.Column(this=exp.Identifier(this=fresh, quoted=False))}
                    renamed = _subst_capture_avoiding(
                        cloned.this, alpha_map, local_forbid, alpha_counter, budget, query_str
                    )
                    cloned.set("this", renamed)
                cloned.set(
                    "this",
                    _subst_capture_avoiding(
                        cloned.this, inner_map, forbidden, alpha_counter, budget, query_str
                    ),
                )
            return cloned

        if isinstance(cur, exp.Column):
            if _is_inside_param_decl(cur):
                return cur
            if cur.args.get("table") is None and cur.args.get("db") is None:
                cname = (cur.name or "").strip().lower()
                if cname in active_map:
                    rep = active_map[cname].copy()
                    budget[0] += _count_ast_nodes(rep)
                    if budget[0] > MAX_EXPANDED_AST_NODES:
                        l, s, e = _safe_span(cur)
                        raise UrsinasCompilerError(
                            f"HOL expansion exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
                            query_str,
                            l,
                            s,
                            e,
                        )
                    if isinstance(rep, _COMPOUND_WRAP_TYPES) and isinstance(
                        cur.parent, _BINARY_OP_PRECEDENCE_PARENTS
                    ):
                        return exp.Paren(this=rep)
                    return rep
            return cur

        if isinstance(cur, exp.Anonymous) and not isinstance(cur.parent, exp.Table):
            fn_low = str(cur.this).strip().lower()
            new_args = [
                _xform(a, active_map) if isinstance(a, exp.Expression) else a
                for a in (cur.expressions or [])
            ]
            if fn_low in active_map:
                rep = active_map[fn_low].copy()
                budget[0] += _count_ast_nodes(rep)
                if budget[0] > MAX_EXPANDED_AST_NODES:
                    l, s, e = _safe_span(cur)
                    raise UrsinasCompilerError(
                        f"HOL expansion exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
                        query_str,
                        l,
                        s,
                        e,
                    )
                bare_target = _extract_bare_ident_name(rep)
                if bare_target:
                    orig_id = _node_name(_unwrap_parens(rep))
                    return exp.Anonymous(this=orig_id or bare_target, expressions=new_args)
                return LambdaCall(this=rep, expressions=new_args if new_args else None)
            cloned = cur.copy()
            cloned.set("expressions", new_args)
            return cloned

        if type(cur).__name__ in ("ParameterDecl", "WithParameters"):
            return cur

        cloned = cur.copy()
        for k, arg_val in list(cloned.args.items()):
            if k == "alias" and isinstance(cloned, exp.Alias):
                continue
            if k == "this" and isinstance(cloned, exp.Table):
                continue
            if isinstance(arg_val, list):
                cloned.set(
                    k,
                    [_xform(ch, active_map) if isinstance(ch, exp.Expression) else ch for ch in arg_val],
                )
            elif isinstance(arg_val, exp.Expression):
                cloned.set(k, _xform(arg_val, active_map))
        return cloned

    return _xform(node, param_map)


def _literal_num(node: Optional[exp.Expression]) -> Optional[Union[int, float]]:
    cur = _unwrap_parens(node)
    sign = 1
    while isinstance(cur, exp.Neg):
        sign = -sign
        cur = _unwrap_parens(cur.this)
    if isinstance(cur, exp.Literal) and cur.is_number and not cur.args.get("is_string"):
        try:
            raw = str(cur.this).strip()
            val: Union[int, float] = float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
            return sign * val
        except (TypeError, ValueError):
            return None
    return None


def _num_to_ast(val: Union[int, float]) -> exp.Expression:
    if isinstance(val, int) and val < 0:
        return exp.Neg(this=exp.Literal.number(str(-val)))
    if isinstance(val, float) and val < 0:
        return exp.Neg(this=exp.Literal.number(str(-val)))
    return exp.Literal.number(str(val))


def _fold_literals_prune_branches(node: Optional[exp.Expression]) -> Optional[exp.Expression]:
    """Fold literal arithmetic / comparisons and prune literal CASE/IF dead branches before recursion."""
    if node is None or not isinstance(node, exp.Expression):
        return node

    def _fold(cur: Optional[exp.Expression]) -> Optional[exp.Expression]:
        if cur is None or not isinstance(cur, exp.Expression):
            return cur

        if isinstance(cur, exp.Paren):
            inner = _fold(cur.this)
            if isinstance(inner, (exp.Literal, exp.Boolean, exp.Neg)):
                return inner
            if inner is not cur.this:
                c = cur.copy()
                c.set("this", inner)
                return c
            return cur

        # Prune CASE branches lazily as soon as WHEN condition evaluates to literal Boolean
        if isinstance(cur, exp.Case):
            new_ifs: List[exp.If] = []
            for br in cur.args.get("ifs") or []:
                if not isinstance(br, exp.If):
                    continue
                cond = _fold(br.this)
                if isinstance(cond, exp.Boolean):
                    if bool(cond.this):
                        return _fold(br.args.get("true"))
                    continue
                br_copy = br.copy()
                br_copy.set("this", cond)
                br_copy.set("true", _fold(br_copy.args.get("true")))
                new_ifs.append(br_copy)
            default_b = _fold(cur.args.get("default"))
            if not new_ifs:
                return default_b if default_b is not None else exp.Null()
            c = cur.copy()
            c.set("ifs", new_ifs)
            c.set("default", default_b)
            return c

        if isinstance(cur, exp.If):
            cond = _fold(cur.this)
            if isinstance(cond, exp.Boolean):
                if bool(cond.this):
                    return _fold(cur.args.get("true"))
                f_br = cur.args.get("false")
                return _fold(f_br) if f_br is not None else exp.Null()
            c = cur.copy()
            c.set("this", cond)
            c.set("true", _fold(cur.args.get("true")))
            if cur.args.get("false") is not None:
                c.set("false", _fold(cur.args.get("false")))
            return c

        # Recursively fold children on all other nodes
        cloned = cur.copy()
        for k, arg_val in list(cloned.args.items()):
            if isinstance(arg_val, list):
                cloned.set(k, [_fold(ch) if isinstance(ch, exp.Expression) else ch for ch in arg_val])
            elif isinstance(arg_val, exp.Expression):
                cloned.set(k, _fold(arg_val))

        if isinstance(cloned, (exp.Add, exp.Sub, exp.Mul)):
            ln = _literal_num(cloned.left)
            rn = _literal_num(cloned.right)
            if ln is not None and rn is not None:
                if isinstance(cloned, exp.Add):
                    return _num_to_ast(ln + rn)
                if isinstance(cloned, exp.Sub):
                    return _num_to_ast(ln - rn)
                return _num_to_ast(ln * rn)

        if isinstance(cloned, (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)):
            ln = _literal_num(cloned.left)
            rn = _literal_num(cloned.right)
            if ln is not None and rn is not None:
                if isinstance(cloned, exp.EQ):
                    return exp.Boolean(this=(ln == rn))
                if isinstance(cloned, exp.NEQ):
                    return exp.Boolean(this=(ln != rn))
                if isinstance(cloned, exp.LT):
                    return exp.Boolean(this=(ln < rn))
                if isinstance(cloned, exp.LTE):
                    return exp.Boolean(this=(ln <= rn))
                if isinstance(cloned, exp.GT):
                    return exp.Boolean(this=(ln > rn))
                return exp.Boolean(this=(ln >= rn))

        if isinstance(cloned, exp.Not) and isinstance(cloned.this, exp.Boolean):
            return exp.Boolean(this=not bool(cloned.this.this))
        if isinstance(cloned, exp.And) and isinstance(cloned.left, exp.Boolean) and isinstance(cloned.right, exp.Boolean):
            return exp.Boolean(this=(bool(cloned.left.this) and bool(cloned.right.this)))
        if isinstance(cloned, exp.Or) and isinstance(cloned.left, exp.Boolean) and isinstance(cloned.right, exp.Boolean):
            return exp.Boolean(this=(bool(cloned.left.this) or bool(cloned.right.this)))

        return cloned

    return _fold(node)


def _extract_model_mode(tree: exp.Expression) -> str:
    if not isinstance(tree, ConfigBlock):
        return ""
    for prop in tree.expressions or []:
        if type(prop).__name__ != "ConfigProperty":
            continue
        k = _node_name(prop.this).lower()
        if k == "model_mode":
            val_n = prop.expression
            raw = str(val_n.this) if isinstance(val_n, exp.Literal) else _node_name(val_n)
            return raw.strip().strip("'\"").lower()
    return ""


def _rebind_table_param_in_ast(
    node: Optional[exp.Expression],
    param_table_map: Dict[str, str],
) -> Optional[exp.Expression]:
    """Rebind formal `TABLE` parameter references (`FROM R`, `JOIN R r2`, `FOR ALL (Dom ctx : ...)`) to concrete CTEs/tables."""
    if node is None or not isinstance(node, exp.Expression) or not param_table_map:
        return node

    cloned = node.copy()
    unaliased_keys: Set[str] = set()
    explicit_aliases: Set[str] = set()

    for tbl in cloned.find_all(exp.Table):
        if isinstance(tbl.this, exp.Anonymous):
            continue
        tkey = (tbl.name or "").strip().lower()
        alias_node = tbl.args.get("alias")
        if alias_node is not None and alias_node.this is not None:
            alias_s = _node_name(alias_node.this).lower()
            explicit_aliases.add(alias_s)
        if tkey in param_table_map:
            new_tbl = param_table_map[tkey]
            tbl.set("this", exp.Identifier(this=new_tbl, quoted=False))
            if alias_node is None:
                unaliased_keys.add(tkey)

    for tkey in unaliased_keys:
        if tkey in explicit_aliases:
            continue
        new_tbl = param_table_map[tkey]
        for col in cloned.find_all(exp.Column):
            t_ref = col.args.get("table")
            if t_ref is not None and _node_name(t_ref).lower() == tkey:
                col.set("table", exp.Identifier(this=new_tbl, quoted=False))

    return cloned


def _compact_crisp_single_table_where(
    sel_node: exp.Expression,
    cte_prefix: str,
    used_names: Set[str],
    emitted_ctes: List[exp.CTE],
    budget: List[int],
    query_str: str,
) -> exp.Expression:
    """Compact crisp single-table `WHERE` inside an emitted CTE using `FOL_FILTER_DOMAIN` so no phantom rows leak."""
    if not isinstance(sel_node, exp.Select):
        return sel_node
    if (
        type(sel_node.args.get("where")) is not exp.Where
        or sel_node.args.get("joins")
        or sel_node.args.get("group")
    ):
        return sel_node
    d_from = sel_node.args.get("from_") or sel_node.args.get("from")
    if d_from is None or not isinstance(d_from.this, exp.Table) or isinstance(d_from.this.this, exp.Anonymous):
        return sel_node

    src_tbl = d_from.this.copy()
    orig_alias = src_tbl.alias or src_tbl.name
    flt_name = allocate_hol_cte_name(f"flt_{cte_prefix}", used_names)
    flt_call = exp.Anonymous(
        this="FOL_FILTER_DOMAIN",
        expressions=[
            exp.Column(this=exp.Star(), table=exp.Identifier(this=orig_alias, quoted=False)),
            sel_node.args.get("where").this.copy(),
        ],
    )
    flt_sel = exp.Select(expressions=[flt_call], from_=exp.From(this=src_tbl))
    emitted_ctes.append(
        exp.CTE(this=flt_sel, alias=exp.TableAlias(this=exp.Identifier(this=flt_name, quoted=False)))
    )
    budget[0] += _count_ast_nodes(emitted_ctes[-1])
    if budget[0] > MAX_EXPANDED_AST_NODES:
        l, s, e = _safe_span(sel_node)
        raise UrsinasCompilerError(
            f"HOL expansion exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
            query_str,
            l,
            s,
            e,
        )
    out_sel = sel_node.copy()
    out_sel.set(
        "from_",
        exp.From(
            this=exp.Table(
                this=exp.Identifier(this=flt_name, quoted=False),
                alias=exp.TableAlias(this=exp.Identifier(this=orig_alias, quoted=False)),
            )
        ),
    )
    out_sel.set("where", None)
    return out_sel


def lower_hol_with_metadata(
    ast_root: Optional[exp.Expression],
    query_str: str = "",
) -> Tuple[Optional[exp.Expression], CallableRegistry]:
    """
    Lower Phase 1 HOL constructs (`LAMBDA`, higher-order `DEFINE FUNCTION`/`DEFINE PREDICATE`,
    curried calls, and `LET`-bound closures) via capture-avoiding beta-reduction.

    Returns `(lowered_ast, anon_callable_registry)`.
    """
    anon_registry = CallableRegistry()
    if ast_root is None or not isinstance(ast_root, exp.Expression):
        return ast_root, anon_registry

    if not _has_hol_or_let_constructs(ast_root):
        return ast_root, anon_registry

    tree = ast_root.copy()
    env = _check_hol01_types(tree, query_str=query_str)
    tv_set = set(env.type_vars)

    inner_root = tree.args.get("query") if isinstance(tree, ConfigBlock) else tree
    preamble_decls: List[exp.Expression] = []
    if isinstance(inner_root, FolProgram):
        preamble_decls = list(inner_root.args.get("expressions") or [])
        actual_query = inner_root.args.get("query")
        if actual_query is None:
            return tree, anon_registry
    else:
        actual_query = inner_root

    if not isinstance(actual_query, (exp.Select, exp.Union)):
        return tree, anon_registry

    with_node = actual_query.args.get("with_") or actual_query.args.get("with")
    with_params = list(with_node.args.get("params") or []) if with_node is not None else []

    all_decl_sources: List[Tuple[str, exp.Expression]] = []
    for d in preamble_decls:
        all_decl_sources.append(("preamble", d))
    for item in with_params:
        if isinstance(item, _DECL_TYPES):
            all_decl_sources.append(("with", item))

    # Build symbol catalogs and classify HOL-reducible vs FO-preserved declarations
    hol_callables: Dict[str, _HolCallableDecl] = {}
    table_functions: Dict[str, _HolTableFnDecl] = {}
    fo_predicates: Set[str] = set()
    with_macros: Set[str] = set()
    let_closures: Dict[str, exp.Expression] = {}

    is_train_soft = _extract_model_mode(tree) in ("train", "compile")

    for item in with_params:
        if isinstance(item, WithFunction) and item.this is not None:
            with_macros.add(_node_name(item.this).lower())

    forbidden_names: Set[str] = set(tv_set)
    used_cte_names: Set[str] = set()
    for cte in (with_node.expressions or []) if with_node is not None else []:
        if isinstance(cte, exp.CTE) and cte.alias:
            used_cte_names.add(cte.alias.strip().lower())
    for col in tree.find_all(exp.Column):
        if col.name:
            forbidden_names.add(col.name.strip().lower())
    for tbl in tree.find_all(exp.Table):
        if tbl.name:
            forbidden_names.add(tbl.name.strip().lower())
            used_cte_names.add(tbl.name.strip().lower())
    for _, d in all_decl_sources:
        dn = _node_name(getattr(d, "this", None)).lower()
        if dn:
            forbidden_names.add(dn)
            used_cte_names.add(dn)

    alpha_counter = [0]
    anon_counter = [0]
    step_counter = [0]
    budget = [_count_ast_nodes(tree)]
    emitted_table_ctes: List[exp.CTE] = []
    table_cte_memo: Dict[Tuple[str, str], str] = {}
    materializing_stack: Set[str] = set()

    def _register_anon_lambda(lam: LambdaExpr, raw_body: exp.Expression) -> None:
        idx = anon_counter[0]
        anon_counter[0] += 1
        params_t = tuple(
            (
                _param_name(p) or f"p{i}",
                p.args["kind"].sql(dialect=UrsinaSQL) if isinstance(p, exp.ColumnDef) and p.args.get("kind") else "ANY",
            )
            for i, p in enumerate(lam.args.get("params") or [])
        )
        anon_registry.register(
            CallableSpec(
                name=f"_hol_lam_{idx}",
                kind="FUNCTION",
                params=params_t,
                return_type=TruthType.UNKNOWN,
                body_ast=raw_body,
                is_learnable=CallableRegistry.is_learnable_body(raw_body),
            )
        )

    def _is_table_param_hol(phol: HolType) -> bool:
        return isinstance(phol, BaseHolType) and phol.name.upper() in ("TABLE", "TEMPORARY TABLE")

    def _materialize_table_arg(
        arg_expr: Optional[exp.Expression],
        call_stack: Tuple[str, ...],
        shadowed: Set[str],
    ) -> str:
        cur = _unwrap_parens(arg_expr)
        if isinstance(cur, exp.Subquery):
            cur = cur.this
        if isinstance(cur, (exp.Select, exp.Union)):
            sub_body = cur.copy()
            sub_body = _rewrite_table_ho_calls(sub_body, call_stack=call_stack, shadowed=shadowed)
            sub_body = _beta_reduce(sub_body, call_stack, shadowed)
            if isinstance(sub_body, exp.Select) and not is_train_soft:
                sub_body = _compact_crisp_single_table_where(
                    sub_body, "sub", used_cte_names, emitted_table_ctes, budget, query_str
                )
            sub_sql = sub_body.sql(dialect=UrsinaSQL)
            memo_k = ("__subquery__", sub_sql)
            if memo_k in table_cte_memo:
                return table_cte_memo[memo_k]
            cte_name = allocate_hol_cte_name("tbl_sub", used_cte_names)
            table_cte_memo[memo_k] = cte_name
            for join_node in sub_body.find_all(exp.Join):
                join_node.set("fol_exact_m2m", True)
            emitted_table_ctes.append(
                exp.CTE(this=sub_body, alias=exp.TableAlias(this=exp.Identifier(this=cte_name, quoted=False)))
            )
            budget[0] += _count_ast_nodes(emitted_table_ctes[-1])
            if budget[0] > MAX_EXPANDED_AST_NODES:
                l, s, e = _safe_span(cur)
                raise UrsinasCompilerError(
                    f"HOL expansion exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
                    query_str,
                    l,
                    s,
                    e,
                )
            return cte_name
        if isinstance(cur, exp.Anonymous):
            fn_k = str(cur.this).strip().lower()
            if fn_k in table_functions:
                return _materialize_table_fn(fn_k, list(cur.expressions or []), cur, call_stack, shadowed)
        if isinstance(cur, exp.Table) and not isinstance(cur.this, exp.Anonymous):
            return (cur.name or "").strip() or "UNKNOWN_TABLE"
        bare = _extract_bare_ident_name(cur)
        if bare:
            return _node_name(cur)
        l, s, e = _safe_span(arg_expr if isinstance(arg_expr, exp.Expression) else None)
        raise UrsinasCompilerError(
            "HOL Phase 2: Invalid TABLE argument; expected table/relation name, subquery (SELECT ...), or table-returning function call.",
            query_str,
            l,
            s,
            e,
        )

    def _materialize_table_fn(
        fn_low: str,
        raw_args: List[Optional[exp.Expression]],
        call_node: Optional[exp.Expression],
        call_stack: Tuple[str, ...] = (),
        shadowed: Optional[Set[str]] = None,
    ) -> str:
        tdecl = table_functions[fn_low]
        active_shadow = shadowed or set()
        step_counter[0] += 1
        if step_counter[0] > MAX_HOL_BETA_STEPS:
            l, s, e = _safe_span(call_node)
            raise UrsinasCompilerError(
                f"HOL beta-reduction exceeded MAX_HOL_BETA_STEPS ({MAX_HOL_BETA_STEPS}).",
                query_str,
                l,
                s,
                e,
            )

        table_param_map: Dict[str, str] = {}
        scalar_param_map: Dict[str, exp.Expression] = {}
        arg_sig_parts: List[str] = []

        for pname, phol, raw_arg in zip(tdecl.param_names, tdecl.param_hol_types, raw_args):
            if _is_table_param_hol(phol):
                concrete_tbl = _materialize_table_arg(raw_arg, call_stack, active_shadow)
                table_param_map[pname] = concrete_tbl
                arg_sig_parts.append(f"{pname}=@{concrete_tbl.lower()}")
            else:
                red_arg = _beta_reduce(raw_arg, call_stack, active_shadow)
                bare = _extract_bare_ident_name(red_arg)
                if bare and bare not in active_shadow and bare in let_closures:
                    red_arg = let_closures[bare].copy()
                if red_arg is not None:
                    scalar_param_map[pname] = red_arg
                    arg_sig_parts.append(f"{pname}={red_arg.sql(dialect=UrsinaSQL)}")

        memo_k = (fn_low, "|".join(arg_sig_parts))
        if memo_k in table_cte_memo:
            return table_cte_memo[memo_k]

        body_raw = tdecl.body.copy()
        if isinstance(body_raw, (exp.Subquery, exp.Paren)):
            body_raw = _unwrap_parens(body_raw)
            if isinstance(body_raw, exp.Subquery):
                body_raw = body_raw.this
        body_clone = _rebind_table_param_in_ast(body_raw, table_param_map)
        body_clone = _subst_capture_avoiding(
            body_clone, scalar_param_map, forbidden_names, alpha_counter, budget, query_str
        )
        body_clone = _beta_reduce(body_clone, call_stack + (fn_low,), active_shadow)
        if fn_low not in materializing_stack:
            materializing_stack.add(fn_low)
            body_clone = _rewrite_table_ho_calls(
                body_clone, skip_fn=fn_low, call_stack=call_stack + (fn_low,), shadowed=active_shadow
            )
            materializing_stack.remove(fn_low)

        cte_name = allocate_hol_cte_name(f"tbl_{fn_low}", used_cte_names)
        table_cte_memo[memo_k] = cte_name

        before_len = len(emitted_table_ctes)
        if isinstance(body_clone, exp.Union) and tdecl.max_depth is not None:
            from .fol_lowering import _unroll_recursive_relation_ctes

            emitted_table_ctes.extend(
                _unroll_recursive_relation_ctes(
                    tdecl.name,
                    cte_name,
                    body_clone,
                    tdecl.max_depth,
                    used_cte_names,
                    budget,
                    query_str,
                    tdecl.decl_node,
                )
            )
        else:
            if isinstance(body_clone, exp.Select) and not is_train_soft:
                body_clone = _compact_crisp_single_table_where(
                    body_clone, fn_low, used_cte_names, emitted_table_ctes, budget, query_str
                )
            emitted_table_ctes.append(
                exp.CTE(this=body_clone, alias=exp.TableAlias(this=exp.Identifier(this=cte_name, quoted=False)))
            )

        for new_cte in emitted_table_ctes[before_len:]:
            if isinstance(new_cte, exp.CTE) and new_cte.this is not None:
                for join_node in new_cte.this.find_all(exp.Join):
                    join_node.set("fol_exact_m2m", True)

        budget[0] += _count_ast_nodes(emitted_table_ctes[-1])
        if budget[0] > MAX_EXPANDED_AST_NODES:
            l, s, e = _safe_span(call_node)
            raise UrsinasCompilerError(
                f"HOL table function '{tdecl.name}' exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
                query_str,
                l,
                s,
                e,
            )
        return cte_name

    def _rewrite_table_ho_calls(
        node: Optional[exp.Expression],
        skip_fn: Optional[str] = None,
        call_stack: Tuple[str, ...] = (),
        shadowed: Optional[Set[str]] = None,
    ) -> Optional[exp.Expression]:
        if node is None or not isinstance(node, exp.Expression) or not table_functions:
            return node
        active_shadow = shadowed or set()

        def _xform(cur: exp.Expression) -> exp.Expression:
            if isinstance(cur, exp.Table) and isinstance(cur.this, exp.Anonymous):
                fn_k = str(cur.this.this).strip().lower()
                if fn_k in table_functions and fn_k != skip_fn:
                    cte_name = _materialize_table_fn(
                        fn_k, list(cur.this.expressions or []), cur, call_stack, active_shadow
                    )
                    cur_copy = cur.copy()
                    cur_copy.set("this", exp.Identifier(this=cte_name, quoted=False))
                    if cur_copy.args.get("alias") is None:
                        cur_copy.set("alias", exp.TableAlias(this=exp.Identifier(this=str(cur.this.this), quoted=False)))
                    return cur_copy
            return cur

        return node.transform(_xform)

    def _beta_reduce(
        node: Optional[exp.Expression],
        call_stack: Tuple[str, ...] = (),
        shadowed: Optional[Set[str]] = None,
    ) -> Optional[exp.Expression]:
        if node is None or not isinstance(node, exp.Expression):
            return node
        active_shadow = shadowed or set()

        def _check_budget_and_steps(anchor: exp.Expression) -> None:
            if step_counter[0] > MAX_HOL_BETA_STEPS:
                l, s, e = _safe_span(anchor)
                raise UrsinasCompilerError(
                    f"HOL beta-reduction exceeded MAX_HOL_BETA_STEPS ({MAX_HOL_BETA_STEPS}).",
                    query_str,
                    l,
                    s,
                    e,
                )
            if budget[0] > MAX_EXPANDED_AST_NODES:
                l, s, e = _safe_span(anchor)
                raise UrsinasCompilerError(
                    f"HOL expansion exceeded MAX_EXPANDED_AST_NODES budget ({MAX_EXPANDED_AST_NODES}).",
                    query_str,
                    l,
                    s,
                    e,
                )

        def _resolve_closure_arg(arg_node: Optional[exp.Expression]) -> Optional[exp.Expression]:
            if arg_node is None or not isinstance(arg_node, exp.Expression):
                return arg_node
            bare = _extract_bare_ident_name(arg_node)
            if bare and bare not in active_shadow and bare in let_closures:
                return let_closures[bare].copy()
            return arg_node

        def _wrap_if_compound(expr_node: exp.Expression, parent_node: Optional[exp.Expression]) -> exp.Expression:
            if isinstance(expr_node, _COMPOUND_WRAP_TYPES) and isinstance(
                parent_node, _BINARY_OP_PRECEDENCE_PARENTS
            ):
                return exp.Paren(this=expr_node)
            return expr_node

        if isinstance(node, LambdaExpr):
            lam_params = {_param_name(p) for p in (node.args.get("params") or []) if _param_name(p)}
            lam_copy = node.copy()
            lam_copy.set("this", _beta_reduce(node.this, call_stack, active_shadow | lam_params))
            return lam_copy

        if type(node).__name__ in ("ParameterDecl", "WithParameters"):
            return node

        # Lazy CASE / IF handling to avoid expanding unreachable recursive branches
        if isinstance(node, exp.Case):
            new_ifs: List[exp.If] = []
            for br in node.args.get("ifs") or []:
                if not isinstance(br, exp.If):
                    continue
                red_cond = _fold_literals_prune_branches(_beta_reduce(br.this, call_stack, active_shadow))
                if isinstance(red_cond, exp.Boolean):
                    if bool(red_cond.this):
                        return _beta_reduce(br.args.get("true"), call_stack, active_shadow)
                    continue
                br_copy = br.copy()
                br_copy.set("this", red_cond)
                br_copy.set("true", _beta_reduce(br.args.get("true"), call_stack, active_shadow))
                new_ifs.append(br_copy)
            f_default = node.args.get("default")
            red_default = _beta_reduce(f_default, call_stack, active_shadow) if f_default is not None else None
            if not new_ifs:
                return red_default if red_default is not None else exp.Null()
            c = node.copy()
            c.set("ifs", new_ifs)
            c.set("default", red_default)
            return c

        if isinstance(node, exp.If):
            red_cond = _fold_literals_prune_branches(_beta_reduce(node.this, call_stack, active_shadow))
            if isinstance(red_cond, exp.Boolean):
                if bool(red_cond.this):
                    return _beta_reduce(node.args.get("true"), call_stack, active_shadow)
                f_br = node.args.get("false")
                return _beta_reduce(f_br, call_stack, active_shadow) if f_br is not None else exp.Null()
            c = node.copy()
            c.set("this", red_cond)
            c.set("true", _beta_reduce(node.args.get("true"), call_stack, active_shadow))
            if node.args.get("false") is not None:
                c.set("false", _beta_reduce(node.args.get("false"), call_stack, active_shadow))
            return c

        if isinstance(node, exp.Anonymous) and not isinstance(node.parent, exp.Table):
            fn_low = str(node.this).strip().lower()
            red_args = [
                _resolve_closure_arg(_beta_reduce(a, call_stack, active_shadow))
                for a in (node.expressions or [])
            ]
            if fn_low not in active_shadow:
                if fn_low in let_closures:
                    step_counter[0] += 1
                    _check_budget_and_steps(node)
                    target = _unwrap_parens(let_closures[fn_low].copy())
                    if isinstance(target, LambdaExpr):
                        _register_anon_lambda(target, target.this)
                        pnames = [_param_name(p) for p in (target.args.get("params") or []) if _param_name(p)]
                        pmap = {pn: arg for pn, arg in zip(pnames, red_args)}
                        subbed = _subst_capture_avoiding(
                            target.this, pmap, forbidden_names, alpha_counter, budget, query_str
                        )
                        subbed = _fold_literals_prune_branches(subbed)
                        budget[0] += _count_ast_nodes(subbed)
                        _check_budget_and_steps(node)
                        reduced = _beta_reduce(subbed, call_stack, active_shadow)
                        return _wrap_if_compound(reduced, node.parent) if isinstance(reduced, exp.Expression) else reduced
                    bare_ref = _extract_bare_ident_name(target)
                    if bare_ref:
                        orig_id = _node_name(target)
                        rewritten = exp.Anonymous(this=orig_id or bare_ref, expressions=red_args)
                        rewritten.parent = node.parent
                        return _beta_reduce(rewritten, call_stack, active_shadow)

                if fn_low in hol_callables:
                    decl = hol_callables[fn_low]
                    step_counter[0] += 1
                    _check_budget_and_steps(node)
                    if decl.max_depth is not None and call_stack.count(fn_low) >= decl.max_depth:
                        return exp.Boolean(this=False) if decl.is_bool_return else exp.Literal.number(0)
                    table_pmap: Dict[str, str] = {}
                    pmap: Dict[str, exp.Expression] = {}
                    for pn, phol, arg_expr in zip(decl.param_names, decl.param_hol_types, red_args):
                        if _is_table_param_hol(phol):
                            table_pmap[pn] = _materialize_table_arg(arg_expr, call_stack, active_shadow)
                        else:
                            pmap[pn] = arg_expr
                    raw_body = _unwrap_trivial_scalar_select(decl.body).copy()
                    if table_pmap:
                        raw_body = _rebind_table_param_in_ast(raw_body, table_pmap)
                    subbed = _subst_capture_avoiding(
                        raw_body, pmap, forbidden_names, alpha_counter, budget, query_str
                    )
                    subbed = _fold_literals_prune_branches(subbed)
                    budget[0] += _count_ast_nodes(subbed)
                    _check_budget_and_steps(node)
                    reduced = _beta_reduce(subbed, call_stack + (fn_low,), active_shadow)
                    return _wrap_if_compound(reduced, node.parent) if isinstance(reduced, exp.Expression) else reduced

            cloned = node.copy()
            cloned.set("expressions", red_args)
            return cloned

        if isinstance(node, LambdaCall):
            red_target = _unwrap_parens(_beta_reduce(node.this, call_stack, active_shadow))
            red_args = [
                _resolve_closure_arg(_beta_reduce(a, call_stack, active_shadow))
                for a in (node.expressions or [])
            ]
            bare_target = _extract_bare_ident_name(red_target)
            if bare_target and bare_target not in active_shadow and bare_target in let_closures:
                red_target = _unwrap_parens(let_closures[bare_target].copy())
                bare_target = _extract_bare_ident_name(red_target)

            if isinstance(red_target, LambdaExpr):
                step_counter[0] += 1
                _check_budget_and_steps(node)
                _register_anon_lambda(red_target, red_target.this)
                pnames = [_param_name(p) for p in (red_target.args.get("params") or []) if _param_name(p)]
                pmap = {pn: arg for pn, arg in zip(pnames, red_args)}
                subbed = _subst_capture_avoiding(
                    red_target.this, pmap, forbidden_names, alpha_counter, budget, query_str
                )
                subbed = _fold_literals_prune_branches(subbed)
                budget[0] += _count_ast_nodes(subbed)
                _check_budget_and_steps(node)
                reduced = _beta_reduce(subbed, call_stack, active_shadow)
                return _wrap_if_compound(reduced, node.parent) if isinstance(reduced, exp.Expression) else reduced

            if bare_target and bare_target not in active_shadow and (
                bare_target in hol_callables or bare_target in fo_predicates or bare_target in with_macros
            ):
                orig_id = _node_name(red_target)
                rewritten = exp.Anonymous(this=orig_id or bare_target, expressions=red_args)
                rewritten.parent = node.parent
                return _beta_reduce(rewritten, call_stack, active_shadow)

            cloned = node.copy()
            cloned.set("this", red_target)
            cloned.set("expressions", red_args if red_args else None)
            return cloned

        if isinstance(node, (ForAllFamily, ThereExistsFamily)):
            step_counter[0] += 1
            _check_budget_and_steps(node)
            is_forall_ho = isinstance(node, ForAllFamily)
            binder_low = _node_name(node.args.get("binder")).lower()
            family = list(node.args.get("family") or [])
            body_formula = node.this
            if not family or body_formula is None:
                return exp.Boolean(this=is_forall_ho)

            # Expand inside active shadow excluding any nested re-binding by the family binder itself
            fam_shadow = set(active_shadow)
            if binder_low:
                fam_shadow.discard(binder_low)

            expanded_terms: List[exp.Expression] = []
            for member in family:
                red_m = _resolve_closure_arg(
                    _beta_reduce(member, call_stack, active_shadow) if isinstance(member, exp.Expression) else member
                )
                inst = body_formula.copy()
                if binder_low and isinstance(red_m, exp.Expression):
                    inst = _subst_capture_avoiding(
                        inst,
                        {binder_low: red_m},
                        forbidden_names,
                        alpha_counter,
                        budget,
                        query_str,
                    )
                inst = _beta_reduce(inst, call_stack, fam_shadow)
                budget[0] += _count_ast_nodes(inst)
                _check_budget_and_steps(node)
                if len(family) > 1 and isinstance(inst, _COMPOUND_WRAP_TYPES):
                    inst = exp.Paren(this=inst)
                expanded_terms.append(inst)

            acc = expanded_terms[0]
            for nxt in expanded_terms[1:]:
                acc = exp.And(this=acc, expression=nxt) if is_forall_ho else exp.Or(this=acc, expression=nxt)
            return _wrap_if_compound(acc, node.parent)

        cloned = node.copy()
        for k, arg_val in list(cloned.args.items()):
            if k == "params" and isinstance(cloned, exp.With):
                continue
            if isinstance(arg_val, list):
                cloned.set(
                    k,
                    [_beta_reduce(ch, call_stack, active_shadow) if isinstance(ch, exp.Expression) else ch for ch in arg_val],
                )
            elif isinstance(arg_val, exp.Expression):
                cloned.set(k, _beta_reduce(arg_val, call_stack, active_shadow))
        return _fold_literals_prune_branches(cloned)

    kept_preamble: List[exp.Expression] = []
    kept_with_params: List[exp.Expression] = [
        item for item in with_params if not isinstance(item, _DECL_TYPES)
    ]

    def _emit_kept(origin: str, decl: exp.Expression) -> None:
        if origin == "preamble":
            kept_preamble.append(decl)
        else:
            kept_with_params.append(decl)

    # Pass 1: Pre-register all HOL & FO callable definitions so out-of-order references resolve cleanly
    for _origin, decl in all_decl_sources:
        if isinstance(decl, DefineFunction):
            fname = _node_name(decl.this)
            fkey = fname.lower()
            tparams = {_node_name(tp) for tp in (decl.args.get("type_params") or []) if _node_name(tp)}
            local_tvs = tv_set | tparams
            pnames = tuple(_param_name(p) for p in (decl.args.get("params") or []) if _param_name(p))
            phols = tuple(
                env.resolve(parse_ast_hol_type(p.args.get("kind") if isinstance(p, exp.ColumnDef) else None, local_tvs))
                for p in (decl.args.get("params") or [])
            )
            if _is_table_returning_define_function(decl, env, local_tvs):
                table_functions[fkey] = _HolTableFnDecl(
                    name=fname,
                    param_names=pnames,
                    param_hol_types=phols,
                    body=decl.args.get("expression"),
                    max_depth=_parse_optional_max_depth(decl.args.get("max_depth")),
                    decl_node=decl,
                )
            else:
                ret_hol = env.resolve(parse_ast_hol_type(decl.args.get("returns"), local_tvs))
                is_bool = isinstance(ret_hol, BaseHolType) and ret_hol.name.upper() == "BOOL"
                hol_callables[fkey] = _HolCallableDecl(
                    name=fname,
                    kind="DEFINE_FUNCTION",
                    param_names=pnames,
                    param_hol_types=phols,
                    body=decl.args.get("expression"),
                    max_depth=_parse_optional_max_depth(decl.args.get("max_depth")),
                    is_bool_return=is_bool,
                )
        elif isinstance(decl, DefinePredicate):
            pname = _node_name(decl.this)
            pkey = pname.lower()
            tparams = {_node_name(tp) for tp in (decl.args.get("type_params") or []) if _node_name(tp)}
            local_tvs = tv_set | tparams
            if _is_higher_order_predicate(decl, env, local_tvs):
                pnames = tuple(_param_name(p) for p in (decl.args.get("params") or []) if _param_name(p))
                phols = tuple(
                    env.resolve(parse_ast_hol_type(p.args.get("kind") if isinstance(p, exp.ColumnDef) else None, local_tvs))
                    for p in (decl.args.get("params") or [])
                )
                hol_callables[pkey] = _HolCallableDecl(
                    name=pname,
                    kind="HO_PREDICATE",
                    param_names=pnames,
                    param_hol_types=phols,
                    body=decl.args.get("expression"),
                    max_depth=_parse_optional_max_depth(decl.args.get("max_depth")),
                    is_bool_return=True,
                )
            else:
                fo_predicates.add(pkey)

    # Pass 2: Process LET closures sequentially and reduce remaining kept declarations
    for origin, decl in all_decl_sources:
        if isinstance(decl, DefineType):
            continue

        if isinstance(decl, DefineFunction):
            fkey = _node_name(decl.this).lower()
            if fkey in hol_callables or fkey in table_functions:
                continue
            _emit_kept(origin, decl)
            continue

        if isinstance(decl, DefinePredicate):
            pkey = _node_name(decl.this).lower()
            if pkey in hol_callables:
                continue
            d_copy = decl.copy()
            d_copy.set("expression", _beta_reduce(d_copy.args.get("expression")))
            _emit_kept(origin, d_copy)
            continue

        if isinstance(decl, LetBinding):
            lname = _node_name(decl.this).lower()
            rhs = decl.args.get("expression")
            red_rhs = _unwrap_parens(_beta_reduce(rhs)) if rhs is not None else None
            bare_rhs = _extract_bare_ident_name(red_rhs)
            dtype_ast = decl.args.get("dtype")
            is_callable_let = (
                isinstance(dtype_ast, HolArrowType)
                or isinstance(red_rhs, LambdaExpr)
                or (
                    bare_rhs is not None
                    and (
                        bare_rhs in hol_callables
                        or bare_rhs in fo_predicates
                        or bare_rhs in let_closures
                        or bare_rhs in with_macros
                    )
                )
            )
            if is_callable_let and red_rhs is not None:
                if isinstance(red_rhs, LambdaExpr):
                    _register_anon_lambda(red_rhs, red_rhs.this)
                let_closures[lname] = red_rhs
                continue
            d_copy = decl.copy()
            d_copy.set("expression", red_rhs)
            _emit_kept(origin, d_copy)
            continue

        if isinstance(decl, DefineDomain):
            d_copy = decl.copy()
            if d_copy.args.get("check") is not None:
                d_copy.set("check", _beta_reduce(d_copy.args.get("check")))
            if d_copy.args.get("query") is not None:
                d_copy.set("query", _beta_reduce(d_copy.args.get("query")))
            _emit_kept(origin, d_copy)
            continue

        if isinstance(decl, DefineRelation):
            d_copy = decl.copy()
            d_expr = _rewrite_table_ho_calls(d_copy.args.get("expression"))
            d_copy.set("expression", _beta_reduce(d_expr))
            _emit_kept(origin, d_copy)
            continue

        _emit_kept(origin, decl)

    # Also beta-reduce & lower table HO calls inside kept WithFunction bodies
    final_with_params: List[exp.Expression] = []
    for item in kept_with_params:
        if isinstance(item, WithFunction) and item.args.get("expression") is not None:
            w_copy = item.copy()
            w_copy.set("expression", _beta_reduce(w_copy.args.get("expression")))
            final_with_params.append(w_copy)
        else:
            final_with_params.append(item)

    existing_ctes: List[exp.CTE] = []
    if with_node is not None:
        for cte in with_node.expressions or []:
            if isinstance(cte, exp.CTE) and cte.this is not None:
                c_copy = cte.copy()
                c_expr = _rewrite_table_ho_calls(c_copy.this)
                c_copy.set("this", _beta_reduce(c_expr))
                existing_ctes.append(c_copy)
            else:
                existing_ctes.append(cte)

    # Beta-reduce and rewrite table HO calls on outer actual_query clauses (without re-walking stripped/updated with_)
    for clause_k in list(actual_query.args.keys()):
        if clause_k in ("with_", "with"):
            continue
        val = actual_query.args.get(clause_k)
        if isinstance(val, list):
            actual_query.set(
                clause_k,
                [
                    _beta_reduce(_rewrite_table_ho_calls(v)) if isinstance(v, exp.Expression) else v
                    for v in val
                ],
            )
        elif isinstance(val, exp.Expression):
            actual_query.set(clause_k, _beta_reduce(_rewrite_table_ho_calls(val)))

    # Mark exact many-to-many join semantics on any outer JOIN targeting an emitted _hol_tbl_* CTE
    if emitted_table_ctes:
        hol_cte_names = {
            (c.alias or "").strip().lower()
            for c in emitted_table_ctes
            if isinstance(c, exp.CTE) and c.alias
        }
        for scope_node in [*existing_ctes, actual_query]:
            if isinstance(scope_node, exp.Expression):
                for join_node in scope_node.find_all(exp.Join):
                    rhs_tbl = join_node.this
                    if isinstance(rhs_tbl, exp.Table) and (rhs_tbl.name or "").strip().lower() in hol_cte_names:
                        join_node.set("fol_exact_m2m", True)

    all_ctes = emitted_table_ctes + existing_ctes
    if not all_ctes and not final_with_params:
        if with_node is not None:
            actual_query.set("with_", None)
            if "with" in actual_query.args:
                actual_query.set("with", None)
    else:
        if with_node is None:
            with_node = exp.With(expressions=all_ctes, recursive=False)
            actual_query.set("with_", with_node)
        else:
            with_node.set("expressions", all_ctes)
            with_node.set("params", final_with_params)

    if isinstance(inner_root, FolProgram):
        if kept_preamble:
            inner_root.set("expressions", kept_preamble)
            inner_root.set("query", actual_query)
        else:
            if isinstance(tree, ConfigBlock):
                tree.set("query", actual_query)
            else:
                tree = actual_query

    return tree, anon_registry


def lower_hol(ast_root: Optional[exp.Expression], query_str: str = "") -> Optional[exp.Expression]:
    """Lower Phase 1 HOL constructs into flat first-order SQL / FOL AST."""
    lowered, _reg = lower_hol_with_metadata(ast_root, query_str=query_str)
    return lowered
