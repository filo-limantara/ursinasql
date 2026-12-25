"""
Lossless Query Optimizer, Affine Normalizer, and Constant Folder for UrsinaSQL.

Implements Lossless Transform & Conquer algebraic optimizations directly on the
UrsinaSQL query AST / surface SQL:
1. Constant folding: c1 + c2 -> c, c1 * c2 -> c, w * 0.0 -> 0.0
2. Distributive affine normalization: w * (b + sum(c_j * X_j)) -> (w * b) + sum((w * c_j) * X_j)
3. Like-terms collection: combines repeated column references and offset constants
4. Sign simplification: formats negative slopes cleanly without clumsy (0.0 - c) constructs
5. Deep recursion: simplifies expressions in Projections, WHERE clauses, CTE subqueries, and Unions
6. Introspection: provides `OptimizedQueryResult` tracking raw SQL, optimized SQL, and AST
"""

from __future__ import annotations
import copy
import logging
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import sqlglot
from sqlglot import exp

from .fol_types import TruthType, annotate_truth_types, get_truth_type

logger = logging.getLogger(__name__)


def _object_requires_grad(obj: Any, _visited: Optional[Set[int]] = None) -> bool:
    """
    Safely inspects a runtime object (torch.Tensor, nn.Parameter, ursina_torch DataFrame/DF,
    OptimizedWrapper, nn.Module, etc.) to determine if it carries gradients (`requires_grad=True`).
    """
    if obj is None or isinstance(obj, (int, float, str, bool, bytes)):
        return False

    if _visited is None:
        _visited = set()
    obj_id = id(obj)
    if obj_id in _visited:
        return False
    _visited.add(obj_id)

    try:
        if getattr(obj, "requires_grad", False) is True:
            return True
        if getattr(obj, "is_parameter", False) is True:
            return True
        if getattr(obj, "inplace", False) is True:
            return True
        meta = getattr(obj, "metadata", None)
        if isinstance(meta, dict) and meta.get("optimized") is True:
            return True
    except Exception:
        pass

    # Check internal tensor / wrapper attributes on ursina_torch DataFrames & wrappers
    obj_dict = getattr(obj, "__dict__", None)
    for attr in ("_data_tensor", "init_param", "inner"):
        try:
            sub = obj_dict.get(attr) if isinstance(obj_dict, dict) and attr in obj_dict else getattr(obj, attr, None)
            if sub is not None and _object_requires_grad(sub, _visited):
                return True
        except Exception:
            pass

    # Check torch.nn.Module parameters
    try:
        params_fn = getattr(obj, "parameters", None)
        if callable(params_fn) and not isinstance(obj, type):
            for p in params_fn():
                if getattr(p, "requires_grad", False) is True:
                    return True
    except Exception:
        pass

    return False


def _is_grad_col(
    col: str,
    grad_symbols: Optional[Set[str]] = None,
    grad_tables: Optional[Set[str]] = None,
) -> bool:
    """Returns True if column reference `col` (e.g. 'w', 'p.w', 'forward.logits') requires gradient."""
    if not col:
        return False
    c_clean = col.strip()
    c_low = c_clean.lower()
    if grad_symbols and (c_clean in grad_symbols or c_low in grad_symbols):
        return True
    if "." in c_low:
        tbl_part, col_part = c_low.split(".", 1)
        tbl_part = tbl_part.strip()
        col_part = col_part.strip()
        if grad_tables and tbl_part in grad_tables:
            return True
        if grad_symbols and (f"{tbl_part}.{col_part}" in grad_symbols):
            return True
    return False


def _node_has_grad(
    node: Any,
    grad_symbols: Optional[Set[str]] = None,
    grad_tables: Optional[Set[str]] = None,
) -> bool:
    """Returns True if any sub-expression inside `node` references a gradient-requiring symbol."""
    if node is None or not isinstance(node, exp.Expression):
        return False
    if not grad_symbols and not grad_tables:
        return False

    for sub in node.walk():
        if isinstance(sub, exp.Column):
            if _is_grad_col(sub.sql(), grad_symbols, grad_tables) or _is_grad_col(sub.name, grad_symbols, grad_tables):
                return True
        elif isinstance(sub, exp.Table):
            if _is_grad_col(sub.name, grad_symbols, grad_tables):
                return True
        elif isinstance(sub, exp.Var):
            if _is_grad_col(sub.name, grad_symbols, grad_tables):
                return True
        elif type(sub).__name__ in ("OptimizedModifier", "OptimizedTable", "WithParameters", "ParameterDecl"):
            return True
    return False


def _collect_grad_symbols(
    tree: Optional[exp.Expression],
    context: Optional[Any] = None,
    grad_vars: Optional[Iterable[str]] = None,
) -> Tuple[Set[str], Set[str]]:
    """
    Collects all gradient-enabled identifiers (`grad_symbols`) and table/namespace
    qualifiers (`grad_tables`) from:
      1. Explicit `grad_vars`
      2. Runtime execution `context` (registered Tensors, Parameters, DataFrames, Modules)
      3. Query AST declarations (`WITH PARAMETERS`, `OPTIMIZED`, `LEARNABLE`) and CTE dataflow
    """
    grad_symbols: Set[str] = set()
    grad_tables: Set[str] = set()
    non_grad_tables: Set[str] = set()
    non_grad_cols: Set[str] = set()

    def _mark_symbol(sym: str) -> None:
        if sym:
            s = sym.strip()
            grad_symbols.add(s)
            grad_symbols.add(s.lower())

    def _mark_table(tbl: str) -> None:
        if tbl:
            t = tbl.strip()
            grad_tables.add(t)
            grad_tables.add(t.lower())
            _mark_symbol(t)

    # 1. Explicit grad_vars
    if grad_vars is not None:
        for v in grad_vars:
            if isinstance(v, str) and v.strip():
                _mark_symbol(v)
                if "." not in v:
                    grad_tables.add(v.strip().lower())

    # 2. Runtime context inspection
    source_dicts: List[Dict[str, Any]] = []
    if isinstance(context, dict):
        source_dicts.append(context)
        sql_ctx = context.get("_sql_ctx")
        if sql_ctx is not None:
            for attr in ("data_frames", "modules", "data_context"):
                d = getattr(sql_ctx, attr, None)
                if isinstance(d, dict):
                    source_dicts.append(d)
    elif context is not None:
        inner_ctx = getattr(context, "_context", None) or getattr(context, "context", None) or context
        for attr in ("data_frames", "modules", "data_context"):
            d = getattr(inner_ctx, attr, None)
            if isinstance(d, dict):
                source_dicts.append(d)

    for src in source_dicts:
        for name, obj in src.items():
            if not isinstance(name, str) or name.startswith("_"):
                continue
            if _object_requires_grad(obj):
                _mark_table(name)
                cols = getattr(obj, "cols", None)
                if cols is None:
                    cols = getattr(obj, "columns", None)
                if cols is not None:
                    try:
                        for c in cols:
                            _mark_symbol(str(c))
                            _mark_symbol(f"{name}.{c}")
                    except Exception:
                        pass
            else:
                # Track known non-grad tables and their columns
                if hasattr(obj, "cols") or hasattr(obj, "columns") or hasattr(obj, "shape"):
                    non_grad_tables.add(name.lower())
                    cols = getattr(obj, "cols", None)
                    if cols is None:
                        cols = getattr(obj, "columns", None)
                    if cols is not None:
                        try:
                            for c in cols:
                                non_grad_cols.add(str(c).lower())
                        except Exception:
                            pass

    if tree is None or not isinstance(tree, exp.Expression):
        return grad_symbols, grad_tables

    # 3. Static AST analysis (WITH PARAMETERS, OPTIMIZED tables/modifiers, learnable sets)
    for node in tree.walk():
        cls_name = type(node).__name__
        if cls_name == "WithParameters":
            p_alias = node.this.name if node.this else ""
            if p_alias:
                _mark_table(p_alias)
            for decl in node.args.get("expressions") or []:
                alias_node = decl.args.get("alias")
                if alias_node:
                    pname = alias_node.name
                    _mark_symbol(pname)
                    if p_alias:
                        _mark_symbol(f"{p_alias}.{pname}")
                init_val = decl.args.get("init_val")
                if isinstance(init_val, exp.Expression):
                    for id_node in init_val.find_all(exp.Identifier, exp.Column, exp.Var):
                        _mark_symbol(id_node.name)
        elif cls_name == "ParameterDecl":
            alias_node = node.args.get("alias")
            if alias_node:
                _mark_symbol(alias_node.name)
            init_val = node.args.get("init_val")
            if isinstance(init_val, exp.Expression):
                for id_node in init_val.find_all(exp.Identifier, exp.Column, exp.Var):
                    _mark_symbol(id_node.name)
        elif cls_name == "SingleParameter":
            if node.this:
                _mark_table(node.this.name)
            alias_node = node.args.get("alias")
            if alias_node:
                _mark_table(alias_node.name)
        elif cls_name == "OptimizedTable":
            for id_node in node.find_all(exp.Table, exp.Identifier, exp.Column):
                _mark_table(id_node.name)
        elif cls_name == "OptimizedModifier":
            for id_node in node.find_all(exp.Identifier, exp.Column, exp.Table):
                _mark_symbol(id_node.name)
        elif cls_name in ("FuzzySetItem", "FuzzySetDef") and node.args.get("learnable"):
            if node.this:
                _mark_symbol(node.this.name)
            name_node = node.args.get("name")
            if name_node:
                _mark_symbol(name_node.name)

    # 4. Fixed-point propagation across table aliases, CTEs, and SELECT projections
    for _ in range(4):
        before_len = len(grad_symbols) + len(grad_tables)

        # Propagate table aliases: FROM grad_tbl AS alias
        for tbl in tree.find_all(exp.Table):
            t_name = tbl.name
            t_alias = tbl.alias
            if t_name and (t_name.lower() in grad_tables or t_name.lower() in grad_symbols):
                _mark_table(t_name)
                if t_alias:
                    _mark_table(t_alias)

        # Propagate CTEs: cte_name AS (SELECT ...)
        for cte in tree.find_all(exp.CTE):
            cte_name = cte.alias
            cte_query = cte.this
            if not cte_name or not isinstance(cte_query, exp.Select):
                continue

            cte_from_grad = any(
                (t.name and t.name.lower() in grad_tables)
                or (t.alias and t.alias.lower() in grad_tables)
                for t in cte_query.find_all(exp.Table)
            )
            cte_has_any_grad = cte_from_grad or _node_has_grad(cte_query, grad_symbols, grad_tables)
            if cte_has_any_grad:
                _mark_table(cte_name)

            for proj in cte_query.expressions:
                if isinstance(proj, exp.Star) and cte_from_grad:
                    _mark_table(cte_name)
                elif _node_has_grad(proj, grad_symbols, grad_tables) or cte_from_grad:
                    col_alias = proj.alias_or_name
                    if col_alias:
                        _mark_symbol(col_alias)
                        _mark_symbol(f"{cte_name}.{col_alias}")

        # Propagate unqualified columns in SELECTs reading from a grad_table
        for sel in tree.find_all(exp.Select):
            sel_tables = [t for t in sel.find_all(exp.Table)]
            sel_grad_tables = [
                t for t in sel_tables
                if (t.name and t.name.lower() in grad_tables)
                or (t.alias and t.alias.lower() in grad_tables)
            ]
            if sel_grad_tables:
                for col in sel.find_all(exp.Column):
                    if not col.table:
                        cname = col.name
                        if cname and (cname.lower() not in non_grad_cols or len(sel_tables) == len(sel_grad_tables)):
                            _mark_symbol(cname)

        if len(grad_symbols) + len(grad_tables) == before_len:
            break

    return grad_symbols, grad_tables


def normalize_sql_whitespace(sql: str) -> str:
    """
    Normalizes arbitrary SQL formatting whitespace into a canonical single-line form
    so surface character length comparisons reflect genuine algebraic simplification
    rather than indentation or linebreak stripping.
    """
    import re

    if not sql:
        return ""
    s = re.sub(r"\s+", " ", str(sql).strip())
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    return s


def compute_ast_complexity(tree: Optional[exp.Expression]) -> float:
    """
    Computes the Kolmogorov description length approximation K(Q) over a sqlglot AST
    in a single O(N) iterative pass without recursion hazards.
    """
    if tree is None or not isinstance(tree, exp.Expression):
        return 0.0

    cost = 0.0
    for node in tree.walk():
        # Skip structural wrapper leaves already accounted for by their parent node
        if isinstance(node, (exp.Identifier, exp.TableAlias, exp.Where)):
            continue
        if isinstance(node, (exp.Select, exp.From)):
            cost += 2.0
        elif isinstance(node, exp.Column):
            cost += 1.5 if bool(node.table) else 1.0
        elif isinstance(node, exp.Table):
            cost += 1.5 if bool(node.alias) else 1.0
        elif isinstance(node, exp.Literal):
            cost += 1.0
        elif isinstance(node, exp.Binary):
            cost += 1.0
        elif isinstance(node, exp.Paren):
            cost += 0.5
        elif isinstance(node, (exp.Func, exp.Anonymous)):
            cost += 1.5
        elif isinstance(node, (exp.CTE, exp.With)):
            cost += 2.0
        elif isinstance(node, exp.Alias):
            cost += 1.0
        elif isinstance(node, exp.Star):
            cost += 0.5
        else:
            cost += 0.5
    return round(cost, 4)


def compute_surface_metrics(
    raw_sql: str,
    opt_sql: str,
    raw_ast: Optional[exp.Expression] = None,
    opt_ast: Optional[exp.Expression] = None,
    roundtrip_stable: bool = True,
    roundtrip_error: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes normalized surface text reduction metrics and AST Kolmogorov complexity metrics
    comparing `raw_sql` (`raw_ast`) against `opt_sql` (`opt_ast`).
    """
    norm_raw = normalize_sql_whitespace(raw_sql)
    norm_opt = normalize_sql_whitespace(opt_sql)
    raw_chars = len(norm_raw)
    opt_chars = len(norm_opt)
    char_delta = raw_chars - opt_chars
    reduction_ratio = 0.0 if raw_chars == 0 else (char_delta / float(raw_chars))
    reduction_pct = round(reduction_ratio * 100.0, 2)

    raw_nodes = sum(1 for _ in raw_ast.walk()) if isinstance(raw_ast, exp.Expression) else 0
    opt_nodes = sum(1 for _ in opt_ast.walk()) if isinstance(opt_ast, exp.Expression) else 0

    raw_k = compute_ast_complexity(raw_ast)
    opt_k = compute_ast_complexity(opt_ast)
    k_delta = round(raw_k - opt_k, 4)

    return {
        "raw_chars": raw_chars,
        "opt_chars": opt_chars,
        "raw_unnormalized_chars": len(raw_sql or ""),
        "opt_unnormalized_chars": len(opt_sql or ""),
        "char_delta": char_delta,
        "reduction_ratio": round(reduction_ratio, 6),
        "reduction_percentage": reduction_pct,
        "raw_ast_nodes": raw_nodes,
        "opt_ast_nodes": opt_nodes,
        "raw_complexity": raw_k,
        "opt_complexity": opt_k,
        "complexity_delta": k_delta,
        "roundtrip_stable": bool(roundtrip_stable),
        "roundtrip_error": roundtrip_error,
    }


class OptimizedQueryResult(str):
    """
    Dual-nature result representing an optimized SQL query.
    Acts as a standard string (e.g. for `execute()`, string checks, printing),
    while also being callable `query()` and providing `.raw_query`, `.sql`, `.ast`,
    `.stats`, complexity metrics, and bijective round-trip verification.
    """
    raw_query: str
    sql: str
    ast: Optional[Any]
    raw_ast: Optional[Any]
    stats: Dict[str, Any]

    def __new__(
        cls,
        content: str,
        raw_query: Optional[str] = None,
        ast: Optional[Any] = None,
        raw_ast: Optional[Any] = None,
        stats: Optional[Dict[str, Any]] = None,
    ) -> "OptimizedQueryResult":
        obj = super().__new__(cls, content)
        raw_q = raw_query if raw_query is not None else str(content)
        sql_s = str(content)
        obj.raw_query = raw_q
        obj.sql = sql_s
        obj.ast = ast
        obj.raw_ast = raw_ast if raw_ast is not None else ast
        obj.stats = (
            dict(stats)
            if stats is not None
            else compute_surface_metrics(raw_q, sql_s, raw_ast=obj.raw_ast, opt_ast=ast)
        )
        return obj

    def __call__(self) -> str:
        """Allows `conn.last_optimized_query()` as a method call or property access."""
        return str(self)

    @property
    def raw_chars(self) -> int:
        return int(self.stats["raw_chars"])

    @property
    def optimized_chars(self) -> int:
        return int(self.stats["opt_chars"])

    @property
    def char_delta(self) -> int:
        return int(self.stats["char_delta"])

    @property
    def reduction_ratio(self) -> float:
        return float(self.stats["reduction_ratio"])

    @property
    def reduction_percentage(self) -> float:
        return float(self.stats["reduction_percentage"])

    @property
    def raw_complexity(self) -> float:
        return float(self.stats["raw_complexity"])

    @property
    def optimized_complexity(self) -> float:
        return float(self.stats["opt_complexity"])

    @property
    def complexity_delta(self) -> float:
        return float(self.stats["complexity_delta"])

    @property
    def raw_ast_nodes(self) -> int:
        return int(self.stats["raw_ast_nodes"])

    @property
    def optimized_ast_nodes(self) -> int:
        return int(self.stats["opt_ast_nodes"])

    @property
    def is_roundtrip_stable(self) -> bool:
        return bool(self.stats["roundtrip_stable"])

    @property
    def is_shorter(self) -> bool:
        """Returns True if the optimized query has strictly smaller text size or AST complexity."""
        return self.optimized_chars < self.raw_chars or self.optimized_complexity < self.raw_complexity

    def roundtrip_check(self) -> Tuple[bool, Optional[str]]:
        """Validates bijective AST <-> SQL round-trip stability on this query result."""
        return verify_roundtrip_fidelity(self.ast if self.ast is not None else self.sql, opt_sql=self.sql)

    def __repr__(self) -> str:
        return f"OptimizedQueryResult({super().__repr__()})"


class SqlglotAffine:
    """
    Canonical representation of an affine linear combination over SQL expressions:
        intercept + sum_j (slopes[j] * X_j) + sum_k (weights[k] * non_linear[k])

    Gradient-preservation invariant:
        Any column/parameter `X_j` or non-linear expression `non_linear[k]` that carries
        `requires_grad=True` (tracked in `grad_symbols` / `grad_tables`) is NEVER dropped
        when its coefficient reaches `0.0` (whether via `0.0 * w` or `w - w`). Instead, it
        is retained with coefficient `0.0` and emitted as `0.0 * expr` to preserve the
        PyTorch autograd computation graph and prevent query detachment.
    """
    def __init__(
        self,
        intercept: float = 0.0,
        slopes: Optional[Dict[str, float]] = None,
        non_linear_terms: Optional[List[Tuple[float, Any]]] = None,
        grad_symbols: Optional[Set[str]] = None,
        grad_tables: Optional[Set[str]] = None,
    ) -> None:
        self.intercept = float(intercept)
        self.slopes: Dict[str, float] = dict(slopes) if slopes else {}
        self.non_linear_terms: List[Tuple[float, Any]] = list(non_linear_terms) if non_linear_terms else []
        self.grad_symbols: Set[str] = set(grad_symbols) if grad_symbols else set()
        self.grad_tables: Set[str] = set(grad_tables) if grad_tables else set()

    def _col_requires_grad(self, col: str) -> bool:
        return _is_grad_col(col, self.grad_symbols, self.grad_tables)

    def _nl_requires_grad(self, node: Any) -> bool:
        return _node_has_grad(node, self.grad_symbols, self.grad_tables)

    def has_grad_dependency(self) -> bool:
        """Returns True if any slope or non-linear term in this affine form requires gradient."""
        for col in self.slopes:
            if self._col_requires_grad(col):
                return True
        for _, node in self.non_linear_terms:
            if self._nl_requires_grad(node):
                return True
        return False

    def is_zero(self, eps: float = 1e-6) -> bool:
        if self.has_grad_dependency():
            return False
        return (
            abs(self.intercept) < eps
            and all(abs(s) < eps for s in self.slopes.values())
            and all(abs(w) < eps for w, _ in self.non_linear_terms)
        )

    def is_constant(self, eps: float = 1e-6) -> bool:
        if self.has_grad_dependency():
            return False
        return (
            all(abs(s) < eps for s in self.slopes.values())
            and all(abs(w) < eps for w, _ in self.non_linear_terms)
        )

    def scale(self, factor: float) -> "SqlglotAffine":
        zero_factor = abs(factor) < 1e-9
        new_intercept = 0.0 if zero_factor else self.intercept * factor

        new_slopes: Dict[str, float] = {}
        for col, s in self.slopes.items():
            eff_s = 0.0 if zero_factor else s * factor
            if abs(eff_s) >= 1e-9 or self._col_requires_grad(col):
                new_slopes[col] = eff_s

        new_nl: List[Tuple[float, Any]] = []
        for w, node in self.non_linear_terms:
            eff_w = 0.0 if zero_factor else w * factor
            if abs(eff_w) < 1e-9:
                if self._nl_requires_grad(node):
                    new_nl.append((0.0, node))
                continue

            # Push non-zero scalar multipliers inside IF / IIF branches
            if isinstance(node, exp.If):
                cond = node.this
                true_aff = to_affine(
                    node.args.get("true"),
                    grad_symbols=self.grad_symbols,
                    grad_tables=self.grad_tables,
                ).scale(eff_w)
                false_aff = to_affine(
                    node.args.get("false"),
                    grad_symbols=self.grad_symbols,
                    grad_tables=self.grad_tables,
                ).scale(eff_w)
                pushed_if = exp.If(this=cond, true=true_aff.to_sqlglot(), false=false_aff.to_sqlglot())
                new_nl.append((1.0, pushed_if))
            elif (
                isinstance(node, exp.Anonymous)
                and node.this.upper() in ("IF", "IIF")
                and len(node.expressions) == 3
            ):
                cond = node.expressions[0]
                true_aff = to_affine(
                    node.expressions[1],
                    grad_symbols=self.grad_symbols,
                    grad_tables=self.grad_tables,
                ).scale(eff_w)
                false_aff = to_affine(
                    node.expressions[2],
                    grad_symbols=self.grad_symbols,
                    grad_tables=self.grad_tables,
                ).scale(eff_w)
                pushed_iif = exp.Anonymous(
                    this=node.this,
                    expressions=[cond, true_aff.to_sqlglot(), false_aff.to_sqlglot()],
                )
                new_nl.append((1.0, pushed_iif))
            else:
                new_nl.append((eff_w, node))

        return SqlglotAffine(
            intercept=new_intercept,
            slopes=new_slopes,
            non_linear_terms=new_nl,
            grad_symbols=self.grad_symbols,
            grad_tables=self.grad_tables,
        )

    def add(self, other: "SqlglotAffine") -> "SqlglotAffine":
        new_intercept = self.intercept + other.intercept
        new_slopes = dict(self.slopes)
        for col, s in other.slopes.items():
            new_slopes[col] = new_slopes.get(col, 0.0) + s

        new_nl = list(self.non_linear_terms) + list(other.non_linear_terms)
        merged_grad_symbols = self.grad_symbols | other.grad_symbols
        merged_grad_tables = self.grad_tables | other.grad_tables
        return SqlglotAffine(
            intercept=new_intercept,
            slopes=new_slopes,
            non_linear_terms=new_nl,
            grad_symbols=merged_grad_symbols,
            grad_tables=merged_grad_tables,
        )

    def sub(self, other: "SqlglotAffine") -> "SqlglotAffine":
        return self.add(other.scale(-1.0))

    def to_sqlglot(self, round_digits: Optional[int] = None) -> exp.Expression:
        """
        Reconstructs the minimal canonical SQL expression from affine components.
        Produces human-readable operator sequences (e.g. `b - c1 * col1 - c2 * col2`).
        Preserves zero-multiplied terms (`0.0 * col`) for any column/term with `requires_grad=True`.
        """
        b = round(self.intercept, round_digits) if round_digits is not None else self.intercept
        eps_drop = 1e-6 if round_digits is not None else 1e-12

        active_slopes: List[Tuple[str, float]] = []
        zero_grad_slopes: List[str] = []
        for col, s in self.slopes.items():
            r_s = round(s, round_digits) if round_digits is not None else s
            if abs(r_s) >= eps_drop:
                active_slopes.append((col, r_s))
            elif self._col_requires_grad(col):
                zero_grad_slopes.append(col)

        active_nl: List[Tuple[float, Any]] = []
        zero_grad_nl: List[Any] = []
        for w, node in self.non_linear_terms:
            r_w = round(w, round_digits) if round_digits is not None else w
            if abs(r_w) >= eps_drop:
                active_nl.append((r_w, node))
            elif self._nl_requires_grad(node):
                zero_grad_nl.append(node)

        # Pure scalar constant (only if there are no active or grad-requiring terms)
        if not active_slopes and not active_nl and not zero_grad_slopes and not zero_grad_nl:
            return exp.Literal.number(b)

        terms: List[Tuple[str, exp.Expression]] = []

        if abs(b) >= eps_drop:
            if b > 0:
                terms.append(("+", exp.Literal.number(b)))
            else:
                terms.append(("-", exp.Literal.number(round(abs(b), round_digits) if round_digits is not None else abs(b))))

        for col, s in active_slopes:
            col_node = exp.to_column(col)
            if s > 0:
                t = col_node if abs(s - 1.0) < eps_drop else exp.Mul(this=exp.Literal.number(s), expression=col_node)
                terms.append(("+", t))
            else:
                abs_s = round(abs(s), round_digits) if round_digits is not None else abs(s)
                t = col_node if abs(abs_s - 1.0) < eps_drop else exp.Mul(this=exp.Literal.number(abs_s), expression=col_node)
                terms.append(("-", t))

        for col in zero_grad_slopes:
            col_node = exp.to_column(col)
            terms.append(("+", exp.Mul(this=exp.Literal.number(0.0), expression=col_node)))

        for w, node in active_nl:
            if w > 0:
                t = node if abs(w - 1.0) < eps_drop else exp.Mul(this=exp.Literal.number(w), expression=node)
                terms.append(("+", t))
            else:
                abs_w = round(abs(w), round_digits) if round_digits is not None else abs(w)
                t = node if abs(abs_w - 1.0) < eps_drop else exp.Mul(this=exp.Literal.number(abs_w), expression=node)
                terms.append(("-", t))

        for node in zero_grad_nl:
            terms.append(("+", exp.Mul(this=exp.Literal.number(0.0), expression=node)))

        if not terms:
            return exp.Literal.number(0.0)

        total_terms = len(terms)

        # Pick positive lead term if available
        lead_idx = 0
        for i, (op, _) in enumerate(terms):
            if op == "+":
                lead_idx = i
                break

        first_op, first_node = terms.pop(lead_idx)
        if first_op == "-":
            expr_acc = exp.Neg(this=first_node)
        else:
            expr_acc = first_node

        for op, term_node in terms:
            if op == "+":
                expr_acc = exp.Add(this=expr_acc, expression=term_node)
            else:
                expr_acc = exp.Sub(this=expr_acc, expression=term_node)

        return exp.Paren(this=expr_acc) if total_terms > 1 else expr_acc


def to_affine(
    node: Any,
    round_digits: Optional[int] = None,
    grad_symbols: Optional[Set[str]] = None,
    grad_tables: Optional[Set[str]] = None,
) -> SqlglotAffine:
    """
    Recursively decomposes an arbitrary sqlglot AST expression into its canonical Affine representation.
    """
    if node is None:
        return SqlglotAffine(0.0, grad_symbols=grad_symbols, grad_tables=grad_tables)

    if isinstance(node, exp.Paren):
        return to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)

    if isinstance(node, exp.Literal):
        if node.is_number:
            try:
                val = float(node.this)
                return SqlglotAffine(intercept=val, grad_symbols=grad_symbols, grad_tables=grad_tables)
            except ValueError:
                pass
        return SqlglotAffine(0.0, non_linear_terms=[(1.0, node)], grad_symbols=grad_symbols, grad_tables=grad_tables)

    if isinstance(node, exp.Column):
        # Key by the fully-qualified reference (e.g. "p.b"), never the bare name:
        # dropping the qualifier would silently rebind the column to another source.
        col_name = node.sql()
        return SqlglotAffine(0.0, slopes={col_name: 1.0}, grad_symbols=grad_symbols, grad_tables=grad_tables)

    if isinstance(node, exp.Neg):
        return to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables).scale(-1.0)

    if isinstance(node, exp.Add):
        return to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables).add(
            to_affine(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        )

    if isinstance(node, exp.Sub):
        return to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables).sub(
            to_affine(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        )

    if isinstance(node, exp.Mul):
        l = to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        r = to_affine(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        if l.is_constant():
            return r.scale(l.intercept)
        if r.is_constant():
            return l.scale(r.intercept)
        simplified_l = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        simplified_r = simplify_expression(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        return SqlglotAffine(
            0.0,
            non_linear_terms=[(1.0, exp.Mul(this=simplified_l, expression=simplified_r))],
            grad_symbols=grad_symbols,
            grad_tables=grad_tables,
        )

    if isinstance(node, exp.Div):
        l = to_affine(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        r = to_affine(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        if r.is_constant() and abs(r.intercept) > 1e-9:
            return l.scale(1.0 / r.intercept)
        simplified_l = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        simplified_r = simplify_expression(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        return SqlglotAffine(
            0.0,
            non_linear_terms=[(1.0, exp.Div(this=simplified_l, expression=simplified_r))],
            grad_symbols=grad_symbols,
            grad_tables=grad_tables,
        )

    if isinstance(node, exp.If):
        cond = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        true_expr = simplify_expression(node.args.get("true"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        false_expr = simplify_expression(node.args.get("false"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        return SqlglotAffine(
            0.0,
            non_linear_terms=[(1.0, exp.If(this=cond, true=true_expr, false=false_expr))],
            grad_symbols=grad_symbols,
            grad_tables=grad_tables,
        )

    if isinstance(node, exp.Anonymous) and node.this.upper() in ("IF", "IIF") and len(node.expressions) == 3:
        cond = simplify_expression(node.expressions[0], round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        true_expr = simplify_expression(node.expressions[1], round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        false_expr = simplify_expression(node.expressions[2], round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        return SqlglotAffine(
            0.0,
            non_linear_terms=[(1.0, exp.Anonymous(this=node.this, expressions=[cond, true_expr, false_expr]))],
            grad_symbols=grad_symbols,
            grad_tables=grad_tables,
        )

    if isinstance(node, exp.Anonymous) and node.expressions:
        fn_upper = node.this.upper()
        new_exprs = [
            e if isinstance(e, exp.EQ) else simplify_expression(e, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
            for e in node.expressions
        ]
        # Preserve integer num_classes literals for one_hot/onehot even after constant folding (e.g. 3 + 4 -> 7, not 7.0).
        if fn_upper in ("ONE_HOT", "ONEHOT"):
            for i in range(1, len(new_exprs)):
                arg_expr = new_exprs[i]
                if isinstance(arg_expr, exp.Literal) and arg_expr.is_number:
                    try:
                        val = float(arg_expr.this)
                        if val.is_integer():
                            new_exprs[i] = exp.Literal.number(int(val))
                    except ValueError:
                        pass
        if new_exprs != list(node.expressions):
            node = exp.Anonymous(this=node.this, expressions=new_exprs)

    return SqlglotAffine(0.0, non_linear_terms=[(1.0, node)], grad_symbols=grad_symbols, grad_tables=grad_tables)


def simplify_expression(
    node: Any,
    round_digits: Optional[int] = None,
    grad_symbols: Optional[Set[str]] = None,
    grad_tables: Optional[Set[str]] = None,
) -> Any:
    """
    Simplifies an expression AST node: folds constants, collects like terms,
    and returns the minimal equivalent sqlglot node while preserving any
    gradient-carrying (`requires_grad=True`) expressions.
    """
    if node is None:
        return None

    # Preserves pure star projection
    if isinstance(node, exp.Star):
        return node

    # Preserves bare column reference without arithmetic
    if isinstance(node, exp.Column):
        return node

    # Preserve standalone literals verbatim (keeps integer args like one_hot(..., 7) from becoming 7.0)
    if isinstance(node, exp.Literal):
        return node

    if isinstance(node, exp.Alias):
        node.set(
            "this",
            simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables),
        )
        return node

    # Preserve structural FOL / Fuzzy AST nodes verbatim during recursive traversal
    cls_name = type(node).__name__
    if cls_name in (
        "ForAll",
        "ThereExists",
        "Implies",
        "Equivalent",
        "Iff",
        "NotTrue",
        "NotFalse",
        "WithPattern",
        "FuzzyIS",
        "FuzzyIsNot",
        "FuzzyAnd",
        "FuzzyOr",
        "Similar",
        "Around",
        "LetBinding",
        "DefineDomain",
        "DefineSchema",
        "DefineRelation",
        "DefinePredicate",
        "FolProgram",
    ):
        return node

    if isinstance(node, exp.Paren):
        inner = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        if isinstance(inner, (exp.Alias, exp.Struct, exp.Select, exp.Subquery)) or inner == node.this:
            p = exp.Paren(this=inner)
            p._truth_type = get_truth_type(inner)
            return p
        return inner

    # Relational comparisons
    if isinstance(node, (exp.GT, exp.LT, exp.GTE, exp.LTE, exp.EQ, exp.NEQ)):
        node.set("this", simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
        node.set("expression", simplify_expression(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
        return node

    def _unwrap_p(n: Any) -> Any:
        while isinstance(n, exp.Paren):
            n = n.this
        return n

    def _is_fuzzy_boundary_node(n: Any) -> bool:
        if n is None or not isinstance(n, exp.Expression):
            return False
        if get_truth_type(n) == TruthType.FUZZY:
            return True
        for sub in n.walk():
            if get_truth_type(sub) == TruthType.FUZZY:
                return True
            sub_cls = type(sub).__name__
            if sub_cls in ("FuzzyIS", "FuzzyIsNot", "FuzzyAnd", "FuzzyOr"):
                return True
            if sub_cls == "Similar":
                tresh = sub.args.get("treshold")
                if not (tresh is not None and bool(tresh.args.get("hard"))):
                    return True
            if isinstance(sub, exp.Cast) and isinstance(sub.args.get("to"), exp.DataType):
                custom = str(sub.args["to"].args.get("custom") or "").strip().upper()
                t_val = str(
                    sub.args["to"].this.value
                    if hasattr(sub.args["to"].this, "value")
                    else sub.args["to"].this
                ).upper()
                if custom in ("FUZZY", "FUZZYMV", "FUZZYMF") or t_val in ("FUZZY", "FUZZYMV", "FUZZYMF"):
                    return True
        return False

    def _is_complement_pair(a: Any, b: Any) -> bool:
        ua, ub = _unwrap_p(a), _unwrap_p(b)
        if isinstance(ub, exp.Not) and _unwrap_p(ub.this) == ua:
            return True
        if isinstance(ua, exp.Not) and _unwrap_p(ua.this) == ub:
            return True
        return False

    # Logical boolean operations: simplify Classical BOOL identities strictly away from FUZZY boundaries
    if isinstance(node, (exp.And, exp.Or)):
        lhs = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        rhs = (
            simplify_expression(node.expression, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
            if hasattr(node, "expression") and node.expression is not None
            else None
        )
        node.set("this", lhs)
        if rhs is not None:
            node.set("expression", rhs)
        node_tt = get_truth_type(node)
        has_grad = _node_has_grad(node, grad_symbols, grad_tables)
        crosses_fuzzy = _is_fuzzy_boundary_node(node) or _is_fuzzy_boundary_node(lhs) or _is_fuzzy_boundary_node(rhs)
        if node_tt == TruthType.BOOL and not crosses_fuzzy and not has_grad and rhs is not None:
            ul, ur = _unwrap_p(lhs), _unwrap_p(rhs)
            if isinstance(node, exp.And):
                if _is_complement_pair(lhs, rhs):
                    return exp.Boolean(this=False)
                if ul == ur:
                    return ul
                if ul == exp.Boolean(this=False) or ur == exp.Boolean(this=False):
                    return exp.Boolean(this=False)
                if ul == exp.Boolean(this=True):
                    return rhs
                if ur == exp.Boolean(this=True):
                    return lhs
            else:
                if _is_complement_pair(lhs, rhs):
                    return exp.Boolean(this=True)
                if ul == ur:
                    return ul
                if ul == exp.Boolean(this=True) or ur == exp.Boolean(this=True):
                    return exp.Boolean(this=True)
                if ul == exp.Boolean(this=False):
                    return rhs
                if ur == exp.Boolean(this=False):
                    return lhs
        return node

    if isinstance(node, exp.Not):
        inner = simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
        node.set("this", inner)
        node_tt = get_truth_type(node)
        has_grad = _node_has_grad(node, grad_symbols, grad_tables)
        crosses_fuzzy = _is_fuzzy_boundary_node(node) or _is_fuzzy_boundary_node(inner)
        if node_tt == TruthType.BOOL and not crosses_fuzzy and not has_grad:
            u_inner = _unwrap_p(inner)
            if isinstance(u_inner, exp.Not):
                res_inner = u_inner.this
                unwrapped = _unwrap_p(res_inner)
                if isinstance(unwrapped, (exp.GT, exp.LT, exp.GTE, exp.LTE, exp.EQ, exp.NEQ, exp.Boolean, exp.Column, exp.Literal)):
                    return unwrapped
                return res_inner
            if u_inner == exp.Boolean(this=True):
                return exp.Boolean(this=False)
            if u_inner == exp.Boolean(this=False):
                return exp.Boolean(this=True)
        return node

    try:
        from ursina_sql.ursinasqlv2 import SoftIf, SoftCase
        if isinstance(node, SoftIf):
            node.set("this", simplify_expression(node.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            node.set("true", simplify_expression(node.args.get("true"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            if node.args.get("false") is not None:
                node.set("false", simplify_expression(node.args.get("false"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            return node
        if isinstance(node, SoftCase):
            for branch in node.args.get("ifs") or []:
                branch.set("this", simplify_expression(branch.this, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
                branch.set("true", simplify_expression(branch.args.get("true"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            if node.args.get("default") is not None:
                node.set("default", simplify_expression(node.args.get("default"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            if node.args.get("coeff") is not None:
                node.set("coeff", simplify_expression(node.args.get("coeff"), round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables))
            return node
    except ImportError:
        pass

    # If node is already a canonical zero-multiplied grad column (`0.0 * col` or `col * 0.0`), preserve it
    if isinstance(node, exp.Mul):
        lhs, rhs = node.this, node.expression
        if (
            isinstance(lhs, exp.Literal)
            and lhs.is_number
            and abs(float(lhs.this)) < 1e-9
            and isinstance(rhs, exp.Column)
            and _is_grad_col(rhs.sql(), grad_symbols, grad_tables)
        ) or (
            isinstance(rhs, exp.Literal)
            and rhs.is_number
            and abs(float(rhs.this)) < 1e-9
            and isinstance(lhs, exp.Column)
            and _is_grad_col(lhs.sql(), grad_symbols, grad_tables)
        ):
            return node

    aff = to_affine(node, round_digits, grad_symbols=grad_symbols, grad_tables=grad_tables)
    return aff.to_sqlglot(round_digits=round_digits)


def optimize_sqlglot_ast(
    tree: exp.Expression,
    round_digits: Optional[int] = None,
    context: Optional[Any] = None,
    grad_vars: Optional[Iterable[str]] = None,
    _grad_symbols: Optional[Set[str]] = None,
    _grad_tables: Optional[Set[str]] = None,
) -> exp.Expression:
    """
    Performs a deep lossless optimization pass on a sqlglot AST:
    Simplifies projections, WHERE conditions, CTEs, subqueries, and Unions,
    while preserving all expressions with `requires_grad=True`.
    """
    cloned = tree.copy()

    if _grad_symbols is None or _grad_tables is None:
        _grad_symbols, _grad_tables = _collect_grad_symbols(cloned, context=context, grad_vars=grad_vars)

    annotate_truth_types(cloned)

    try:
        from ursina_sql.ursinasqlv2 import ConfigBlock, FolProgram
        if isinstance(cloned, ConfigBlock):
            query = cloned.args.get("query")
            if query is not None and isinstance(query, exp.Expression):
                # Collect grad symbols from the inner query if not already collected
                q_syms, q_tbls = _collect_grad_symbols(query, context=context, grad_vars=grad_vars)
                merged_syms = _grad_symbols | q_syms
                merged_tbls = _grad_tables | q_tbls
                cloned.set(
                    "query",
                    optimize_sqlglot_ast(
                        query,
                        round_digits=round_digits,
                        _grad_symbols=merged_syms,
                        _grad_tables=merged_tbls,
                    ),
                )
            return cloned
        if isinstance(cloned, FolProgram):
            query = cloned.args.get("query")
            if query is not None and isinstance(query, exp.Expression):
                cloned.set(
                    "query",
                    optimize_sqlglot_ast(
                        query,
                        round_digits=round_digits,
                        _grad_symbols=_grad_symbols,
                        _grad_tables=_grad_tables,
                    ),
                )
            return cloned
    except ImportError:
        pass

    if isinstance(cloned, exp.Select):
        # 1. Projections
        simplified_projs = []
        for p in cloned.expressions:
            simplified_projs.append(
                simplify_expression(p, round_digits, grad_symbols=_grad_symbols, grad_tables=_grad_tables)
            )
        cloned.set("expressions", simplified_projs)

        # 2. WHERE / SOFT WHERE filter
        where_clause = cloned.args.get("where")
        if where_clause is not None and getattr(where_clause, "this", None) is not None:
            where_cls = type(where_clause)
            cloned.set(
                "where",
                where_cls(
                    this=simplify_expression(
                        where_clause.this,
                        round_digits,
                        grad_symbols=_grad_symbols,
                        grad_tables=_grad_tables,
                    )
                ),
            )

        # 3. CTEs (with_ clause)
        with_clause = cloned.args.get("with_")
        if with_clause is not None:
            for cte in with_clause.expressions:
                if hasattr(cte, "this") and isinstance(cte.this, exp.Select):
                    cte.set(
                        "this",
                        optimize_sqlglot_ast(
                            cte.this,
                            round_digits,
                            _grad_symbols=_grad_symbols,
                            _grad_tables=_grad_tables,
                        ),
                    )

        # 4. Subqueries in FROM clause
        from_clause = cloned.args.get("from_")
        if from_clause is not None and hasattr(from_clause, "this"):
            if isinstance(from_clause.this, (exp.Subquery, exp.Select)):
                from_clause.set(
                    "this",
                    optimize_sqlglot_ast(
                        from_clause.this,
                        round_digits,
                        _grad_symbols=_grad_symbols,
                        _grad_tables=_grad_tables,
                    ),
                )

    elif isinstance(cloned, exp.Union):
        if hasattr(cloned, "this") and isinstance(cloned.this, exp.Expression):
            cloned.set(
                "this",
                optimize_sqlglot_ast(
                    cloned.this,
                    round_digits,
                    _grad_symbols=_grad_symbols,
                    _grad_tables=_grad_tables,
                ),
            )
        if hasattr(cloned, "expression") and isinstance(cloned.expression, exp.Expression):
            cloned.set(
                "expression",
                optimize_sqlglot_ast(
                    cloned.expression,
                    round_digits,
                    _grad_symbols=_grad_symbols,
                    _grad_tables=_grad_tables,
                ),
            )

    elif isinstance(cloned, exp.Subquery):
        if hasattr(cloned, "this") and isinstance(cloned.this, exp.Expression):
            cloned.set(
                "this",
                optimize_sqlglot_ast(
                    cloned.this,
                    round_digits,
                    _grad_symbols=_grad_symbols,
                    _grad_tables=_grad_tables,
                ),
            )

    return cloned


def _information_signature(tree: exp.Expression) -> Any:
    """
    Multiset of the information carried by an AST: every identifier / literal leaf
    and every truthy primitive flag (e.g. `optimized`, `inplace`) on any node.
    Two ASTs with equal signatures differ only in benign structure (IIF vs CASE).
    """
    from collections import Counter

    sig: Counter = Counter()
    for node in tree.walk():
        if isinstance(node, exp.Identifier):
            sig[("id", str(node.this))] += 1
        elif isinstance(node, exp.Literal):
            sig[("lit", str(node.this), bool(node.args.get("is_string")))] += 1
        for key, val in node.args.items():
            if isinstance(val, (bool, int, str)) and val not in (False, 0, ""):
                sig[("flag", type(node).__name__, key, val)] += 1
    return sig


def verify_roundtrip_fidelity(
    ast_or_sql: Union[exp.Expression, str],
    opt_sql: Optional[str] = None,
    dialect: Any = None,
) -> Tuple[bool, Optional[str]]:
    """
    Validates bijective AST <-> SQL round-trip stability:
        Parse(Unparse(AST)) == AST  (and Unparse(Parse(Unparse(AST))) == Unparse(AST))
    Returns (is_stable, error_message).
    """
    try:
        if dialect is None:
            from ursina_sql.ursinasqlv2 import UrsinaSQL
            dialect = UrsinaSQL

        if isinstance(ast_or_sql, exp.Expression):
            tree1 = ast_or_sql
            sql1 = opt_sql if opt_sql is not None else tree1.sql(dialect=dialect)
        else:
            sql_in = str(ast_or_sql)
            tree1 = sqlglot.parse_one(sql_in, dialect=dialect)
            sql1 = opt_sql if opt_sql is not None else tree1.sql(dialect=dialect)

        tree2 = sqlglot.parse_one(sql1, dialect=dialect)
        if _information_signature(tree2) != _information_signature(tree1):
            return False, f"Information signature mismatch after round-trip: '{sql1}'"

        sql2 = tree2.sql(dialect=dialect)
        norm1 = normalize_sql_whitespace(sql1)
        norm2 = normalize_sql_whitespace(sql2)
        if norm1 != norm2:
            return False, f"Surface drift after round-trip: '{norm1}' vs '{norm2}'"

        return True, None
    except Exception as exc:
        return False, f"Exception during round-trip verification: {exc}"


def optimize_query_sql(
    sql_or_ast: Union[str, Any],
    round_digits: Optional[int] = None,
    context: Optional[Any] = None,
    grad_vars: Optional[Iterable[str]] = None,
) -> OptimizedQueryResult:
    """
    Primary entrypoint for lossless SQL query optimization in UrsinaSQL.
    Accepts a SQL string, an AST with `.to_sql()`, or a sqlglot AST, and returns
    an `OptimizedQueryResult` containing the simplified, constant-folded SQL query,
    surface length reduction metrics, AST Kolmogorov complexity metrics, and
    bijective round-trip verification status.

    Never short-circuits tensors, vectors, or parameters with `requires_grad=True`
    (discovered from `context`, `grad_vars`, or `WITH PARAMETERS` / `OPTIMIZED` AST declarations).
    Guarantees fail-safe fallback: if parsing, simplification, or round-trip verification
    encounters an unsupported construct, returns the original query unharmed.
    """
    if hasattr(sql_or_ast, "to_sql"):
        raw_sql = sql_or_ast.to_sql()
    elif isinstance(sql_or_ast, str):
        raw_sql = sql_or_ast
    elif isinstance(sql_or_ast, exp.Expression):
        try:
            from ursina_sql.ursinasqlv2 import UrsinaSQL
            raw_sql = sql_or_ast.sql(dialect=UrsinaSQL)
        except Exception:
            raw_sql = sql_or_ast.sql()
    else:
        raw_sql = str(sql_or_ast)

    try:
        from ursina_sql.ursinasqlv2 import UrsinaSQL
        try:
            tree = sqlglot.parse_one(raw_sql, dialect=UrsinaSQL)
            dialect = UrsinaSQL
        except Exception as parse_err:
            # If dialect parse failed, DO NOT fall back to generic sqlglot parsing,
            # which might corrupt custom grammar or fail catastrophically.
            stats = compute_surface_metrics(
                raw_sql, raw_sql, raw_ast=None, opt_ast=None, roundtrip_stable=False, roundtrip_error=str(parse_err)
            )
            return OptimizedQueryResult(raw_sql, raw_query=raw_sql, ast=None, raw_ast=None, stats=stats)

        # FIDELITY GATE: the optimized SQL is regenerated from the AST, so it is only
        # safe if the dialect generator loses no information from the ORIGINAL AST
        # (e.g. `Tensor(4,3) w = w_tensor` init values, custom clauses, flags).
        # Benign canonicalisation (IIF -> CASE, [a,b] -> ARRAY(a,b)) keeps the same
        # information signature and is allowed; any dropped leaf/flag keeps raw SQL.
        is_orig_stable, orig_err = verify_roundtrip_fidelity(tree, dialect=dialect)
        if not is_orig_stable:
            stats = compute_surface_metrics(
                raw_sql, raw_sql, raw_ast=tree, opt_ast=tree, roundtrip_stable=False, roundtrip_error=orig_err
            )
            return OptimizedQueryResult(raw_sql, raw_query=raw_sql, ast=tree, raw_ast=tree, stats=stats)

        opt_tree = optimize_sqlglot_ast(
            tree,
            round_digits=round_digits,
            context=context,
            grad_vars=grad_vars,
        )
        # CRITICAL LOSSLESS INVARIANT:
        # If the AST was not changed by optimization passes, return raw_sql verbatim!
        # This completely avoids any unwanted sqlglot generator re-formatting/loss.
        if opt_tree == tree:
            stats = compute_surface_metrics(
                raw_sql, raw_sql, raw_ast=tree, opt_ast=tree, roundtrip_stable=True, roundtrip_error=None
            )
            return OptimizedQueryResult(raw_sql, raw_query=raw_sql, ast=tree, raw_ast=tree, stats=stats)

        opt_sql = opt_tree.sql(dialect=dialect) if dialect else opt_tree.sql()
        is_opt_stable, opt_err = verify_roundtrip_fidelity(opt_tree, opt_sql=opt_sql, dialect=dialect)
        if not is_opt_stable:
            stats = compute_surface_metrics(
                raw_sql, raw_sql, raw_ast=tree, opt_ast=tree, roundtrip_stable=False, roundtrip_error=opt_err
            )
            return OptimizedQueryResult(raw_sql, raw_query=raw_sql, ast=tree, raw_ast=tree, stats=stats)

        stats = compute_surface_metrics(
            raw_sql, opt_sql, raw_ast=tree, opt_ast=opt_tree, roundtrip_stable=True, roundtrip_error=None
        )
        return OptimizedQueryResult(opt_sql, raw_query=raw_sql, ast=opt_tree, raw_ast=tree, stats=stats)
    except Exception as e:
        logger.debug("UrsinaSQL lossless optimizer fallback to raw SQL due to: %s", e)
        stats = compute_surface_metrics(
            raw_sql, raw_sql, raw_ast=None, opt_ast=None, roundtrip_stable=False, roundtrip_error=str(e)
        )
        return OptimizedQueryResult(raw_sql, raw_query=raw_sql, ast=None, raw_ast=None, stats=stats)

