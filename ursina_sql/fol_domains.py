"""
Plan 43 Phase 2 — Strict OLAP Domain & Schema-on-Read Support (`ursina_sql/fol_domains.py`).

Implements:
  - `DomainViolationError` for strict OLAP contract enforcement.
  - Compile-time ReDoS validator (`validate_safe_regex`) protecting GPU `torch.isin`
    dictionary regex compilation from catastrophic backtracking patterns.
  - `DomainSpec` & `SchemaBindingSpec` extractors from `DefineDomain` / `DefineSchema`.
  - Pure AST builders for `CHECK_DOMAIN(expr, dom)` and differentiable
    `DOMAIN_LOSS(expr, dom[, weight])` hinge regularization.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlglot import exp

from .shape_inference import UrsinasCompilerError
from .ursinasqlv2 import DefineDomain, DefineSchema, WithPattern

try:
    import re._parser as _re_parser  # Python 3.11+
    import re._constants as _re_const
except ImportError:  # pragma: no cover - fallback for Python < 3.11
    import sre_parse as _re_parser  # type: ignore
    import sre_constants as _re_const  # type: ignore

MAX_REGEX_LENGTH = 256

_COMPOUND_EXPR_TYPES = (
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
    exp.If,
    exp.Case,
)

__all__ = [
    "MAX_REGEX_LENGTH",
    "DomainViolationError",
    "DomainSpec",
    "SchemaBindingSpec",
    "validate_safe_regex",
    "extract_domain_spec",
    "extract_schema_binding",
    "substitute_value_placeholder",
    "build_domain_check_ast",
    "build_domain_hinge_loss_ast",
]


class DomainViolationError(ValueError):
    """Raised when `domain_mode = 'strict'` detects row(s) violating a DEFINE DOMAIN contract."""

    def __init__(
        self,
        table_name: str,
        column_name: str,
        domain_name: str,
        violating_indices: Optional[Iterable[int]] = None,
    ) -> None:
        indices = [int(i) for i in (violating_indices or [])]
        self.table_name = str(table_name)
        self.column_name = str(column_name)
        self.domain_name = str(domain_name)
        self.violating_indices = indices
        self.violation_count = len(indices)
        sample = indices[:10]
        suffix = f" (showing first {len(sample)} of {len(indices)})" if len(indices) > 10 else ""
        super().__init__(
            f"Domain violation on table '{self.table_name}', column '{self.column_name}' "
            f"(domain '{self.domain_name}'): {self.violation_count} row(s) failed at indices {sample}{suffix}."
        )


@dataclass(frozen=True)
class DomainSpec:
    """Normalized immutable representation of a `DEFINE DOMAIN` declaration."""

    name: str
    key: str
    kind: str  # "range" | "pattern" | "in_query" | "in_list" | "table_query" | "predicate" | "base_only"
    base_type: str
    low_ast: Optional[exp.Expression] = None
    high_ast: Optional[exp.Expression] = None
    pattern: Optional[str] = None
    case_sensitive: bool = True
    in_query: Optional[exp.Expression] = None
    in_values: Tuple[exp.Expression, ...] = ()
    check_ast: Optional[exp.Expression] = None
    query_ast: Optional[exp.Expression] = None


@dataclass(frozen=True)
class SchemaBindingSpec:
    """Normalized immutable representation of a `DEFINE SCHEMA ON <target>` declaration."""

    target_name: str
    target_key: str
    columns: Tuple[Tuple[str, str], ...]


def _safe_span(node: Optional[exp.Expression]) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    if node is None or not isinstance(node, exp.Expression):
        return None, None, None
    for idx, sub in enumerate(node.walk()):
        meta = getattr(sub, "meta", None)
        if meta and "line" in meta:
            return meta.get("line"), meta.get("col"), meta.get("end", meta.get("col"))
        if idx >= 128:
            break
    return None, None, None


def _branch_first_profile(subpattern: Any) -> Tuple[bool, bool, Set[int], Set[Any]]:
    """
    Summarize leading character coverage of a regex subpattern AST to detect
    overlapping alternations inside repeated groups (ReDoS).

    Returns `(matches_empty, matches_any, explicit_chars, categories)`.
    """
    matches_empty = True
    matches_any = False
    chars: Set[int] = set()
    cats: Set[Any] = set()

    data = getattr(subpattern, "data", subpattern)
    for op, av in data:
        if op == _re_const.LITERAL:
            chars.add(av)
            matches_empty = False
            break
        if op == _re_const.NOT_LITERAL:
            matches_any = True
            matches_empty = False
            break
        if op == _re_const.ANY:
            matches_any = True
            matches_empty = False
            break
        if op == _re_const.IN:
            negate = False
            for item_op, item_av in av:
                if item_op == _re_const.NEGATE:
                    negate = True
                elif item_op == _re_const.LITERAL:
                    chars.add(item_av)
                elif item_op == _re_const.RANGE:
                    lo, hi = item_av
                    if hi - lo <= 512:
                        chars.update(range(lo, hi + 1))
                    else:
                        matches_any = True
                elif item_op == _re_const.CATEGORY:
                    cats.add(item_av)
            if negate:
                matches_any = True
            matches_empty = False
            break
        if op in (_re_const.AT, _re_const.ASSERT, _re_const.ASSERT_NOT):
            continue
        if op == _re_const.SUBPATTERN:
            # av = (group, add_flags, del_flags, p) across Python 3.11+
            sub_p = av[-1]
            sub_empty, sub_any, sub_chars, sub_cats = _branch_first_profile(sub_p)
            matches_any = matches_any or sub_any
            chars |= sub_chars
            cats |= sub_cats
            if not sub_empty:
                matches_empty = False
                break
            continue
        if op in (_re_const.MAX_REPEAT, _re_const.MIN_REPEAT):
            min_r, _max_r, sub_p = av
            sub_empty, sub_any, sub_chars, sub_cats = _branch_first_profile(sub_p)
            matches_any = matches_any or sub_any
            chars |= sub_chars
            cats |= sub_cats
            if min_r > 0 and not sub_empty:
                matches_empty = False
                break
            continue
        if op == _re_const.BRANCH:
            all_empty = True
            for b_p in av[1]:
                b_empty, b_any, b_chars, b_cats = _branch_first_profile(b_p)
                matches_any = matches_any or b_any
                chars |= b_chars
                cats |= b_cats
                all_empty = all_empty and b_empty
            if not all_empty:
                matches_empty = False
                break
            continue
        matches_any = True
        matches_empty = False
        break

    return matches_empty, matches_any, chars, cats


def _profiles_overlap(
    p1: Tuple[bool, bool, Set[int], Set[Any]],
    p2: Tuple[bool, bool, Set[int], Set[Any]],
) -> bool:
    e1, a1, c1, k1 = p1
    e2, a2, c2, k2 = p2
    if e1 and e2:
        return True
    if a1 or a2:
        return True
    if c1 & c2:
        return True
    if k1 & k2:
        return True
    if k1 and c2:
        return True
    if k2 and c1:
        return True
    return False


def _audit_regex_ast(
    subpattern: Any,
    inside_repeat: bool,
    pattern: str,
    query_str: str,
    span: Tuple[Optional[int], Optional[int], Optional[int]],
) -> None:
    l, s, e = span
    data = getattr(subpattern, "data", subpattern)
    for op, av in data:
        if op in (_re_const.MAX_REPEAT, _re_const.MIN_REPEAT):
            _min_r, max_r, child_p = av
            is_multi = (max_r == _re_const.MAXREPEAT) or (isinstance(max_r, int) and max_r > 1)
            if is_multi and inside_repeat:
                raise UrsinasCompilerError(
                    f"Unsafe regex pattern '{pattern}' rejected by compile-time ReDoS guard: nested quantifiers are forbidden.",
                    query_str,
                    l,
                    s,
                    e,
                )
            _audit_regex_ast(child_p, inside_repeat or is_multi, pattern, query_str, span)
        elif op == _re_const.SUBPATTERN:
            _audit_regex_ast(av[-1], inside_repeat, pattern, query_str, span)
        elif op == _re_const.BRANCH:
            branches = av[1]
            if inside_repeat and len(branches) > 1:
                profiles = [_branch_first_profile(b) for b in branches]
                has_empty_branch = any(p[0] for p in profiles)
                if has_empty_branch:
                    raise UrsinasCompilerError(
                        f"Unsafe regex pattern '{pattern}' rejected by compile-time ReDoS guard: "
                        f"empty/left-factored optional alternation inside repeated group.",
                        query_str,
                        l,
                        s,
                        e,
                    )
                for i in range(len(profiles)):
                    for j in range(i + 1, len(profiles)):
                        if _profiles_overlap(profiles[i], profiles[j]):
                            raise UrsinasCompilerError(
                                f"Unsafe regex pattern '{pattern}' rejected by compile-time ReDoS guard: "
                                f"overlapping alternation inside repeated group.",
                                query_str,
                                l,
                                s,
                                e,
                            )
            for b in branches:
                _audit_regex_ast(b, inside_repeat, pattern, query_str, span)
        elif op == _re_const.GROUPREF:
            if inside_repeat:
                raise UrsinasCompilerError(
                    f"Unsafe regex pattern '{pattern}' rejected by compile-time ReDoS guard: backreference inside repeated group.",
                    query_str,
                    l,
                    s,
                    e,
                )
        elif op in (_re_const.ASSERT, _re_const.ASSERT_NOT):
            _audit_regex_ast(av[1], inside_repeat, pattern, query_str, span)


def validate_safe_regex(
    pattern: str,
    max_len: int = MAX_REGEX_LENGTH,
    query_str: str = "",
    span: Tuple[Optional[int], Optional[int], Optional[int]] = (None, None, None),
) -> None:
    """
    Validate a static regex pattern at compile time against ReDoS hazards:
      - length > `max_len` (default 256),
      - invalid regex syntax,
      - nested repeating quantifiers such as `(a+)+$`, `(a*)*`, `(.+){2,}`,
      - overlapping alternations inside repeated groups such as `(a|aa)+`,
      - backreferences inside repeated groups.
    """
    l, s, e = span
    if not isinstance(pattern, str) or not pattern:
        raise UrsinasCompilerError("Regex pattern must be a non-empty string literal.", query_str, l, s, e)
    if len(pattern) > max_len:
        raise UrsinasCompilerError(
            f"Regex pattern length {len(pattern)} exceeds MAX_REGEX_LENGTH ({max_len}).",
            query_str,
            l,
            s,
            e,
        )
    try:
        re.compile(pattern)
        parsed = _re_parser.parse(pattern)
    except re.error as exc:
        raise UrsinasCompilerError(
            f"Invalid regex pattern '{pattern}': {exc}",
            query_str,
            l,
            s,
            e,
        ) from exc

    _audit_regex_ast(parsed, False, pattern, query_str, span)


def _unwrap_parens(node: Optional[exp.Expression]) -> Optional[exp.Expression]:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _is_value_col(node: Optional[exp.Expression]) -> bool:
    n = _unwrap_parens(node)
    return (
        isinstance(n, exp.Column)
        and n.args.get("table") is None
        and n.args.get("db") is None
        and (n.name or "").strip().lower() == "value"
    )


def _extract_dtype_str(kind_node: Optional[exp.Expression]) -> str:
    if kind_node is None:
        return ""
    if isinstance(kind_node, exp.DataType):
        cand = (
            kind_node.args.get("kind")
            or kind_node.args.get("custom")
            or (kind_node.this.value if hasattr(kind_node.this, "value") else kind_node.this)
        )
        return str(cand or "").strip()
    return (kind_node.name if hasattr(kind_node, "name") else str(kind_node)).strip()


def _extract_range_from_and(check_node: exp.And) -> Optional[Tuple[exp.Expression, exp.Expression]]:
    parts = [_unwrap_parens(p) for p in check_node.flatten()]
    if len(parts) != 2:
        return None
    low: Optional[exp.Expression] = None
    high: Optional[exp.Expression] = None
    for part in parts:
        if isinstance(part, exp.GTE):
            if _is_value_col(part.left):
                low = part.right
            elif _is_value_col(part.right):
                high = part.left
        elif isinstance(part, exp.LTE):
            if _is_value_col(part.left):
                high = part.right
            elif _is_value_col(part.right):
                low = part.left
    if low is not None and high is not None:
        return low.copy(), high.copy()
    return None


def extract_domain_spec(decl: DefineDomain, query_str: str = "") -> DomainSpec:
    """Compile-time extraction and ReDoS validation of a `DefineDomain` AST node."""
    name = (decl.this.name if hasattr(decl.this, "name") else str(decl.this)).strip()
    key = name.lower()
    base_type = _extract_dtype_str(decl.args.get("dtype")).upper()

    query_node = decl.args.get("query")
    if query_node is not None:
        unwrapped_q = query_node.this if isinstance(query_node, exp.Subquery) else query_node
        return DomainSpec(
            name=name,
            key=key,
            kind="table_query",
            base_type=base_type or "TABLE",
            query_ast=unwrapped_q.copy() if isinstance(unwrapped_q, exp.Expression) else None,
        )

    check_node = _unwrap_parens(decl.args.get("check"))
    if check_node is None:
        return DomainSpec(name=name, key=key, kind="base_only", base_type=base_type)

    # Audit ALL WithPattern nodes inside CHECK(...) regardless of outer connective structure
    for wp in check_node.find_all(WithPattern):
        pat_node = wp.expression
        pat_str = str(pat_node.this) if isinstance(pat_node, exp.Literal) else ""
        if not isinstance(pat_node, exp.Literal) or not pat_node.is_string:
            l, s, e = _safe_span(wp)
            raise UrsinasCompilerError(
                f"DEFINE DOMAIN '{name}' WITH PATTERN requires a static string literal.",
                query_str,
                l,
                s,
                e,
            )
        validate_safe_regex(pat_str, query_str=query_str, span=_safe_span(wp))

    if isinstance(check_node, exp.Between) and _is_value_col(check_node.this):
        return DomainSpec(
            name=name,
            key=key,
            kind="range",
            base_type=base_type,
            low_ast=check_node.args["low"].copy(),
            high_ast=check_node.args["high"].copy(),
            check_ast=check_node.copy(),
        )

    if isinstance(check_node, exp.And):
        bounds = _extract_range_from_and(check_node)
        if bounds is not None:
            return DomainSpec(
                name=name,
                key=key,
                kind="range",
                base_type=base_type,
                low_ast=bounds[0],
                high_ast=bounds[1],
                check_ast=check_node.copy(),
            )

    if isinstance(check_node, WithPattern) and _is_value_col(check_node.this):
        pat_str = str(check_node.expression.this)
        raw_sens = check_node.args.get("sensitivity")
        sens_txt = raw_sens.this if isinstance(raw_sens, exp.Literal) else (raw_sens or "SENSITIVE")
        sens = str(sens_txt).strip().strip("'\"").upper()
        return DomainSpec(
            name=name,
            key=key,
            kind="pattern",
            base_type=base_type,
            pattern=pat_str,
            case_sensitive=(sens != "INSENSITIVE"),
            check_ast=check_node.copy(),
        )

    if isinstance(check_node, exp.In) and _is_value_col(check_node.this):
        in_q = check_node.args.get("query")
        if in_q is not None:
            return DomainSpec(
                name=name,
                key=key,
                kind="in_query",
                base_type=base_type,
                in_query=in_q.copy(),
                check_ast=check_node.copy(),
            )
        return DomainSpec(
            name=name,
            key=key,
            kind="in_list",
            base_type=base_type,
            in_values=tuple(v.copy() for v in (check_node.expressions or [])),
            check_ast=check_node.copy(),
        )

    return DomainSpec(
        name=name,
        key=key,
        kind="predicate",
        base_type=base_type,
        check_ast=check_node.copy(),
    )


def extract_schema_binding(decl: DefineSchema) -> SchemaBindingSpec:
    """Extract normalized `(target_name, [(col_name, type_or_domain), ...])` from `DefineSchema`."""
    target_name = (decl.this.name if hasattr(decl.this, "name") else str(decl.this)).strip()
    cols: List[Tuple[str, str]] = []
    for cdef in decl.args.get("expressions") or []:
        if not isinstance(cdef, exp.ColumnDef) or cdef.this is None:
            continue
        cname = (cdef.this.name if hasattr(cdef.this, "name") else str(cdef.this)).strip()
        ctype = _extract_dtype_str(cdef.args.get("kind"))
        cols.append((cname, ctype))
    return SchemaBindingSpec(target_name=target_name, target_key=target_name.lower(), columns=tuple(cols))


def substitute_value_placeholder(check_ast: exp.Expression, target_expr: exp.Expression) -> exp.Expression:
    """Replace all unqualified `VALUE` placeholders inside a CHECK AST with `target_expr`."""

    def _xform(node: exp.Expression) -> exp.Expression:
        if _is_value_col(node):
            cloned = target_expr.copy()
            if isinstance(cloned, _COMPOUND_EXPR_TYPES):
                parent = node.parent
                if parent is None or isinstance(parent, _COMPOUND_EXPR_TYPES + (exp.Dot, exp.Bracket)):
                    return exp.Paren(this=cloned)
            return cloned
        return node

    return check_ast.copy().transform(_xform)


def build_domain_check_ast(
    target_expr: exp.Expression,
    spec: DomainSpec,
    query_str: str = "",
) -> exp.Expression:
    """Lower `CHECK_DOMAIN(expr, spec)` into an executable boolean predicate AST."""
    if spec.kind == "table_query" and spec.query_ast is not None:
        return exp.In(this=target_expr.copy(), query=exp.Subquery(this=spec.query_ast.copy()))
    if spec.check_ast is not None:
        return substitute_value_placeholder(spec.check_ast, target_expr)
    l, s, e = _safe_span(target_expr)
    raise UrsinasCompilerError(
        f"Domain '{spec.name}' has no CHECK predicate or query constraint and cannot be checked dynamically.",
        query_str,
        l,
        s,
        e,
    )


def build_domain_hinge_loss_ast(
    target_expr: exp.Expression,
    spec: DomainSpec,
    weight_ast: Optional[exp.Expression] = None,
    query_str: str = "",
) -> exp.Expression:
    """Lower `DOMAIN_LOSS(expr, spec[, weight])` into differentiable `FOL_DOMAIN_HINGE(x, lo, hi, weight)`."""
    if spec.kind != "range" or spec.low_ast is None or spec.high_ast is None:
        l, s, e = _safe_span(target_expr)
        raise UrsinasCompilerError(
            f"DOMAIN_LOSS / differentiable domain penalty requires a range domain (BETWEEN / >= AND <=); "
            f"domain '{spec.name}' has kind '{spec.kind}'.",
            query_str,
            l,
            s,
            e,
        )
    w_node = weight_ast.copy() if weight_ast is not None else exp.Literal.number(1.0)
    return exp.Anonymous(
        this="FOL_DOMAIN_HINGE",
        expressions=[target_expr.copy(), spec.low_ast.copy(), spec.high_ast.copy(), w_node],
    )
