"""Static Union-Find shape unification for `auto` dimensions in UrsinaSQL.

Extends Differentiable Data Independence (DDI) with schema-width independence
while preserving strict backward compatibility for explicit dimensions and
fail-fast diagnostics for ambiguous or conflicting parameter shapes.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, Union
from sqlglot import exp


@dataclass(frozen=True)
class DimVar:
    """Symbolic dimension variable representing an `auto` parameter axis."""

    param_ns: str
    param_name: str
    axis: int
    decl_node: Any = field(default=None, compare=False, repr=False)

    def __repr__(self) -> str:
        return f"auto({self.param_ns}.{self.param_name}[{self.axis}])"


def _raise_compiler_error(message: str, query_str: str, node: Any) -> None:
    """Raise UrsinasCompilerError with source span if available."""
    from .shape_inference import UrsinasCompilerError, get_node_span

    line, col, end_col = get_node_span(node) if node is not None else (None, None, None)
    raise UrsinasCompilerError(message, query_str, line, col, end_col)


def is_auto_dim_expr(expr: Any) -> bool:
    """Return True iff `expr` is an unqualified `auto` identifier."""
    if not isinstance(expr, (exp.Column, exp.Identifier, exp.Var)):
        return False
    if getattr(expr, "table", None):
        return False
    name = getattr(expr, "name", None)
    if not name and hasattr(expr, "this"):
        inner = expr.this
        name = inner.name if hasattr(inner, "name") else (inner if isinstance(inner, str) else "")
    return (name or "").strip().lower() == "auto"


def _is_concrete_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


class DimUnifier:
    """Disjoint-Set Union (Union-Find) solver for `auto` parameter dimensions."""

    def __init__(self) -> None:
        self._parent: Dict[DimVar, DimVar] = {}
        self._value: Dict[DimVar, int] = {}
        self._origin: Dict[DimVar, Any] = {}

    def find(self, var: DimVar) -> DimVar:
        """Find equivalence-class representative with iterative path compression."""
        if var not in self._parent:
            self._parent[var] = var
            return var
        root = var
        while self._parent[root] != root:
            root = self._parent[root]
        curr = var
        while curr != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def resolve(self, dim: Any) -> Union[int, DimVar, None]:
        """Resolve a dimension to a bound concrete int, root DimVar, or None."""
        if isinstance(dim, DimVar):
            root = self.find(dim)
            return self._value.get(root, root)
        if _is_concrete_int(dim):
            return dim
        return dim

    def resolve_shape(self, shape: Optional[Tuple[Any, ...]]) -> Optional[Tuple[Any, ...]]:
        """Resolve all dimensions in a shape tuple."""
        if shape is None:
            return None
        return tuple(self.resolve(d) for d in shape)

    def unify(
        self,
        a: Any,
        b: Any,
        *,
        node: Any,
        query_str: str,
        context_label: str = "Dimension",
    ) -> Union[int, DimVar, None]:
        """Unify two dimension descriptors, validating concrete consistency."""
        ra = self.resolve(a)
        rb = self.resolve(b)

        if ra is None:
            return rb
        if rb is None:
            return ra

        if _is_concrete_int(ra) and ra <= 0:
            _raise_compiler_error(
                f"{context_label} must be a positive integer, got {ra}.",
                query_str,
                node,
            )
        if _is_concrete_int(rb) and rb <= 0:
            _raise_compiler_error(
                f"{context_label} must be a positive integer, got {rb}.",
                query_str,
                node,
            )

        if _is_concrete_int(ra) and _is_concrete_int(rb):
            if ra != rb:
                _raise_compiler_error(
                    f"{context_label} mismatch ({ra} != {rb}).",
                    query_str,
                    node,
                )
            return ra

        if isinstance(ra, DimVar) and _is_concrete_int(rb):
            root = self.find(ra)
            existing = self._value.get(root)
            if existing is not None and existing != rb:
                _raise_compiler_error(
                    f"Conflicting inferred values for {ra}: {existing} != {rb}.",
                    query_str,
                    node,
                )
            self._value[root] = rb
            self._origin.setdefault(root, node)
            return rb

        if isinstance(rb, DimVar) and _is_concrete_int(ra):
            root = self.find(rb)
            existing = self._value.get(root)
            if existing is not None and existing != ra:
                _raise_compiler_error(
                    f"Conflicting inferred values for {rb}: {existing} != {ra}.",
                    query_str,
                    node,
                )
            self._value[root] = ra
            self._origin.setdefault(root, node)
            return ra

        if isinstance(ra, DimVar) and isinstance(rb, DimVar):
            root_a = self.find(ra)
            root_b = self.find(rb)
            if root_a == root_b:
                return self._value.get(root_a, root_a)
            val_a = self._value.get(root_a)
            val_b = self._value.get(root_b)
            if val_a is not None and val_b is not None and val_a != val_b:
                _raise_compiler_error(
                    f"Conflicting inferred values for {ra} and {rb}: {val_a} != {val_b}.",
                    query_str,
                    node,
                )
            self._parent[root_b] = root_a
            if val_a is None and val_b is not None:
                self._value[root_a] = val_b
                self._origin[root_a] = self._origin.get(root_b, node)
            return self._value.get(root_a, root_a)

        return ra


def unify_broadcast_dims(
    unifier: DimUnifier,
    a_shape: Optional[Tuple[Any, ...]],
    b_shape: Optional[Tuple[Any, ...]],
    *,
    node: Any,
    query_str: str,
) -> None:
    """Apply safe broadcast unification rules for elementwise binary ops.

    Rules:
    - Rule E1: A 1D `Tensor(auto)` bias unifies strictly with the trailing
      feature dimension (`shape[-1]`) of the peer tensor (including `1` for
      regression outputs, never `shape[0]` and never falling back to `(1,)`).
    - Rule E2: A rank >= 2 `(N, DimVar)` tensor unifies with a rank >= 2 peer
      trailing dim `D` only when `D > 1` (preventing scalar column masks such
      as `is_real_f` of shape `(None, 1)` from collapsing `DimVar` to `1`).
    - Rule E3: Literal scalars (`None` shape) never constrain `DimVar`.
    """
    if not a_shape or not b_shape:
        return

    ra_shape = unifier.resolve_shape(a_shape)
    rb_shape = unifier.resolve_shape(b_shape)
    assert ra_shape is not None and rb_shape is not None

    # Rule E1: 1D DimVar bias vs peer trailing feature dimension
    if len(ra_shape) == 1 and isinstance(ra_shape[0], DimVar) and len(rb_shape) >= 1:
        db = rb_shape[-1]
        if _is_concrete_int(db) or isinstance(db, DimVar):
            unifier.unify(
                ra_shape[0],
                db,
                node=node,
                query_str=query_str,
                context_label="Broadcast dimensions",
            )
            return

    if len(rb_shape) == 1 and isinstance(rb_shape[0], DimVar) and len(ra_shape) >= 1:
        da = ra_shape[-1]
        if _is_concrete_int(da) or isinstance(da, DimVar):
            unifier.unify(
                rb_shape[0],
                da,
                node=node,
                query_str=query_str,
                context_label="Broadcast dimensions",
            )
            return

    # Rule E2: Rank >= 2 trailing feature dimensions
    if len(ra_shape) >= 2 and len(rb_shape) >= 2:
        da = ra_shape[-1]
        db = rb_shape[-1]
        if isinstance(da, DimVar) and _is_concrete_int(db) and db > 1:
            unifier.unify(
                da,
                db,
                node=node,
                query_str=query_str,
                context_label="Broadcast dimensions",
            )
        elif isinstance(db, DimVar) and _is_concrete_int(da) and da > 1:
            unifier.unify(
                db,
                da,
                node=node,
                query_str=query_str,
                context_label="Broadcast dimensions",
            )
        elif isinstance(da, DimVar) and isinstance(db, DimVar):
            unifier.unify(
                da,
                db,
                node=node,
                query_str=query_str,
                context_label="Broadcast dimensions",
            )


def finalize_auto_shapes(
    unifier: DimUnifier,
    param_shapes_map: Dict[Tuple[str, str], Tuple[Any, ...]],
    query_str: str,
) -> Dict[Tuple[str, str], Tuple[int, ...]]:
    """Resolve every declared parameter shape to concrete positive integers."""
    resolved: Dict[Tuple[str, str], Tuple[int, ...]] = {}
    for (param_ns, param_name), raw_shape in param_shapes_map.items():
        concrete_dims = []
        for axis, dim in enumerate(raw_shape):
            r = unifier.resolve(dim)
            if isinstance(r, DimVar):
                _raise_compiler_error(
                    f"Cannot infer 'auto' dimension {axis} of parameter '{param_ns}.{param_name}': "
                    "under-constrained or unused.",
                    query_str,
                    r.decl_node,
                )
            if not _is_concrete_int(r) or r < 1:
                decl_node = dim.decl_node if isinstance(dim, DimVar) else None
                _raise_compiler_error(
                    f"Invalid dimension {axis} ({r}) for parameter '{param_ns}.{param_name}': "
                    "expected positive integer >= 1.",
                    query_str,
                    decl_node,
                )
            concrete_dims.append(r)
        resolved[(param_ns, param_name)] = tuple(concrete_dims)
    return resolved
