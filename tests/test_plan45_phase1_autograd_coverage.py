"""Plan 45 — Phase 1: Parse + Execute + Autograd Verified.

Covers all 10 remaining differentiable (Tier A) untested Lark grammar rules
and upgrades previously forward-only / parse-only continuous, fuzzy, relational,
struct, UDTF, and HOL operators to end-to-end Parse -> Execute -> .backward()
verification (`param.grad is not None`, `torch.isfinite`, `abs().sum() > 0`).

Every query runs with `skip_lark=False` so Lark coverage logs actual rule hits.
"""

from __future__ import annotations

import os
from unittest.mock import patch

os.environ.setdefault("SOLIDTHON_DISABLE_SANDBOX", "1")
os.environ["URSINA_DEBUG_COVERAGE"] = "1"
os.environ.setdefault(
    "PYTEST_PARSER_TREE_LOG_PATH",
    os.path.join(os.path.dirname(__file__), "sql_coverage_cache.jsonl"),
)

import pandas as pd
import pytest
import torch

import ursinas_dbapi as db
import ursina_sql.language as ul
from ursina_sql import ops as ursinasql_ops
from ursina_sql.executor import URSINASQLConnection, URSINASQLContext
from ursina_torch.conversion import from_pandas
from ursina_torch.dataframe.core import DataFrame
from ursinas_core.embeddings.base import MockDeterministicProvider
from ursinas_core.embeddings.registry import ModelRegistry


def _assert_nonzero_finite_grad(param: torch.Tensor, label: str) -> None:
    """Verify unbroken non-zero finite gradient flow onto a leaf tensor/parameter."""
    assert param.grad is not None, f"{label}: param.grad is None (autograd detached)"
    assert torch.isfinite(param.grad).all(), f"{label}: non-finite gradient: {param.grad}"
    grad_norm = float(param.grad.abs().sum().item())
    assert grad_norm > 0.0, f"{label}: zero gradient magnitude (grad={param.grad})"


def _backward_model_and_check_params(model) -> None:
    """Run one forward + backward pass on a compiled UrsinaModel and verify all params."""
    params = [p for p in model.parameters() if p.requires_grad]
    assert params, "Expected at least one trainable Optimized Tensor parameter"
    model.zero_grad()
    out = model()
    if isinstance(out, tuple):
        out = out[0]
    if isinstance(out, DataFrame):
        out_t = out.to_tensor()
    elif isinstance(out, torch.Tensor):
        out_t = out
    else:
        raise AssertionError(f"Unexpected model output type: {type(out)}")
    assert out_t.requires_grad, "Compiled model output does not require_grad"
    loss = out_t.sum()
    loss.backward()
    for idx, p in enumerate(params):
        _assert_nonzero_finite_grad(p, f"model.param[{idx}]")


# ---------------------------------------------------------------------------
# 1. Tier A Lark Rules (Remaining 10 Differentiable Rules)
# ---------------------------------------------------------------------------

def test_tierA_short_typecast_to_float_expr():
    """Verify `x::FLOAT` (`short_typecast_to_float_expr`) preserves autograd."""
    ctx = URSINASQLContext()
    x = torch.tensor([[0.25], [0.75], [1.5], [-0.4]], dtype=torch.float32, requires_grad=True)
    ctx.register("tbl", x)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT (tbl::FLOAT * 2.5 + tbl::FLOAT) AS y FROM tbl"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    res.to_tensor().sum().backward()
    _assert_nonzero_finite_grad(x, "short_typecast_to_float_expr")


def test_tierA_cast_fuzzy_declaration_custom_placeholder():
    """Verify `CAST(x AS FUZZY @0.5)` (`cast_fuzzy_declaration_custom_placeholder`) parses, runs, and backprops."""
    ctx = URSINASQLContext()
    x = torch.tensor([[-1.2], [0.0], [0.9], [2.1]], dtype=torch.float32, requires_grad=True)
    ctx.register("tbl", x)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT CAST(tbl AS FUZZY @0.5) AS f FROM tbl"
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, "CAST(tbl AS FUZZY @0.5) output lost requires_grad"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(x, "cast_fuzzy_declaration_custom_placeholder")


def test_tierA_hol_family_quant_fn():
    """Verify `FOR ALL (FUNCTION F IN (...) : ...)` (`hol_family_quant_fn`) executes and trains via autograd."""
    df_abox = pd.DataFrame({
        "c1": [0.8, 0.2, 0.9, 0.1],
        "c2": [0.7, 0.6, 0.1, 0.9],
    })
    sql = """
    CONFIG {
        model_mode = 'train',
        loss_id = 'loss_calc',
        logic_mode = 'product',
        optimizer = 'adamw',
        lr = 0.05,
        epochs = 2,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1) w,
        Optimized Tensor(1) b
    ),
    DEFINE FUNCTION F1(x FLOAT) RETURNS FUZZY AS (sigmoid(x * p.w + p.b)),
    DEFINE FUNCTION F2(x FLOAT) RETURNS FUZZY AS (sigmoid(x * p.w + p.b + 0.2)),
    eval_hol AS (
        SELECT
            FOR ALL (FUNCTION F IN (F1, F2) : F(a.c1)) AS fam_forall,
            THERE EXISTS (FUNCTION R IN (F1, F2) : R(a.c2)) AS fam_exists
        FROM abox a
    ),
    loss_calc AS (
        SELECT mean((1.0 - fam_forall::FLOAT) + (1.0 - fam_exists::FLOAT)) AS loss_calc FROM eval_hol
    )
    SELECT eval_hol.fam_forall::FLOAT + eval_hol.fam_exists::FLOAT AS total_sat FROM eval_hol
    """
    conn = db.connect(":memory:")
    try:
        conn.register("abox", df_abox)
        cur = conn.cursor()
        cur.execute(sql, skip_lark=False)
        model = cur.get_dataframe()
        _backward_model_and_check_params(model)
    finally:
        conn.close()


def test_tierA_negation_fuzzy_logic():
    """Verify unparenthesized `NOT a IS high` (`negation_fuzzy_logic`) parses, executes, and backprops."""
    ctx = URSINASQLContext()
    a_t = torch.tensor([[0.2], [0.5], [0.9]], dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"a": a_t}, ctx=ctx.ctx)
    ctx.data_frames["ftbl"] = df

    conn = URSINASQLConnection(ctx)
    # Unparenthesized `NOT a IS high` hits `negation_fuzzy_logic: kword_not fuzzy_logic_expr1`
    sql = "WITH FUZZY SETS (high AS GAUSSMF(sigma=0.35, c=0.7)) SELECT NOT a IS high AS neg_res FROM ftbl"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, "NOT a IS high detached gradient"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(a_t, "negation_fuzzy_logic[a]")


def _grad_preserving_dummy_similarity(column_data, target_str, weight=1.0, column_labels=None):
    """Deterministic differentiable similarity mock preserving leaf tensor autograd."""
    if isinstance(column_data, torch.Tensor):
        base = torch.sigmoid(column_data.float())
        if isinstance(target_str, torch.Tensor):
            tgt = torch.sigmoid(target_str.float())
            return torch.clamp(1.0 - torch.abs(base - tgt), 0.0, 1.0)
        shift = 0.25 if "t1" in str(target_str) else -0.25
        return torch.sigmoid(column_data.float() + shift) * float(weight)
    return torch.full((len(column_data), 1), 0.65, dtype=torch.float32)


@pytest.mark.parametrize(
    "sql,needs_b",
    [
        # Hits llm_negation_str_cmp_expr + llm_str_cmp_expr_compound + llm_str_cmp_clause1
        ("SELECT NOT src IS SIMILAR TO 't1' AS out_col FROM sim_tbl", False),
        # Hits llm_binary_str_cmp_expr + llm_fuzzy_operator + llm_str_cmp_clause1 + llm_str_cmp_clause2
        ("SELECT src IS SIMILAR TO 't1' AND other IS SIMILAR TO 't2' AS out_col FROM sim_tbl", True),
        ("SELECT src IS SIMILAR TO 't1' OR other IS SIMILAR TO 't2' AS out_col FROM sim_tbl", True),
        ("SELECT src IS SIMILAR TO 't1' IMPLIES other IS SIMILAR TO 't2' AS out_col FROM sim_tbl", True),
        ("SELECT src IS SIMILAR TO 't1' IFF other IS SIMILAR TO 't2' AS out_col FROM sim_tbl", True),
    ],
)
def test_tierA_llm_compound_fuzzy_string_predicates(sql: str, needs_b: bool):
    """Verify compound `IS SIMILAR TO` rules (`NOT`, `AND`, `OR`, `IMPLIES`, `IFF`) parse, run, and backprop."""
    ctx = URSINASQLContext()
    src_t = torch.tensor([[0.2], [0.7], [-0.4], [1.1]], dtype=torch.float32, requires_grad=True)
    other_t = torch.tensor([[0.8], [-0.3], [0.5], [0.1]], dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"src": src_t, "other": other_t}, ctx=ctx.ctx)
    ctx.data_frames["sim_tbl"] = df

    conn = URSINASQLConnection(ctx)
    with patch("ursina_sql.embeddings.compute_similarity", side_effect=_grad_preserving_dummy_similarity):
        res = conn.execute(sql, skip_lark=False).fetchdf()
        out_t = res.to_tensor()
        assert out_t.requires_grad, f"{sql} detached gradient"
        out_t.sum().backward()

    _assert_nonzero_finite_grad(src_t, f"llm_compound[src]: {sql}")
    if needs_b:
        _assert_nonzero_finite_grad(other_t, f"llm_compound[other]: {sql}")


# ---------------------------------------------------------------------------
# 2. Forward-Only Relational, Struct, HOL, Fuzzy, UDTF Suites -> Autograd
# ---------------------------------------------------------------------------

def _make_leaf_continuous_conn():
    """Create a URSINASQLConnection with leaf-tensor continuous columns preserving autograd."""
    ctx = URSINASQLContext()
    v1 = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    v2 = torch.tensor(
        [[8.0], [3.0], [6.0], [1.0], [7.0], [2.0], [5.0], [4.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    df = DataFrame(data={"val1": v1, "val2": v2}, ctx=ctx.ctx)
    ctx.data_frames["t"] = df
    return URSINASQLConnection(ctx), v1, v2


@pytest.mark.parametrize(
    "sql,expected_rows,slice_kind",
    [
        ("SELECT TOP 3 (val1 * 2.0 + val2) AS y FROM t", 3, "top"),
        ("SELECT BOTTOM 3 (val1 * 2.0 + val2) AS y FROM t", 3, "bottom"),
        ("SELECT (val1 * 2.0 + val2) AS y FROM t LIMIT 4", 4, "limit"),
    ],
)
def test_forward_upgraded_top_bottom_limit(sql: str, expected_rows: int, slice_kind: str):
    """Verify TOP, BOTTOM, and LIMIT preserve non-zero finite gradients on active retained rows."""
    conn, v1, v2 = _make_leaf_continuous_conn()
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.shape[0] == expected_rows
    assert out_t.requires_grad, f"{sql}: output detached"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(v1, f"{sql} [v1]")
    _assert_nonzero_finite_grad(v2, f"{sql} [v2]")
    if slice_kind in ("top", "limit"):
        assert float(v1.grad[:expected_rows].abs().sum().item()) > 0.0
        assert float(v1.grad[expected_rows:].abs().sum().item()) == 0.0
    elif slice_kind == "bottom":
        assert float(v1.grad[-expected_rows:].abs().sum().item()) > 0.0
        assert float(v1.grad[:-expected_rows].abs().sum().item()) == 0.0


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT (val1 * 1.5 + val2 * 0.5) AS y FROM t CHUNK SIZE 3",
        "SELECT (val1 * 1.5 + val2 * 0.5) AS y FROM t WHERE val2 > 3.5 CHUNK SIZE 3",
    ],
)
def test_forward_upgraded_chunk_and_chunk_where(sql: str):
    """Verify CHUNK SIZE and WHERE ... CHUNK SIZE backpropagate cleanly."""
    conn, v1, v2 = _make_leaf_continuous_conn()
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, f"{sql}: output detached"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(v1, f"{sql} [v1]")
    _assert_nonzero_finite_grad(v2, f"{sql} [v2]")


def _make_optimized_continuous_conn():
    """Create a memory DB connection with an optimized continuous DataFrame retaining leaf grad."""
    conn = db.connect(":memory:")
    pd_df = pd.DataFrame({
        "val1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "val2": [8.0, 3.0, 6.0, 1.0, 7.0, 2.0, 5.0, 4.0],
        "cat": ["A", "B", "A", "B", "A", "B", "A", "B"],
    })
    df = from_pandas(pd_df, conn._context.ctx, string_strategy="embeddings", optimized=True)
    df._data_tensor.requires_grad_(True)
    df._data_tensor.retain_grad()
    conn.register("t", df)
    return conn, df


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t",
        "SELECT t.* FROM t",
        "SELECT * EXCEPT(cat) FROM t",
    ],
)
def test_forward_upgraded_select_star(sql: str):
    """Verify SELECT *, t.*, and * EXCEPT(...) retain autograd through tensor columns."""
    conn, df = _make_optimized_continuous_conn()
    try:
        cur = conn.cursor()
        cur.execute(sql, skip_lark=False)
        res = cur.get_dataframe()
        out_t = res.to_tensor()
        assert out_t.requires_grad, f"{sql}: output detached"
        out_t[:, :2].sum().backward()
        _assert_nonzero_finite_grad(df._data_tensor, sql)
    finally:
        conn.close()


def test_forward_upgraded_struct_projection():
    """Verify CAST(... AS STRUCT(...)) and struct field access maintain unbroken autograd."""
    ctx = URSINASQLContext()
    h1 = torch.randn(16, 10, dtype=torch.float32, requires_grad=True)
    ctx.register("tbl_struct", h1)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT CAST(tbl_struct AS STRUCT(pose[2], color[6], cls[2])), tbl_struct.color FROM tbl_struct"
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, "STRUCT projection detached gradient"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(h1, "STRUCT projection")


def test_forward_upgraded_hol_generics_and_returns_table():
    """Verify generic <T> and RETURNS TABLE combinators propagate gradients to Optimized Tensor params."""
    df_items = pd.DataFrame({
        "id": [1.0, 2.0, 3.0, 4.0],
        "val": [2.0, 12.0, 20.0, 5.0],
    })
    sql = """
    CONFIG {
        model_mode = 'train',
        loss_id = 'loss_calc',
        optimizer = 'adamw',
        lr = 0.05,
        epochs = 2,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1) w,
        Optimized Tensor(1) b
    ),
    DEFINE TYPE T,
    DEFINE FUNCTION Identity<T>(x T) RETURNS T AS (x),
    DEFINE FUNCTION FilterItems(R TABLE, pred PREDICATE(FLOAT)) RETURNS TABLE AS (
        SELECT id, val FROM R WHERE pred(R.val)
    ),
    DEFINE FUNCTION TransformRel(R TABLE, fn FUNCTION(FLOAT) RETURNS FLOAT) RETURNS TABLE AS (
        SELECT id, fn(val) AS out_val FROM R
    ),
    scored AS (
        SELECT Identity(tr.id) AS id, Identity(tr.out_val) AS y
        FROM TransformRel(
            FilterItems(Items, LAMBDA (v) -> v > 10.0),
            LAMBDA (x) -> x * p.w + p.b
        ) tr
    ),
    loss_calc AS (
        SELECT mean((scored.y - 5.0) ** 2) AS loss_calc FROM scored
    )
    SELECT scored.y FROM scored
    """
    conn = db.connect(":memory:")
    try:
        conn.register("Items", df_items)
        cur = conn.cursor()
        cur.execute(sql, skip_lark=False)
        model = cur.get_dataframe()
        _backward_model_and_check_params(model)
    finally:
        conn.close()


@pytest.mark.parametrize(
    "sql",
    [
        "WITH FUZZY SETS (high AS GAUSSMF(sigma=0.35, c=0.7)) SELECT a IS high AS y FROM ftbl",
        "WITH FUZZY SETS (high AS GAUSSMF(sigma=0.35, c=0.7)) SELECT a IS NOT high AS y FROM ftbl",
    ],
)
def test_forward_upgraded_fuzzy_set_is_is_not(sql: str):
    """Verify fuzzy set IS / IS NOT propagate non-zero finite gradients to continuous operand."""
    ctx = URSINASQLContext()
    a_t = torch.tensor([[0.2], [0.5], [0.9]], dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"a": a_t}, ctx=ctx.ctx)
    ctx.data_frames["ftbl"] = df

    conn = URSINASQLConnection(ctx)
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, f"{sql}: output detached"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(a_t, f"fuzzy_set_matrix[a]: {sql}")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a AND b AS y FROM ftbl",
        "SELECT a AND::EINSTEIN b AS y FROM ftbl",
        "SELECT a OR b AS y FROM ftbl",
        "SELECT a IMPLIES b AS y FROM ftbl",
        "SELECT a IFF b AS y FROM ftbl",
    ],
)
def test_forward_upgraded_fuzzy_operator_matrix(sql: str):
    """Verify every fuzzy binary operator propagates non-zero finite gradients to both operands."""
    ctx = URSINASQLContext()
    a_t = torch.tensor([[0.2], [0.7], [0.4]], dtype=torch.float32, requires_grad=True)
    b_t = torch.tensor([[0.8], [0.3], [0.6]], dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"a": a_t, "b": b_t}, ctx=ctx.ctx)
    df.metadata.setdefault("original_dtypes", {})["a"] = "FUZZYMV"
    df.metadata.setdefault("original_dtypes", {})["b"] = "FUZZYMV"
    ctx.data_frames["ftbl"] = df

    conn = URSINASQLConnection(ctx)
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, f"{sql}: output detached"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(a_t, f"fuzzy_matrix[a]: {sql}")
    _assert_nonzero_finite_grad(b_t, f"fuzzy_matrix[b]: {sql}")


def test_forward_upgraded_offline_search_udtf_autograd():
    """Verify offline search() UDTF retrieval scores combine differentiably with Optimized Tensor params."""
    ModelRegistry.clear()
    ModelRegistry.register(
        "p45-mock",
        MockDeterministicProvider(model_name="p45-mock", vector_dim=32),
        is_default=True,
    )
    df_docs = pd.DataFrame([
        {"id": 1.0, "title": "PCI Express Error", "body": "Hardware bus error 404-X controller."},
        {"id": 2.0, "title": "Router VLAN Guide", "body": "Switch VLAN setup TX-8900."},
        {"id": 3.0, "title": "Dock Policy", "body": "Cold-chain dock dispatch rules."},
    ])
    sql = """
    CONFIG {
        model_mode = 'train',
        loss_id = 'loss_calc',
        optimizer = 'adamw',
        lr = 0.05,
        epochs = 2,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1) w,
        Optimized Tensor(1) b
    ),
    retrieved AS (
        SELECT _similarity_score * p.w + p.b AS weighted_score
        FROM search(tech_docs, query='hardware bus error 404-X', model_name='p45-mock', top_k=2)
    ),
    loss_calc AS (
        SELECT mean((retrieved.weighted_score - 1.0) ** 2) AS loss_calc FROM retrieved
    )
    SELECT retrieved.weighted_score FROM retrieved
    """
    conn = db.connect(":memory:")
    try:
        conn.register("tech_docs", df_docs)
        cur = conn.cursor()
        cur.execute(sql, skip_lark=False)
        model = cur.get_dataframe()
        _backward_model_and_check_params(model)
    finally:
        ModelRegistry.clear()
        conn.close()


def test_forward_upgraded_plan27_array_slice_and_udf():
    """Verify Plan 27 array slice access (`vec[0:3]`) and custom registered UDF preserve autograd."""
    @ursinasql_ops.register("P45_SCALE_SQUARE")
    def _p45_scale_square(x: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
        return (x * scale) ** 2

    ctx = URSINASQLContext()
    vec_t = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 3.0, 4.0, 5.0, 6.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    ctx.register("vec_tbl", vec_t)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT P45_SCALE_SQUARE(vec_tbl[0:3]) AS sliced_sq FROM vec_tbl"
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, "Plan 27 array slice + UDF detached gradient"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(vec_t, "plan27_slice_and_udf")
    assert float(vec_t.grad[:, 0:3].abs().sum().item()) > 0.0


def test_tierA_llm_similarity_weight_clause():
    """Verify `WEIGHT <expr>` on `IS SIMILAR TO` parses, executes, and backprops."""
    ctx = URSINASQLContext()
    src_t = torch.tensor([[0.2], [0.7], [-0.4], [1.1]], dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"src": src_t}, ctx=ctx.ctx)
    ctx.data_frames["sim_tbl"] = df

    conn = URSINASQLConnection(ctx)
    sql = "SELECT src IS SIMILAR TO 't1' WEIGHT 0.5 AS out_col FROM sim_tbl"
    assert ul.parse_sql(sql) is not None
    with patch("ursina_sql.embeddings.compute_similarity", side_effect=_grad_preserving_dummy_similarity):
        res = conn.execute(sql, skip_lark=False).fetchdf()
        out_t = res.to_tensor()
        assert out_t.requires_grad, "WEIGHT clause detached gradient"
        out_t.sum().backward()

    _assert_nonzero_finite_grad(src_t, "llm_str_match_weight[src]")


def test_tierA_left_join_autograd():
    """Verify `LEFT JOIN` (`left_join_clause`) preserves non-zero finite gradients on joined tensors."""
    ctx = URSINASQLContext()
    id1 = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32)
    x_t = torch.tensor([[2.0], [4.0], [6.0]], dtype=torch.float32, requires_grad=True)
    id2 = torch.tensor([[1.0], [2.0], [4.0]], dtype=torch.float32)
    y_t = torch.tensor([[1.5], [3.0], [5.0]], dtype=torch.float32, requires_grad=True)

    ctx.data_frames["t1"] = DataFrame(data={"id": id1, "x": x_t}, ctx=ctx.ctx)
    ctx.data_frames["t2"] = DataFrame(data={"id": id2, "y": y_t}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT a.x + b.y AS z FROM t1 a LEFT JOIN t2 b ON a.id = b.id"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    out_t = res.to_tensor()
    assert out_t.requires_grad, "LEFT JOIN detached gradient"
    out_t.sum().backward()
    _assert_nonzero_finite_grad(x_t, "left_join[x]")
    _assert_nonzero_finite_grad(y_t, "left_join[y]")


def test_tierA_linear_and_module_decl_autograd():
    """Verify `Module(...)` and `Linear(...)` parameter declarations train and backpropagate."""
    torch.manual_seed(42)
    df_x = pd.DataFrame({
        "x1": [0.5, 1.0, -0.5, 2.0],
        "x2": [1.0, -1.0, 0.5, 0.25],
    })
    ext_fc1 = torch.nn.Linear(2, 4)
    sql = """
    CONFIG {
        model_mode = 'train',
        loss_id = 'loss_calc',
        optimizer = 'adamw',
        lr = 0.05,
        epochs = 2,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Inplace Module(init_val='ext_fc1') fc1,
        Optimized Linear(4, 1, bias=True) fc2
    ),
    h1 AS (
        SELECT tanh(p.fc1(features(df_x))) AS h FROM df_x
    ),
    out_q AS (
        SELECT p.fc2(h1.h) AS y FROM h1
    ),
    loss_calc AS (
        SELECT mean((out_q.y - 1.0) ** 2) AS loss_calc FROM out_q
    )
    SELECT out_q.y FROM out_q
    """
    assert ul.parse_sql(sql) is not None
    conn = db.connect(":memory:")
    try:
        conn.register("df_x", df_x)
        conn.register("ext_fc1", ext_fc1)
        cur = conn.cursor()
        cur.execute(sql, skip_lark=False)
        model = cur.get_dataframe()
        _backward_model_and_check_params(model)
    finally:
        conn.close()
