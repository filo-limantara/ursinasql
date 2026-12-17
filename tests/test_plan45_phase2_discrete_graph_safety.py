"""Plan 45 — Phase 2: Discrete / Graph-Safe Verified.

Covers all 7 discrete Tier B Lark grammar rules (`long_typecast_to_str_expr`,
`cast_string_declaration_custom_placeholder`, `value`, `json_value`, `list`,
`dict`, `pair`), crisp `BOOL AT tau` alpha-cuts, crisp boolean logic comparisons,
`DEFINE DOMAIN` / `DEFINE SCHEMA ON`, and discrete `CASE WHEN` / string siblings.

Every query validates raw Lark parsing (`ul.parse_sql(sql)` + `skip_lark=False`)
and proves that discrete projections execute accurately AND never corrupt or detach
the `.grad` of continuous sibling expressions compared against a clean baseline.
"""

from __future__ import annotations

import os

os.environ.setdefault("SOLIDTHON_DISABLE_SANDBOX", "1")
os.environ["URSINA_DEBUG_COVERAGE"] = "1"
os.environ.setdefault(
    "PYTEST_PARSER_TREE_LOG_PATH",
    os.path.join(os.path.dirname(__file__), "sql_coverage_cache.jsonl"),
)

import pandas as pd
import pytest
import torch

import ursina_sql.language as ul
from ursina_sql.executor import URSINASQLConnection, URSINASQLContext
from ursina_torch.conversion import from_pandas
from ursina_torch.dataframe.core import DataFrame


def _compute_clean_continuous_baseline(x_vals: list[list[float]]) -> torch.Tensor:
    """Run clean continuous projection `SELECT (x * 2.5 + 1.0) AS y FROM t` without discrete siblings."""
    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)
    res = conn.execute("SELECT (x * 2.5 + 1.0) AS y FROM t", skip_lark=False).fetchdf()
    res["y"].to_tensor().sum().backward()
    assert x.grad is not None, "Baseline gradient unexpectedly None"
    return x.grad.detach().clone()


def _assert_sibling_grad_parity(x: torch.Tensor, ref_grad: torch.Tensor, label: str) -> None:
    """Assert unbroken non-zero finite sibling gradient matching clean baseline."""
    assert x.grad is not None, f"{label}: sibling x.grad is None (detached!)"
    assert torch.isfinite(x.grad).all(), f"{label}: sibling non-finite grad: {x.grad}"
    assert float(x.grad.abs().sum().item()) > 0.0, f"{label}: sibling zero grad"
    assert torch.allclose(x.grad, ref_grad, atol=1e-6), (
        f"{label}: sibling grad {x.grad} diverged from baseline {ref_grad}"
    )


# ---------------------------------------------------------------------------
# 1. Tier B String Casts (`long_typecast_to_str_expr`, `cast_string_declaration_custom_placeholder`)
# ---------------------------------------------------------------------------

def test_tierB_long_typecast_to_str_sibling_grad_safety():
    """Verify `CAST(x AS STRING)` preserves exact sibling continuous gradients."""
    x_vals = [[1.0], [2.5], [4.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT CAST(x AS STRING) AS s, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, "CAST(x AS STRING)")

    pdf = res.to_pandas()
    assert list(pdf.columns) == ["s", "y"]
    assert len(pdf) == len(x_vals)


def test_tierB_cast_string_custom_placeholder_sibling_grad_safety():
    """Verify `CAST(x AS STRING @fmt)` preserves exact sibling continuous gradients."""
    x_vals = [[1.0], [2.5], [4.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT CAST(x AS STRING @fmt) AS s, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, "CAST(x AS STRING @fmt)")

    pdf = res.to_pandas()
    assert list(pdf.columns) == ["s", "y"]
    assert len(pdf) == len(x_vals)


# ---------------------------------------------------------------------------
# 2. Tier B JSON / NULL Literal Subsystem (`value`, `json_value`, `list`, `dict`, `pair`)
# ---------------------------------------------------------------------------

def test_tierB_null_literal_sibling_grad_safety():
    """Verify `NULL` literal (`value`, `json_value`) preserves sibling continuous gradient."""
    x_vals = [[1.0], [2.0], [3.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT NULL AS n, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    assert torch.isnan(res["n"].to_tensor()).all()
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, "NULL literal")


def test_tierB_null_list_literal_sibling_grad_safety():
    """Verify unspaced `[NULL, NULL]` literal (`list`, `json_value`, `value`) preserves sibling continuous gradient."""
    x_vals = [[1.0], [2.0], [3.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT [NULL, NULL] AS arr, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    assert torch.isnan(res["arr"].to_tensor()).all()
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, "[NULL, NULL] literal")


def test_tierB_null_dict_literal_sibling_grad_safety():
    """Verify `{'k': NULL}` literal (`dict`, `pair`, `json_value`, `value`) preserves sibling continuous gradient."""
    x_vals = [[1.0], [2.0], [3.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = "SELECT {'k': NULL} AS obj, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    assert res.metadata["discrete_literals"]["obj"] == {"k": None}
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, "{'k': NULL} literal")


# ---------------------------------------------------------------------------
# 3. Crisp BOOL Alpha-Cuts Alongside Continuous Sibling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cast_expr,tau",
    [
        ("CAST(score AS BOOL AT 0.5)", 0.5),
        ("score::BOOL AT 0.7", 0.7),
    ],
)
def test_discrete_crisp_bool_alpha_cut_sibling_grad_safety(cast_expr: str, tau: float):
    """Verify crisp `BOOL AT tau` cuts match Python oracle without corrupting sibling continuous grad."""
    x_vals = [[1.0], [2.0], [3.0], [4.0]]
    score_vals = [[0.2], [0.55], [0.75], [0.65]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    score = torch.tensor(score_vals, dtype=torch.float32, requires_grad=True)
    df = DataFrame(data={"score": score, "x": x}, ctx=ctx.ctx)
    df.metadata.setdefault("original_dtypes", {})["score"] = "FUZZYMV"
    ctx.data_frames["t"] = df
    conn = URSINASQLConnection(ctx)

    sql = f"SELECT {cast_expr} AS crisp_b, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()

    pdf = res.to_pandas()
    expected_oracle = [bool(v[0] >= tau) for v in score_vals]
    got_bools = [bool(v) for v in pdf["crisp_b"].tolist()]
    assert got_bools == expected_oracle, f"Expected {expected_oracle}, got {got_bools}"

    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, f"BOOL AT {tau}")
    assert score.grad is None or float(score.grad.abs().sum().item()) == 0.0, (
        f"Crisp BOOL AT {tau} leaked non-zero grad to score: {score.grad}"
    )


# ---------------------------------------------------------------------------
# 4. Crisp Boolean Logic Comparisons Alongside Continuous Sibling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bool_expr,oracle_fn",
    [
        ("a = b", lambda r: float(r["a"] == r["b"])),
        ("a != b", lambda r: float(r["a"] != r["b"])),
        ("a > b", lambda r: float(r["a"] > r["b"])),
        ("a < b", lambda r: float(r["a"] < r["b"])),
        ("(a > 1.5) AND (b < 4.5)", lambda r: float((r["a"] > 1.5) and (r["b"] < 4.5))),
        ("(a > 3.5) OR (b < 1.5)", lambda r: float((r["a"] > 3.5) or (r["b"] < 1.5))),
        ("NOT (a > 2.5)", lambda r: float(not (r["a"] > 2.5))),
        ("ba IMPLIES bb", lambda r: float((not bool(r["ba"])) or bool(r["bb"]))),
        ("ba EQUIVALENT WITH bb", lambda r: float(bool(r["ba"]) == bool(r["bb"]))),
    ],
)
def test_discrete_boolean_logic_ops_sibling_grad_safety(bool_expr: str, oracle_fn):
    """Verify crisp boolean comparisons & IMPLIES/EQUIVALENT WITH preserve sibling autograd."""
    rows = [
        {"a": 1.0, "b": 2.0, "ba": 1, "bb": 1, "x": 1.5},
        {"a": 2.0, "b": 2.0, "ba": 1, "bb": 0, "x": 2.5},
        {"a": 3.0, "b": 1.0, "ba": 0, "bb": 1, "x": 3.5},
        {"a": 4.0, "b": 5.0, "ba": 0, "bb": 0, "x": 4.5},
    ]
    ref_grad = _compute_clean_continuous_baseline([[r["x"]] for r in rows])

    ctx = URSINASQLContext()
    a_t = torch.tensor([[r["a"]] for r in rows], dtype=torch.float32)
    b_t = torch.tensor([[r["b"]] for r in rows], dtype=torch.float32)
    ba_t = torch.tensor([[r["ba"]] for r in rows], dtype=torch.int64)
    bb_t = torch.tensor([[r["bb"]] for r in rows], dtype=torch.int64)
    x_t = torch.tensor([[r["x"]] for r in rows], dtype=torch.float32, requires_grad=True)

    df = DataFrame(
        data={"a": a_t, "b": b_t, "ba": ba_t, "bb": bb_t, "x": x_t},
        ctx=ctx.ctx,
    )
    df.metadata.setdefault("original_dtypes", {})["ba"] = "BOOLEAN"
    df.metadata.setdefault("original_dtypes", {})["bb"] = "BOOLEAN"
    ctx.data_frames["t"] = df
    conn = URSINASQLConnection(ctx)

    sql = f"SELECT {bool_expr} AS cond, (x * 2.5 + 1.0) AS y FROM t"
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()

    expected = [oracle_fn(r) for r in rows]
    got = [float(bool(v)) for v in res["cond"].to_tensor().detach().flatten().tolist()]
    assert got == expected, f"{bool_expr}: expected {expected}, got {got}"

    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x_t, ref_grad, bool_expr)


# ---------------------------------------------------------------------------
# 5. DEFINE DOMAIN & DEFINE SCHEMA ON Constraints Alongside Continuous Sibling
# ---------------------------------------------------------------------------

def test_discrete_define_domain_and_schema_sibling_grad_safety():
    """Verify DEFINE DOMAIN / DEFINE SCHEMA ON and crisp WHERE masking preserve exact sibling gradients."""
    age_vals = [[22.0], [25.0], [45.0], [58.0]]
    x_vals = [[1.0], [2.0], [3.0], [4.0]]

    # Baseline query with equivalent crisp WHERE range filter
    ctx_ref = URSINASQLContext()
    age_ref = torch.tensor(age_vals, dtype=torch.float32)
    x_ref = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx_ref.data_frames["emp"] = DataFrame(data={"age": age_ref, "x": x_ref}, ctx=ctx_ref.ctx)
    conn_ref = URSINASQLConnection(ctx_ref)
    res_ref = conn_ref.execute(
        "SELECT age, (x * 2.5 + 1.0) AS y FROM emp WHERE age >= 30",
        skip_lark=False,
    ).fetchdf()
    res_ref["y"].to_tensor().sum().backward()
    ref_grad = x_ref.grad.detach().clone()

    # Valid domain rows pass schema check and preserve exact sibling gradients under WHERE
    ctx = URSINASQLContext()
    age_t = torch.tensor(age_vals, dtype=torch.float32)
    x_t = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["emp"] = DataFrame(data={"age": age_t, "x": x_t}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql = (
        "WITH DEFINE DOMAIN age_dom AS INT CHECK (VALUE BETWEEN 18 AND 60), "
        "DEFINE SCHEMA ON emp (age age_dom, x FLOAT) "
        "SELECT age, (x * 2.5 + 1.0) AS y FROM emp WHERE age >= 30"
    )
    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    assert res["age"].to_tensor().detach().flatten().tolist() == [0.0, 0.0, 45.0, 58.0]
    assert (
        res["age"].to_tensor().detach().flatten().tolist()
        == res_ref["age"].to_tensor().detach().flatten().tolist()
    )
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x_t, ref_grad, "DEFINE DOMAIN + DEFINE SCHEMA ON")
    assert torch.allclose(x_t.grad.flatten(), torch.tensor([0.0, 0.0, 2.5, 2.5]), atol=1e-6)

    # Out-of-domain rows fail cleanly with DomainViolationError
    ctx_bad = URSINASQLContext()
    age_bad = torch.tensor([[15.0], [25.0], [45.0], [70.0]], dtype=torch.float32)
    x_bad = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx_bad.data_frames["emp"] = DataFrame(data={"age": age_bad, "x": x_bad}, ctx=ctx_bad.ctx)
    conn_bad = URSINASQLConnection(ctx_bad)
    res_bad = conn_bad.execute(sql, skip_lark=False).fetchdf()
    with pytest.raises(ValueError, match="Domain violation on table 'emp'"):
        res_bad["age"].to_tensor()


# ---------------------------------------------------------------------------
# 6. Discrete String Column & Crisp CASE WHEN Branch Alongside Continuous Sibling
# ---------------------------------------------------------------------------

def test_discrete_case_when_and_string_sibling_grad_safety():
    """Verify crisp CASE WHEN and string column pass-through never detach sibling autograd."""
    x_vals = [[1.0], [2.0], [3.0], [4.0]]
    score_vals = [[0.1], [0.5], [0.8], [0.3]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    # 6a. Crisp CASE WHEN over score alongside continuous (x * 2.5 + 1.0)
    ctx = URSINASQLContext()
    x_t = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    score_t = torch.tensor(score_vals, dtype=torch.float32)
    ctx.data_frames["t"] = DataFrame(data={"score": score_t, "x": x_t}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    sql_case = (
        "SELECT CASE WHEN score >= 0.5 THEN 1.0 ELSE 0.0 END AS bucket, "
        "(x * 2.5 + 1.0) AS y FROM t"
    )
    assert ul.parse_sql(sql_case) is not None
    res_case = conn.execute(sql_case, skip_lark=False).fetchdf()
    got_buckets = res_case["bucket"].to_tensor().detach().flatten().tolist()
    assert got_buckets == [0.0, 1.0, 1.0, 0.0]
    res_case["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x_t, ref_grad, "crisp CASE WHEN")

    # 6b. Discrete string pass-through alongside continuous expression on leaf from_pandas DF
    ctx_s = URSINASQLContext()
    df_pd = pd.DataFrame({"label": ["alpha", "beta", "gamma", "delta"], "x": [1.0, 2.0, 3.0, 4.0]})
    df_str = from_pandas(df_pd, ctx_s.ctx, string_strategy="ordinals", optimized=False)
    x_leaf = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    df_x = DataFrame(data={"x": x_leaf}, ctx=ctx_s.ctx)
    ctx_s.data_frames["t_str"] = DataFrame(
        data={"label": df_str["label"], "x": df_x["x"]},
        ctx=ctx_s.ctx,
    )
    conn_s = URSINASQLConnection(ctx_s)

    sql_str = "SELECT label, (x * 2.5 + 1.0) AS y FROM t_str"
    assert ul.parse_sql(sql_str) is not None
    res_str = conn_s.execute(sql_str, skip_lark=False).fetchdf()
    res_str["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x_leaf, ref_grad, "string pass-through sibling")


@pytest.mark.parametrize(
    "sql,expected_str",
    [
        ("SELECT r'hello' AS s, (x * 2.5 + 1.0) AS y FROM t", "hello"),
        ("SELECT b'hello' AS s, (x * 2.5 + 1.0) AS y FROM t", "hello"),
        ("SELECT 'foo' || 'bar' AS s, (x * 2.5 + 1.0) AS y FROM t", "foobar"),
    ],
)
def test_tierB_string_literals_and_concat_sibling_grad_safety(sql: str, expected_str: str):
    """Verify raw/byte/concat string literals (`raw_str_expr`, `byte_str_expr`, `str_concat_expr`) parse and preserve sibling autograd."""
    x_vals = [[1.0], [2.0], [3.0]]
    ref_grad = _compute_clean_continuous_baseline(x_vals)

    ctx = URSINASQLContext()
    x = torch.tensor(x_vals, dtype=torch.float32, requires_grad=True)
    ctx.data_frames["t"] = DataFrame(data={"x": x}, ctx=ctx.ctx)
    conn = URSINASQLConnection(ctx)

    assert ul.parse_sql(sql) is not None
    res = conn.execute(sql, skip_lark=False).fetchdf()
    assert res.to_pandas()["s"].tolist() == [expected_str] * 3
    res["y"].to_tensor().sum().backward()
    _assert_sibling_grad_parity(x, ref_grad, sql)
