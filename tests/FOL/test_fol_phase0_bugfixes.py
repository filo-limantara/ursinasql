"""Plan 43 Phase 0 Tests — Foundational Bug Fixes (BUG-01, BUG-02) & Residuated FOL Semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import ursinas_dbapi as db
from ursina_sql import ops
from ursina_sql.executor import URSINASQLContext, _validate_generated_code
from ursina_sql.fol_types import (
    TNormKind,
    fol_and,
    fol_cast_to_bool,
    fol_cast_to_fuzzy,
    fol_iff,
    fol_implies,
    fol_not,
    fol_or,
    fol_smooth_cmp,
    parse_logic_mode,
)
from ursina_torch.dataframe.core import DataFrame


def _run_sql_tensor(sql: str, df: DataFrame) -> torch.Tensor:
    ctx = URSINASQLContext()
    df_copy = DataFrame(data={c: df.select([c]).to_tensor() for c in df.cols}, ctx=ctx.ctx)
    if getattr(df, "metadata", None):
        df_copy.metadata = df.metadata.copy()
    ctx.data_frames["t"] = df_copy
    conn = ctx.connect()
    try:
        res = conn.execute(sql, skip_lark=True)
        code = res.get_sql_code()
        if code:
            _validate_generated_code(code)
        out = res.fetchdf().to_tensor()
        return out.detach().cpu()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 1. Mathematical Invariants of Residuated Logic Primitives (`fol_types.py`)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", [TNormKind.PRODUCT, TNormKind.LUKASIEWICZ, TNormKind.GODEL])
def test_conservative_extension_and_graded_modus_ponens(mode: TNormKind) -> None:
    """Every residuated t-norm matches Classical Boolean FOL on {0,1} and satisfies Modus Ponens on [0,1]."""
    crisp_a = torch.tensor([0.0, 0.0, 1.0, 1.0])
    crisp_b = torch.tensor([0.0, 1.0, 0.0, 1.0])
    bool_a = crisp_a.bool()
    bool_b = crisp_b.bool()

    assert torch.allclose(fol_and(crisp_a, crisp_b, mode), (bool_a & bool_b).float())
    assert torch.allclose(fol_or(crisp_a, crisp_b, mode), (bool_a | bool_b).float())
    assert torch.allclose(fol_not(crisp_a, mode), (~bool_a).float())
    assert torch.allclose(fol_implies(crisp_a, crisp_b, mode), ((~bool_a) | bool_b).float())
    assert torch.allclose(fol_iff(crisp_a, crisp_b, mode), (bool_a == bool_b).float())

    # Graded Modus Ponens theorem: v(P) AND_T v(P =>_T Q) <= v(Q)
    rng = np.random.default_rng(42)
    p = torch.tensor(rng.uniform(0.0, 1.0, size=500), dtype=torch.float32)
    q = torch.tensor(rng.uniform(0.0, 1.0, size=500), dtype=torch.float32)
    imp = fol_implies(p, q, mode)
    mp_lhs = fol_and(p, imp, mode)
    assert bool(torch.all(mp_lhs <= q + 1e-6).item())


def test_lnc_lem_and_alpha_cut_behavior() -> None:
    """Verify Lukasiewicz LNC/LEM, Product non-zero LNC, alpha-cut non-commutativity, and ops.reset() safety."""
    p = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)
    assert torch.allclose(fol_and(p, fol_not(p), "lukasiewicz"), torch.zeros_like(p))
    assert torch.allclose(fol_or(p, fol_not(p), "lukasiewicz"), torch.ones_like(p))
    # Product LNC fails at 0.5 (expected fuzzy behavior: 0.5 * 0.5 = 0.25)
    assert torch.isclose(fol_and(torch.tensor(0.5), fol_not(torch.tensor(0.5)), "product"), torch.tensor(0.25))

    # Alpha-cut (0.5): Product 0.7 * 0.7 = 0.49 -> False; Godel min(0.7, 0.7) = 0.7 -> True
    a, b = torch.tensor(0.7), torch.tensor(0.7)
    assert not bool(fol_cast_to_bool(fol_and(a, b, "product"), 0.5, explicit_threshold=True).item())
    assert bool(fol_cast_to_bool(fol_and(a, b, "godel"), 0.5, explicit_threshold=True).item())

    # BUG-02 counterexample: 0.01 != 0 must NOT become True under float -> BOOL cast
    vals = torch.tensor([0.0, 0.01, 0.49, 0.50, 0.69, 0.71], dtype=torch.float32)
    assert fol_cast_to_bool(vals, 0.5).tolist() == [False, False, False, True, True, True]
    assert fol_cast_to_bool(vals, 0.7, explicit_threshold=True).tolist() == [False, False, False, False, False, True]
    assert fol_cast_to_bool(torch.tensor([0, 1, 2], dtype=torch.int32)).tolist() == [False, True, True]

    # Smooth comparison monotonicity & validation
    xs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, requires_grad=True)
    sm = fol_smooth_cmp(xs, 2.0, "gt", tau=0.2)
    assert torch.isclose(sm[1], torch.tensor(0.5))
    assert float(sm[2]) > float(sm[1]) > float(sm[0])
    sm.sum().backward()
    assert xs.grad is not None and bool(torch.all(xs.grad > 0).item())
    with pytest.raises(ValueError, match="tau must be > 0"):
        fol_smooth_cmp(xs, 2.0, "gt", tau=0.0)

    # ops.reset() must preserve built-in FOL ops (and restore pre-existing user ops afterwards)
    saved_ops = dict(ops._OP_REGISTRY)
    try:
        ops.reset()
        assert ops.is_registered("FOL_IMPLIES_PRODUCT")
        assert ops.is_registered("FOL_CAST_BOOL_AT")
    finally:
        ops._OP_REGISTRY.update(saved_ops)


# ---------------------------------------------------------------------------
# 2. BUG-01: End-to-End SQL IMPLIES / EQUIVALENT WITH / IFF on BOOL & FUZZY
# ---------------------------------------------------------------------------
def test_bug01_crisp_boolean_and_fuzzy_implies_iff_e2e() -> None:
    """Verify BUG-01 fix: crisp BOOL and float [0,1] FUZZY IMPLIES / EQUIVALENT / IFF work without crashing."""
    ctx = URSINASQLContext()
    df_bool = DataFrame(
        data={
            "a": torch.tensor([[0], [0], [1], [1]], dtype=torch.bool),
            "b": torch.tensor([[0], [1], [0], [1]], dtype=torch.bool),
        },
        ctx=ctx.ctx,
    )
    df_bool.metadata.setdefault("original_dtypes", {}).update({"a": "BOOLEAN", "b": "BOOLEAN"})

    out_imp = _run_sql_tensor("SELECT a IMPLIES b AS r FROM t", df_bool).view(-1)
    out_iff = _run_sql_tensor("SELECT a IFF b AS r FROM t", df_bool).view(-1)
    out_eqw = _run_sql_tensor("SELECT a EQUIVALENT WITH b AS r FROM t", df_bool).view(-1)
    assert out_imp.bool().tolist() == [True, True, False, True]
    assert out_iff.bool().tolist() == [True, False, False, True]
    assert out_eqw.bool().tolist() == [True, False, False, True]

    # Float [0, 1] FUZZY tensors (previously crashed with bitwise_not on Float!)
    df_f = DataFrame(
        data={
            "a": torch.tensor([[0.8], [0.2], [0.9]], dtype=torch.float32),
            "b": torch.tensor([[0.4], [0.7], [0.9]], dtype=torch.float32),
            "c": torch.tensor([[0.3], [0.9], [0.6]], dtype=torch.float32),
        },
        ctx=ctx.ctx,
    )
    df_f.metadata.setdefault("original_dtypes", {}).update({"a": "FUZZYMV", "b": "FUZZYMV", "c": "FUZZYMV"})

    for mode_str, expected_imp in [
        ("product", [0.5, 1.0, 1.0]),
        ("lukasiewicz", [0.6, 1.0, 1.0]),
        ("godel", [0.4, 1.0, 1.0]),
    ]:
        res_imp = _run_sql_tensor(f"CONFIG {{ logic_mode = '{mode_str}' }} SELECT a IMPLIES b AS r FROM t", df_f).view(-1)
        assert torch.allclose(res_imp, torch.tensor(expected_imp), atol=1e-5)

    # Chaining (a IMPLIES b) AND (b IMPLIES c) and NOT (a IFF b) passes _check_fuzzy_op
    chained = _run_sql_tensor(
        "CONFIG { logic_mode = 'lukasiewicz' } SELECT (a IMPLIES b) AND (b IMPLIES c) AS c1, NOT (a IFF b) AS c2 FROM t",
        df_f,
    )
    assert chained.shape == (3, 2)
    assert bool(torch.all((chained >= 0.0) & (chained <= 1.0)).item())

    # Invalid logic_mode raises cleanly
    with pytest.raises((ValueError, Exception), match="Unsupported logic_mode"):
        _run_sql_tensor("CONFIG { logic_mode = 'invalid_logic' } SELECT a IMPLIES b AS r FROM t", df_f)


@pytest.mark.parametrize("logic_mode", ["product", "lukasiewicz"])
def test_bug01_differentiable_fuzzy_implies_training_e2e(logic_mode: str) -> None:
    """Train Optimized Tensor neural predicates purely via differentiable FUZZY IMPLIES loss."""
    torch.manual_seed(42)
    X = torch.tensor([[-2.0], [-1.0], [1.0], [2.0]], dtype=torch.float32)
    sql = f"""
    CONFIG {{
        model_mode = 'train', loss_id = 'loss_calc',
        logic_mode = '{logic_mode}', optimizer = 'adamw', lr = 0.25, epochs = 35,
        compile_model = False, auto_scale = False
    }}
    with parameters p as (
        Optimized Tensor(1, 1, init='zeros') w1,
        Optimized Tensor(1, 1, init='zeros') w2
    ),
    preds as (
        select
            sigmoid(matmul(features(x), p.w1) - 0.5) as a,
            sigmoid(matmul(features(x), p.w2) + 0.5) as b
        from df_x x
    ),
    forward as (
        select (preds.a IMPLIES preds.b) as rule_sat from preds
    ),
    loss_calc as (
        select 1.0 - mean(forward.rule_sat) + 0.001 * mean((p.w1 - 1.0) ** 2 + (p.w2 - 1.5) ** 2) as loss_calc
        from forward
    )
    select * from forward
    """
    conn = db.connect(":memory:")
    try:
        conn.register("df_x", pd.DataFrame({"x0": X[:, 0].numpy()}))
        cur = conn.cursor()
        cur.execute(sql, skip_lark=True)
        model = cur.get_dataframe()
        code = cur.get_sql_code() or model._generated_code
        _validate_generated_code(code)
        assert model.loss_history[-1] < model.loss_history[0]
        model.eval()
        with torch.no_grad():
            sat = model(df_x=pd.DataFrame({"x0": X[:, 0].numpy()})).detach().cpu()
        assert float(sat.mean().item()) > 0.90
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 3. BUG-02: End-to-End CAST(... AS FUZZY), Smooth Comparison AT tau, & BOOL Alpha-Cut
# ---------------------------------------------------------------------------
def test_bug02_fuzzy_bool_casts_and_smooth_cmp_e2e() -> None:
    """Verify CAST(... AS FUZZY), (x > c)::FUZZY@tau, and CAST(f AS BOOL AT tau)."""
    ctx = URSINASQLContext()
    df = DataFrame(
        data={
            "flag": torch.tensor([[0], [1], [0], [1]], dtype=torch.bool),
            "x": torch.tensor([[1.0], [2.0], [2.5], [3.0]], dtype=torch.float32),
            "f": torch.tensor([[0.0], [0.01], [0.69], [0.71]], dtype=torch.float32),
        },
        ctx=ctx.ctx,
    )
    df.metadata.setdefault("original_dtypes", {}).update({"flag": "BOOLEAN", "x": "FLOAT", "f": "FUZZYMV"})

    # BOOL -> FUZZY lossless widening + arithmetic legality via CAST
    out_widen = _run_sql_tensor(
        "SELECT CAST(flag AS FUZZY) AS f1, flag::FUZZY AS f2, (flag::FUZZY) IMPLIES f AS f3 FROM t",
        df,
    )
    assert torch.allclose(out_widen[:, 0], torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert torch.allclose(out_widen[:, 1], torch.tensor([0.0, 1.0, 0.0, 1.0]))
    assert torch.allclose(out_widen[:, 2], torch.tensor([1.0, 0.01, 1.0, 0.71]), atol=1e-5)

    # Smooth comparison (x > 2.0)::FUZZY AT 0.2 and @0.2
    out_sm1 = _run_sql_tensor("SELECT CAST(x > 2.0 AS FUZZY AT 0.2) AS s FROM t", df).view(-1)
    out_sm2 = _run_sql_tensor("SELECT (x > 2.0)::FUZZY@0.2 AS s FROM t", df).view(-1)
    expected_sm = torch.sigmoid((torch.tensor([1.0, 2.0, 2.5, 3.0]) - 2.0) / 0.2)
    assert torch.allclose(out_sm1, expected_sm, atol=1e-5)
    assert torch.allclose(out_sm2, expected_sm, atol=1e-5)

    # FUZZY -> BOOL explicit alpha-cuts (default 0.5 vs custom AT 0.7 / @0.7)
    out_b = _run_sql_tensor(
        "SELECT CAST(f AS BOOL) AS b50, CAST(f AS BOOL AT 0.7) AS b70, f::BOOL@0.7 AS b70s FROM t",
        df,
    )
    assert out_b[:, 0].bool().tolist() == [False, False, True, True]
    assert out_b[:, 1].bool().tolist() == [False, False, False, True]
    assert out_b[:, 2].bool().tolist() == [False, False, False, True]
