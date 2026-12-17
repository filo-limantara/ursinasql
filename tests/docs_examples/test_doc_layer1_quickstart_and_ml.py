"""Verified Layer 1 documentation examples: Core UrsinaSQL, DB-API 2.0, UDTFs, and Plan 42."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch
import torch.nn as nn

import ursinas_dbapi as db
from ursina_sql import ops as ursinasql_ops
from ursina_sql.executor import URSINASQLConnection, URSINASQLContext
from ursina_sql.outer_shell import CompiledStep
from ursinas_core.embeddings.base import MockDeterministicProvider
from ursinas_core.embeddings.registry import ModelRegistry
from tests.doc_registry import doc_example


@doc_example(
    id="layer1.pep249_quickstart",
    layer="layer1_core",
    section="tutorials/layer1",
    title="PEP 249 DB-API 2.0 Quickstart",
    order=10,
    grammar_rules=["select_statement", "where_clause"],
    symbols=["connect", "UrsinasConnection", "UrsinasCursor"],
    summary="Open an in-memory session, register a DataFrame, run SQL, and fetch rows or a DataFrame.",
)
def test_doc_layer1_pep249_quickstart():
    # --8<-- [start:code]
    conn = db.connect(":memory:")
    cur = conn.cursor()

    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "feature_a": [1.5, 2.7, 3.2, 4.8],
        "label": [0, 0, 1, 1],
    })
    conn.register("samples", df)

    # --8<-- [start:sql]
    sql = "SELECT id, feature_a * 2.0 AS scaled_a FROM samples WHERE label = 1"
    # --8<-- [end:sql]
    cur.execute(sql)
    rows = cur.fetchall()
    result_df = cur.to_pandas()
    cur.close()
    conn.close()
    # --8<-- [end:code]

    assert len(rows) == 4
    active = result_df[result_df["id"] > 0]
    np.testing.assert_allclose(active["id"].values, [3.0, 4.0])
    np.testing.assert_allclose(active["scaled_a"].values, [6.4, 9.6], rtol=1e-5)


@doc_example(
    id="layer1.zero_copy_ingestion",
    layer="layer1_core",
    section="how-to/ingestion",
    title="Ingesting Pandas, PyArrow, and PyTorch Tensors",
    order=10,
    symbols=["UrsinasConnection", "UrsinasCursor"],
    summary="Register tabular DataFrames or PyTorch tensors and export Arrow tables or NumPy arrays.",
)
def test_doc_layer1_zero_copy_ingestion():
    # --8<-- [start:code]
    conn = db.connect(":memory:")
    arrow_tbl = pa.table({
        "x1": pa.array([1.0, 2.0, 3.0], type=pa.float32()),
        "x2": pa.array([10.0, 20.0, 30.0], type=pa.float32()),
    })
    conn.register("metrics", arrow_tbl.to_pandas())
    conn.register("weights_vec", torch.tensor([[2.0], [0.5]], dtype=torch.float32))

    cur = conn.cursor()
    # --8<-- [start:sql]
    sql = "SELECT x1 + x2 AS total FROM metrics"
    # --8<-- [end:sql]
    cur.execute(sql)
    out_arrow = cur.fetcharrow()
    out_np = cur.execute(sql).fetchnumpy()
    conn.close()
    # --8<-- [end:code]

    assert isinstance(out_arrow, pa.Table)
    assert out_arrow.num_rows == 3
    np.testing.assert_allclose(out_np.reshape(-1), [11.0, 22.0, 33.0], rtol=1e-5)


@doc_example(
    id="layer1.neural_classifier_config",
    layer="layer1_core",
    section="tutorials/layer1",
    title="Training a Declarative Neural Classifier in SQL",
    order=20,
    grammar_rules=["config_expr", "with_clause"],
    symbols=["connect", "UrsinasCursor"],
    summary="Declare hyperparameters in CONFIG { ... } and learnable weights via Optimized Tensor.",
)
def test_doc_layer1_neural_classifier_config():
    # --8<-- [start:code]
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(48, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)

    conn = db.connect(":memory:")
    conn.register("df_features", pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"]))
    conn.register("df_target", pd.DataFrame({"target": y}))

    # --8<-- [start:sql]
    sql = """
    CONFIG {
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.08,
        epochs = 25,
        loss_id = 'loss_calc',
        compile_model = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(4, 2, init='xavier') w,
        Optimized Tensor(2, init='zeros') b
    ),
    forward AS (
        SELECT matmul(features(x), p.w) + p.b AS logits FROM df_features x
    ),
    loss_calc AS (
        SELECT cross_entropy(forward.logits, df_target.target) AS loss_calc FROM forward
    )
    SELECT * FROM forward
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    model = cur.get_dataframe()
    conn.close()
    # --8<-- [end:code]

    assert hasattr(model, "loss_history") and len(model.loss_history) == 25
    assert model.loss_history[-1] < model.loss_history[0]
    with torch.no_grad():
        logits = model(None)
        if isinstance(logits, tuple):
            logits = logits[0]
        assert torch.isfinite(logits).all()


@doc_example(
    id="layer1.hybrid_search_udtf",
    layer="layer1_core",
    section="tutorials/layer1",
    title="Differentiable Hybrid Search via search() UDTF",
    order=30,
    grammar_rules=["table_source"],
    symbols=["URSINASQLContext", "URSINASQLConnection"],
    summary="Execute hybrid semantic + lexical retrieval directly in FROM search(...).",
)
def test_doc_layer1_hybrid_search_udtf():
    # --8<-- [start:code]
    ModelRegistry.clear()
    ModelRegistry.register(
        "doc-mock",
        MockDeterministicProvider(model_name="doc-mock", vector_dim=64),
        is_default=True,
    )
    try:
        df = pd.DataFrame([
            {
                "id": "DOC-101",
                "title": "Hardware Diagnostics Manual",
                "body": "Hardware bus error 404-X on PCI Express bridge controller.",
            },
            {
                "id": "DOC-102",
                "title": "Router Configuration Guide",
                "body": "Network switch VLAN setup guide for TX-8900-REV2.",
            },
            {
                "id": "DOC-103",
                "title": "Warehouse SLA Policy",
                "body": "Cold-chain dock scheduling and dispatch rules.",
            },
        ])
        ctx = URSINASQLContext()
        ctx.register("tech_docs", df)
        conn = URSINASQLConnection(ctx)

        # --8<-- [start:sql]
        sql = """
        SELECT title, body, _similarity_score
        FROM search(tech_docs, query='hardware bus error 404-X', model_name='doc-mock', top_k=2)
        """
        # --8<-- [end:sql]
        res_df = conn.execute(sql).to_pandas()
    finally:
        ModelRegistry.clear()
    # --8<-- [end:code]

    assert len(res_df) == 2
    assert "_similarity_score" in res_df.columns
    assert res_df.iloc[0]["_similarity_score"] >= res_df.iloc[1]["_similarity_score"]
    assert all(isinstance(t, str) and len(t) > 0 for t in res_df["title"].tolist())


@doc_example(
    id="layer1.fast_path_skip_lark",
    layer="layer1_core",
    section="how-to/performance",
    title="Fast-Path Execution with skip_lark=True",
    order=20,
    symbols=["UrsinasCursor"],
    summary="Bypass formal Lark re-validation on vetted query templates for sub-millisecond lowering.",
)
def test_doc_layer1_fast_path_skip_lark():
    # --8<-- [start:code]
    conn = db.connect(":memory:")
    conn.register("samples", pd.DataFrame({"id": [1.0, 2.0, 3.0], "val": [5.0, 15.0, 25.0]}))
    cur = conn.cursor()

    # --8<-- [start:sql]
    sql = "SELECT id, val FROM samples WHERE val > 10.0"
    # --8<-- [end:sql]
    cur.execute(sql, skip_lark=False)
    df_validated = cur.to_pandas()

    cur.execute(sql, skip_lark=True)
    df_fast = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    np.testing.assert_allclose(df_validated["val"].values, df_fast["val"].values)
    assert df_fast["val"].tolist() == [0.0, 15.0, 25.0] or df_fast["val"].tolist() == [15.0, 25.0]


@doc_example(
    id="layer1.custom_differentiable_op",
    layer="layer1_core",
    section="how-to/extensibility",
    title="Registering a Custom Differentiable SQL Operator",
    order=30,
    symbols=["URSINASQLContext"],
    summary="Expose a custom PyTorch tensor transform cleanly as a callable SQL function.",
)
def test_doc_layer1_custom_differentiable_op():
    # --8<-- [start:code]
    @ursinasql_ops.register("DOC_SCALED_NORM")
    def doc_scaled_norm(col_tensor: torch.Tensor, **kwargs) -> torch.Tensor:
        return (col_tensor / 100.0).unsqueeze(-1) if col_tensor.ndim == 1 else col_tensor / 100.0

    df_users = pd.DataFrame({"id": [1, 2, 3], "age": [30.0, 50.0, 80.0]})
    conn = db.connect(":memory:")
    conn.register("df_users", df_users)

    # --8<-- [start:sql]
    sql = "SELECT DOC_SCALED_NORM(df_users.age) AS norm_age FROM df_users"
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    np.testing.assert_allclose(out["norm_age"].values, [0.3, 0.5, 0.8], atol=1e-4)


@doc_example(
    id="layer1.olap_define_schema",
    layer="layer1_core",
    section="how-to/storage",
    title="OLAP Table Registration & Strict DEFINE SCHEMA ON",
    order=40,
    grammar_rules=["define_domain_stmt", "define_schema_stmt"],
    symbols=["connect"],
    summary="Register OLAP data via Python and attach declarative constraints using DEFINE DOMAIN and DEFINE SCHEMA ON.",
)
def test_doc_layer1_olap_define_schema():
    # --8<-- [start:code]
    df_emp = pd.DataFrame({
        "emp_id": [1.0, 2.0, 3.0],
        "age": [17.0, 34.0, 65.0],
    })
    conn = db.connect(":memory:")
    conn.register("Employees", df_emp)

    # --8<-- [start:sql]
    sql = """
    CONFIG { domain_mode = 'filter' }
    DEFINE DOMAIN WorkAge AS INT CHECK (VALUE BETWEEN 18 AND 60);
    DEFINE SCHEMA ON Employees (age WorkAge);
    SELECT emp_id, age FROM Employees
    """
    # --8<-- [end:sql]
    cur = conn.cursor()
    cur.execute(sql)
    out = cur.to_pandas()
    conn.close()
    # --8<-- [end:code]

    active = out[out["emp_id"] > 0.0]
    np.testing.assert_allclose(active["emp_id"].values, [2.0])
    np.testing.assert_allclose(active["age"].values, [34.0])


@doc_example(
    id="layer1.plan42_compiled_step_outer_shell",
    layer="layer1_core",
    section="tutorials/layer1",
    title="Plan 42: Shared Inplace Tensors & CompiledStep Isolation",
    order=40,
    grammar_rules=["config_expr", "with_clause"],
    symbols=["CompiledStep", "connect"],
    summary="Compile an SQL graph without auto-fitting (model_mode='compile') and drive explicit optimization steps over shared nn.Parameters.",
)
def test_doc_layer1_plan42_compiled_step():
    # --8<-- [start:code]
    torch.manual_seed(42)
    w_shared = nn.Parameter(torch.randn(2, 2, dtype=torch.float32) * 0.5)
    df_x = pd.DataFrame({"x0": np.ones(16, dtype=np.float32), "x1": -np.ones(16, dtype=np.float32)})
    df_y = pd.DataFrame({"y0": np.full(16, 2.0, dtype=np.float32), "y1": np.full(16, -2.0, dtype=np.float32)})

    # --8<-- [start:sql]
    sql = """
    CONFIG {
        model_mode = 'compile',
        loss_id = 'loss_calc',
        optimizer = 'adamw',
        lr = 0.05,
        auto_scale = False,
        compile_model = False
    }
    WITH PARAMETERS p AS (
        Optimized Inplace Tensor(2, 2) wa = w_shared
    ),
    forward AS (
        SELECT matmul([x.x0, x.x1], p.wa) AS pred FROM df_x x
    ),
    loss_calc AS (
        SELECT mean((forward.pred - features(df_y)) * (forward.pred - features(df_y))) AS loss_calc
        FROM forward
    )
    SELECT * FROM forward
    """
    # --8<-- [end:sql]
    conn = db.connect(":memory:")
    conn.register("w_shared", w_shared)
    conn.register("df_x", df_x)
    conn.register("df_y", df_y)

    step = CompiledStep(conn, sql, name="doc_step", trainable_params=["w_shared"], skip_lark=True)
    loss_before = step.step()
    for _ in range(10):
        loss_after = step.step()
    conn.close()
    # --8<-- [end:code]

    assert id(step.model.p_w_shared) == id(w_shared)
    assert loss_after < loss_before
