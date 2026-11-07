"""
tests/test_sql_udtf_modernbert_search.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Integration test suite for:
1. @relational_tensor decorator and load-time health check contract.
2. Direct UDTF execution of DataFrame methods in SQL (e.g. head, search).
3. True end-to-end SQL search query execution with ModernBERT (lightonai/modernbert-embed-large).
4. Autograd closure & zero-graph-break verification.
"""

import pytest
from typing import Any
import torch
import pandas as pd
import ursina_torch as pp
from ursina_sql import URSINASQLContext, URSINASQLConnection
from ursinas_core.decorators import (
    relational_tensor,
    check_relational_tensor_contract,
    validate_relational_tensor_output,
)
from ursinas_core.embeddings import ModelRegistry


def test_relational_tensor_contract_health_check():
    """Verify that @relational_tensor rejects non-differentiable return annotations (like pandas.DataFrame or scalars)."""
    # 1. Reject scalar return annotation
    with pytest.raises(TypeError, match="Relational Type Violation"):
        @relational_tensor
        def bad_scalar_fn(df: Any) -> int:
            return 42

    # 2. Reject raw pandas.DataFrame return annotation
    with pytest.raises(TypeError, match="Autograd Closure Violation"):
        @relational_tensor
        def bad_pandas_fn(df: Any) -> pd.DataFrame:
            return pd.DataFrame({"a": [1, 2]})

    # 3. Accept differentiable DataFrame return annotation or unannotated
    @relational_tensor
    def valid_fn(df: Any) -> pp.DataFrame:
        return df

    assert getattr(valid_fn, "_is_relational_tensor", False) is True
    assert getattr(valid_fn, "udf_type", "") == "udtf"


def test_validate_relational_tensor_runtime_output():
    """Verify that returning a raw pandas.DataFrame at runtime raises an Autograd Closure Violation."""
    raw_pdf = pd.DataFrame({"col": [1.0, 2.0]})
    with pytest.raises(TypeError, match="Autograd Closure Violation"):
        validate_relational_tensor_output(raw_pdf, func_name="test_raw_pandas")

    # Differentiable DataFrame passes cleanly
    diff_df = pp.from_pandas(raw_pdf)
    validated = validate_relational_tensor_output(diff_df, func_name="test_valid_diff")
    assert validated is diff_df


def test_sql_udtf_head_execution():
    """Verify that standard DataFrame relational tensor methods (e.g. head) execute as UDTFs in SQL."""
    data = {
        "id": ["DOC-1", "DOC-2", "DOC-3", "DOC-4", "DOC-5"],
        "val": [10.0, 20.0, 30.0, 40.0, 50.0],
    }
    raw_df = pd.DataFrame(data)

    ctx = URSINASQLContext()
    ctx.register("documents", raw_df)
    conn = URSINASQLConnection(ctx)

    # Execute SQL calling head(documents, n=2) as a table function in FROM
    res = conn.execute("SELECT id, val FROM head(documents, n=2)")
    assert res is not None

    res_df = res.to_pandas()
    assert len(res_df) == 2
    assert list(res_df["val"]) == [10.0, 20.0]


def test_sql_udtf_live_modernbert_search():
    """Verify true end-to-end SQL search query execution with ModernBERT (1024-dim)."""
    # 1. Corpus with exact error codes and domain concepts
    corpus = [
        {
            "id": "DOC-101",
            "title": "Hardware Diagnostics Manual",
            "body": "Hardware bus error 404-X on PCI Express bridge controller. Replace hardware riser cable.",
        },
        {
            "id": "DOC-102",
            "title": "Router Configuration Guide",
            "body": "Network switch setup guide for model TX-8900-REV2. Port forwarding and VLAN allocation.",
        },
        {
            "id": "DOC-103",
            "title": "Pet Warranty Care Policy",
            "body": "Customer pet warranty claim: canine chewed optical fiber line. Hardware covered under accident care.",
        },
    ]
    df = pd.DataFrame(corpus)

    ctx = URSINASQLContext()
    ctx.register("tech_docs", df)
    conn = URSINASQLConnection(ctx)

    # 2. Execute SQL query with ModernBERT
    sql = "SELECT title, body, _similarity_score FROM search(tech_docs, query='hardware bus error 404-X', model_name='mbert', top_k=2)"
    res = conn.execute(sql)
    assert res is not None

    res_df = res.to_pandas()
    assert len(res_df) == 2

    # Top hit MUST be DOC-101 (exact SKU / error match)
    top_title = res_df.iloc[0]["title"]
    assert "Hardware Diagnostics" in top_title
    assert "_similarity_score" in res_df.columns
    assert res_df.iloc[0]["_similarity_score"] > res_df.iloc[1]["_similarity_score"]


def test_sql_udtf_search_semantic_query():
    """Verify semantic retrieval on conceptual query without exact keyword overlap."""
    corpus = [
        {
            "id": "DOC-101",
            "title": "Hardware Diagnostics Manual",
            "body": "Hardware bus error 404-X on PCI Express bridge controller.",
        },
        {
            "id": "DOC-102",
            "title": "Router Configuration Guide",
            "body": "Network switch setup guide for model TX-8900-REV2.",
        },
        {
            "id": "DOC-103",
            "title": "Pet Warranty Care Policy",
            "body": "Customer pet warranty claim: canine chewed optical fiber line. Hardware covered under accident care.",
        },
    ]
    df = pd.DataFrame(corpus)

    ctx = URSINASQLContext()
    ctx.register("knowledge_base", df)
    conn = URSINASQLConnection(ctx)

    # Query about dog damage (semantic match to canine chewed optical fiber line)
    sql = "SELECT title, _similarity_score FROM search(knowledge_base, query='dog chewed cable replacement', model_name='mbert', top_k=1)"
    res = conn.execute(sql)
    assert res is not None

    res_df = res.to_pandas()
    assert len(res_df) == 1
    assert "Pet Warranty Care Policy" in res_df.iloc[0]["title"]
