"""
tests/test_plan30_df_search.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for Plan 30 Phase 30.2:
- HybridRetrievalEngine indexing and query pipeline
- Relational DataFrame .search() extension
- Dynamic alpha gating execution
- User personalization shift
- End-to-end autograd gradient flow
"""

import os
import shutil
import uuid
import pandas as pd
import pytest
import torch

from ursinas_core.embeddings.base import MockDeterministicProvider
from ursinas_core.embeddings.registry import ModelRegistry
from ursinas_core.retrieval import (
    HybridRetrievalEngine,
    RetrievalResult,
    attach_dataframe_search_method,
)


@pytest.fixture(autouse=True)
def setup_mock_model():
    """Ensure a fast deterministic mock provider is registered for testing."""
    ModelRegistry.clear()
    mock_prov = MockDeterministicProvider(model_name="test-mock", vector_dim=64)
    ModelRegistry.register("test-mock", mock_prov, is_default=True)
    yield
    ModelRegistry.clear()


@pytest.fixture
def sample_corpus():
    """Sample technical support corpus with distinct technical codes and contextual stories."""
    return [
        {
            "id": "DOC-101",
            "title": "Hardware Error Codes",
            "body": "System diagnostics: Return error code 404-X indicates a critical hardware bus failure.",
        },
        {
            "id": "DOC-102",
            "title": "Pet Damage Policy",
            "body": "Customer warranty coverage: Accidental physical damage such as when a dog chewed the power cord.",
        },
        {
            "id": "DOC-103",
            "title": "Network Gateway Settings",
            "body": "Configuration manual: Enterprise router gateway setup and DHCP DNS port allocation TX-8900-REV2.",
        },
        {
            "id": "DOC-104",
            "title": "Billing Inquiries",
            "body": "Monthly subscription invoicing, payment methods, credit card chargebacks, and refund procedures.",
        },
    ]


def test_indexing_and_hybrid_search(tmp_path, sample_corpus):
    """Verify document batch indexing and hybrid retrieval returning correct metadata."""
    db_folder = tmp_path / "rag_hybrid_db"
    engine = HybridRetrievalEngine(folder_path=str(db_folder), model_name="test-mock", n_cores=2)

    # Index corpus
    doc_uuids = engine.index_documents(sample_corpus, text_col="body", id_col="id")
    assert len(doc_uuids) == 4

    # Verify sidecar files created on disk
    lex_files = list(db_folder.glob("partition_*_lexical.bin"))
    assert len(lex_files) > 0, "Lexical sidecar partitions must be generated on disk"

    # Search with lexical-dominant query
    result = engine.search(query="error 404-X", mode="lexical", top_k=2)
    assert isinstance(result, RetrievalResult)
    assert len(result.matched_uuids) <= 2
    assert len(result.matched_rows) <= 2
    # The top result should be DOC-101 containing exact code '404-X'
    assert result.matched_rows[0]["id"] == "DOC-101"


def test_dynamic_alpha_gating_search(tmp_path, sample_corpus):
    """Verify that when alpha=None, RetrievalGatingHead dynamically computes alpha in (0, 1)."""
    db_folder = tmp_path / "rag_gating_db"
    engine = HybridRetrievalEngine(folder_path=str(db_folder), model_name="test-mock", n_cores=2)
    engine.index_documents(sample_corpus, text_col="body", id_col="id")

    # Search with dynamic alpha
    result = engine.search(query="dog chewed power cord", mode="hybrid", alpha=None, top_k=3)
    assert isinstance(result, RetrievalResult)
    assert 0.01 <= result.alpha <= 0.99
    assert result.scores is not None
    assert len(result.matched_uuids) <= 3


def test_user_personalization_query_adaptation(tmp_path, sample_corpus):
    """Verify that user_state shifts the adapted query vector and influences retrieval."""
    db_folder = tmp_path / "rag_user_db"
    user_dim = 64
    engine = HybridRetrievalEngine(
        folder_path=str(db_folder),
        model_name="test-mock",
        user_dim=user_dim,
        n_cores=2,
    )
    engine.index_documents(sample_corpus, text_col="body", id_col="id")

    # Cold start query
    res_cold = engine.search(query="network setup", user_state=None, top_k=2)

    # Active user state with non-zero bias
    with torch.no_grad():
        engine.adapter.adapt_proj.weight.fill_(0.08)

    torch.manual_seed(99)
    u_active = torch.randn(user_dim)
    res_active = engine.search(query="network setup", user_state=u_active, top_k=2)

    # Query direction must have been adapted
    cosine = torch.dot(res_cold.q_adapted, res_active.q_adapted).item()
    assert cosine < 0.9999, "Personalized query vector must diverge from cold-start vector"


def test_dataframe_search_extension(tmp_path, sample_corpus):
    """Verify pandas DataFrame.search() extension method materializes a sorted DataFrame."""
    attach_dataframe_search_method()

    df = pd.DataFrame(sample_corpus)
    db_folder = tmp_path / "df_ext_rag"

    res_df = df.search(
        query="TX-8900-REV2",
        text_col="body",
        id_col="id",
        top_k=2,
        mode="hybrid",
        db_folder=str(db_folder),
    )

    assert isinstance(res_df, pd.DataFrame)
    assert len(res_df) <= 2
    assert "_similarity_score" in res_df.columns
    # Scores must be sorted in descending order
    if len(res_df) > 1:
        assert res_df["_similarity_score"].iloc[0] >= res_df["_similarity_score"].iloc[1]
    # DOC-103 has the exact SKU TX-8900-REV2
    assert res_df["id"].iloc[0] == "DOC-103"


def test_differentiable_gradient_flow_to_user_state(tmp_path, sample_corpus):
    """Verify autograd gradients flow from retrieval score back into active user vector."""
    db_folder = tmp_path / "rag_grad_db"
    user_dim = 64
    engine = HybridRetrievalEngine(
        folder_path=str(db_folder),
        model_name="test-mock",
        user_dim=user_dim,
        n_cores=2,
    )
    engine.index_documents(sample_corpus, text_col="body", id_col="id")

    # Active user vector requiring grad
    u_curr = torch.randn(user_dim, requires_grad=True)

    # Initialize adaptation projection with non-zero weights
    with torch.no_grad():
        engine.adapter.adapt_proj.weight.fill_(0.05)

    result = engine.search(query="accidental damage", user_state=u_curr, top_k=3, mode="hybrid")
    assert result.scores is not None and result.scores.requires_grad

    # Retrieval target loss: maximize rank 1 document score (simulating customer resolution)
    loss = (1.0 - result.scores[0]) ** 2
    loss.backward()

    assert u_curr.grad is not None
    assert not torch.isnan(u_curr.grad).any()
    assert torch.norm(u_curr.grad).item() > 0.0, "Autograd must pass non-zero gradient to user state vector"
