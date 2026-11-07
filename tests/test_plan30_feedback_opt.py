"""
tests/test_plan30_feedback_opt.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit and integration test suite for Plan 30 Phase 30.3:
- FeedbackRingBuffer capacity and drain semantics
- MicroBatchFeedbackOptimizer with $12 human escalation penalty
- Document immutability verification (Zero Document Drift)
- User vector bounding norm clamp
- Multi-user batch optimization
"""

import os
import pytest
import torch

from ursinas_core.embeddings.base import MockDeterministicProvider
from ursinas_core.embeddings.registry import ModelRegistry
from ursinas_core.retrieval import (
    FeedbackEvent,
    FeedbackRingBuffer,
    HybridRetrievalEngine,
    MicroBatchFeedbackOptimizer,
    OptimizationMetrics,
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
def mock_retrieval_engine(tmp_path):
    """Creates a configured HybridRetrievalEngine for testing."""
    db_folder = tmp_path / "opt_test_rag"
    engine = HybridRetrievalEngine(folder_path=str(db_folder), model_name="test-mock", n_cores=2)
    # Seed sample document
    engine.index_documents(
        [{"id": "DOC-1", "text": "Hardware diagnostics and system troubleshooting"}],
        text_col="text",
        id_col="id",
    )
    return engine


def test_feedback_ring_buffer_capacity_and_drain():
    """Verify buffer bounds max capacity and drains atomically."""
    buf = FeedbackRingBuffer(max_capacity=5)

    dummy_q = torch.randn(64)
    for i in range(8):
        buf.append(FeedbackEvent(user_id=f"u_{i}", query_vec=dummy_q, alpha=0.5, outcome=1.0))

    # Oldest 3 should have dropped
    assert len(buf) == 5

    # Drain partial batch
    batch1 = buf.drain(batch_size=3)
    assert len(batch1) == 3
    assert len(buf) == 2

    # Drain remaining
    batch2 = buf.drain(batch_size=10)
    assert len(batch2) == 2
    assert len(buf) == 0

    # Drain empty
    assert buf.drain(batch_size=5) == []


def test_micro_batch_optimization_escalation_penalty(mock_retrieval_engine):
    """Verify $12 escalation penalty adapts user vector without mutating documents."""
    engine = mock_retrieval_engine
    optimizer = MicroBatchFeedbackOptimizer(engine=engine, escalation_cost=12.0, lr_user=0.1)

    user_id = "customer_alice"
    init_user_vec = optimizer.register_user(user_id, torch.randn(64))
    original_user_vec = init_user_vec.clone().detach()

    # Capture initial gating head parameters
    initial_head_weight = engine.gating_head.net[0].weight.clone().detach()

    # Enqueue 5 customer escalation events (Loss = $12)
    query_vec = torch.randn(64)
    for _ in range(5):
        optimizer.record_feedback(user_id=user_id, query_vec=query_vec, alpha=0.8, escalated=True)

    assert len(optimizer.buffer) == 5

    # Run micro-batch optimization pass
    metrics = optimizer.step(batch_size=5)
    assert isinstance(metrics, OptimizationMetrics)
    assert metrics.events_processed == 5
    assert metrics.total_penalty == 60.0  # 5 * $12
    assert metrics.users_updated == 1

    # Verify user vector was adapted
    updated_user_vec = optimizer.user_embeddings[user_id]
    user_shift = torch.norm(updated_user_vec - original_user_vec).item()
    assert user_shift > 0.0, "User state vector must be adapted by micro-batch optimizer"

    # Verify gating head was updated
    head_shift = torch.norm(engine.gating_head.net[0].weight - initial_head_weight).item()
    assert head_shift > 0.0, "Gating head parameters must adapt based on escalation penalty"


def test_document_immutability_guarantee(mock_retrieval_engine):
    """Security audit: verify document vectors and partition files are NEVER modified."""
    engine = mock_retrieval_engine
    optimizer = MicroBatchFeedbackOptimizer(engine=engine, escalation_cost=12.0)

    # Read partition file timestamps and sizes before optimization
    partition_files = list(engine.folder_path.glob("partition_*.bin")) if hasattr(engine.folder_path, "glob") else []
    if not partition_files:
        import pathlib
        p = pathlib.Path(engine.folder_path)
        partition_files = list(p.glob("partition_*.bin"))

    mtimes_before = {f: os.path.getmtime(f) for f in partition_files}

    # Record and step optimization
    for i in range(10):
        optimizer.record_feedback(user_id=f"u_{i}", query_vec=torch.randn(64), alpha=0.5, escalated=True)
    optimizer.step(batch_size=10)

    # Check partition files after optimization
    mtimes_after = {f: os.path.getmtime(f) for f in partition_files}
    for f in partition_files:
        assert mtimes_before[f] == mtimes_after[f], f"Document partition {f} was mutated during user optimization!"


def test_user_vector_norm_clamping(mock_retrieval_engine):
    """Verify customer state vectors cannot diverge beyond max_user_norm."""
    engine = mock_retrieval_engine
    max_norm = 4.0
    optimizer = MicroBatchFeedbackOptimizer(
        engine=engine,
        lr_user=10.0,  # Huge learning rate to stress-test bounding
        max_user_norm=max_norm,
        escalation_cost=120.0,
    )

    user_id = "customer_stress"
    optimizer.register_user(user_id, torch.randn(64))

    for _ in range(20):
        optimizer.record_feedback(user_id=user_id, query_vec=torch.randn(64), alpha=0.9, escalated=True)

    optimizer.step(batch_size=20)

    final_vec = optimizer.user_embeddings[user_id]
    final_norm = torch.norm(final_vec, p=2).item()
    assert final_norm <= max_norm + 1e-5, f"User vector norm {final_norm} exceeded bound {max_norm}"


def test_multi_user_batch_isolation(mock_retrieval_engine):
    """Verify micro-batch updates isolate gradients per user."""
    engine = mock_retrieval_engine
    optimizer = MicroBatchFeedbackOptimizer(engine=engine, lr_user=0.1)

    user_a = "user_alpha"
    user_b = "user_beta"

    vec_a = optimizer.register_user(user_a, torch.randn(64)).clone().detach()
    vec_b = optimizer.register_user(user_b, torch.randn(64)).clone().detach()

    # User A has 3 escalation events
    for _ in range(3):
        optimizer.record_feedback(user_id=user_a, query_vec=torch.randn(64), alpha=0.5, escalated=True)

    # User B has 3 resolution events
    for _ in range(3):
        optimizer.record_feedback(user_id=user_b, query_vec=torch.randn(64), alpha=0.5, escalated=False)

    metrics = optimizer.step(batch_size=10)
    assert metrics.events_processed == 6
    assert metrics.users_updated == 2

    # Both users should be updated
    assert not torch.allclose(optimizer.user_embeddings[user_a], vec_a)
    assert not torch.allclose(optimizer.user_embeddings[user_b], vec_b)
