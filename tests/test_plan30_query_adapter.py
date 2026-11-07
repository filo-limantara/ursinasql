"""
tests/test_plan30_query_adapter.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Comprehensive unit and integration test suite for Plan 30 Phase 30.1:
- UserQueryAdapter (Rule 3 & 6 with 1.5-entmax cohort routing)
- RetrievalGatingHead (Dynamic alpha estimation)
- Cold-start zero-bias validation
- End-to-end autograd differentiability
"""

import pytest
import torch
import torch.nn.functional as F

from ursinas_core.retrieval import UserQueryAdapter, RetrievalGatingHead


def test_query_adapter_cold_start_none():
    """Verify that u_curr=None returns exact normalized q_raw without bias."""
    query_dim = 64
    adapter = UserQueryAdapter(query_dim=query_dim, normalize_output=True)

    torch.manual_seed(42)
    q_raw = torch.randn(query_dim)

    # 1D single vector
    q_adapted = adapter(q_raw, u_curr=None)
    expected = F.normalize(q_raw, p=2, dim=-1)

    assert torch.allclose(q_adapted, expected, atol=1e-6)
    assert q_adapted.shape == (query_dim,)


def test_query_adapter_cold_start_zeros():
    """Verify that all-zero u_curr returns exact normalized q_raw (cold start fallback)."""
    query_dim = 64
    user_dim = 32
    adapter = UserQueryAdapter(query_dim=query_dim, user_dim=user_dim, normalize_output=True)

    torch.manual_seed(42)
    q_raw = torch.randn(5, query_dim)
    u_zero = torch.zeros(5, user_dim)

    q_adapted = adapter(q_raw, u_curr=u_zero)
    expected = F.normalize(q_raw, p=2, dim=-1)

    assert torch.allclose(q_adapted, expected, atol=1e-6)
    assert q_adapted.shape == (5, query_dim)


def test_query_adapter_active_user_shift():
    """Verify that an active user vector modifies query direction while preserving unit norm."""
    query_dim = 64
    user_dim = 64
    adapter = UserQueryAdapter(query_dim=query_dim, user_dim=user_dim, n_cohorts=16)

    # Put a non-zero adaptation weight to observe shift
    with torch.no_grad():
        adapter.adapt_proj.weight.fill_(0.05)

    torch.manual_seed(101)
    q_raw = torch.randn(query_dim)
    u_curr = torch.randn(user_dim)

    q_adapted = adapter(q_raw, u_curr=u_curr)

    # Must be unit norm
    norm = torch.norm(q_adapted, p=2).item()
    assert abs(norm - 1.0) < 1e-5

    # Direction must be adapted (not identical to raw normalized query)
    q_norm = F.normalize(q_raw, p=2, dim=-1)
    cosine_sim = torch.dot(q_adapted, q_norm).item()
    assert cosine_sim < 0.9999, "Adapted query should shift direction based on user state"


def test_query_adapter_dimension_mismatch():
    """Verify adapter supports distinct user_dim != query_dim via projection."""
    query_dim = 128
    user_dim = 16  # Small tabular embedding
    adapter = UserQueryAdapter(query_dim=query_dim, user_dim=user_dim, n_cohorts=32)

    torch.manual_seed(7)
    q_raw = torch.randn(4, query_dim)
    u_curr = torch.randn(4, user_dim)

    q_adapted = adapter(q_raw, u_curr)
    assert q_adapted.shape == (4, query_dim)
    assert not torch.isnan(q_adapted).any()


def test_retrieval_gating_head_bounds_and_prior():
    """Verify gating head outputs alpha in (0.01, 0.99) and starts near 0.5."""
    query_dim = 64
    user_dim = 32
    gating = RetrievalGatingHead(query_dim=query_dim, user_dim=user_dim)

    torch.manual_seed(42)
    q = torch.randn(query_dim)
    u = torch.randn(user_dim)

    # Single vector evaluation with as_float
    alpha_float = gating(q, u, as_float=True)
    assert isinstance(alpha_float, float)
    assert 0.01 <= alpha_float <= 0.99
    # Near neutral 50/50 prior
    assert 0.40 <= alpha_float <= 0.60

    # Batch evaluation
    batch_q = torch.randn(8, query_dim)
    batch_u = torch.randn(8, user_dim)
    alphas = gating(batch_q, batch_u)
    assert alphas.shape == (8, 1)
    assert (alphas >= 0.01).all() and (alphas <= 0.99).all()


def test_retrieval_gating_head_cold_start():
    """Verify gating head functions smoothly when user state is None."""
    query_dim = 64
    gating = RetrievalGatingHead(query_dim=query_dim)

    q = torch.randn(query_dim)
    alpha = gating(q, u=None, as_float=True)
    assert 0.01 <= alpha <= 0.99


def test_autograd_gradient_flow_end_to_end():
    """Verify full end-to-end autograd backward passes gradients into user state and adapter."""
    query_dim = 32
    user_dim = 16
    adapter = UserQueryAdapter(query_dim=query_dim, user_dim=user_dim, n_cohorts=8)
    gating = RetrievalGatingHead(query_dim=query_dim, user_dim=user_dim)

    # Active user embedding requiring grad (simulating active user in users table)
    u_curr = torch.randn(user_dim, requires_grad=True)
    q_raw = torch.randn(query_dim, requires_grad=True)
    target_q = torch.randn(query_dim)

    # Forward pass
    q_adapted = adapter(q_raw, u_curr)
    alpha = gating(q_adapted, u_curr)

    # Mock retrieval loss: distance to target document + alpha regularizer
    loss = F.mse_loss(q_adapted, target_q) + (alpha - 0.7) ** 2
    loss.backward()

    # 1. Gradient must reach user embedding
    assert u_curr.grad is not None
    assert not torch.isnan(u_curr.grad).any()
    assert torch.norm(u_curr.grad).item() > 0.0, "User state must receive non-zero retrieval gradient"

    # 2. Gradient must reach adapter parameters
    assert adapter.adapt_proj.weight.grad is not None
    assert adapter.cohort_prototypes.grad is not None

    # 3. Gradient must reach gating head parameters
    assert gating.net[0].weight.grad is not None
