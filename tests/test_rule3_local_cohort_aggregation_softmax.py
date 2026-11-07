import torch
from ursina_torch.normalizers import softmax

def test_rule3_local_cohort_aggregation_softmax():
    """
    Rule 3: Local Bounded Group Aggregation (Within pre-partitioned GROUP BY cohorts, K < 32) -> Pure Softmax.
    Verifies that within a small pre-partitioned cohort, Softmax distributes weights
    smoothly so that every entity contributes to the aggregated representation without
    premature exclusion.
    """
    torch.manual_seed(42)
    cohort_size = 8
    feature_dim = 16

    # Simulated entity features within a single cohort (e.g. transactions of a user)
    entities = torch.randn(cohort_size, feature_dim, requires_grad=True)
    # Relevance scoring vector
    query = torch.randn(feature_dim, requires_grad=True)

    # Compute unnormalized relevance
    relevance_scores = torch.matmul(entities, query)

    # Apply Softmax for local bounded cohort aggregation
    weights = softmax(relevance_scores, dim=-1)  # type: ignore

    # Verify all cohort members retain non-zero weight
    assert (weights > 0.0).all(), "All cohort members must contribute non-zero weight under Rule 3"
    assert torch.isclose(weights.sum(), torch.tensor(1.0)), "Weights must sum to 1.0"

    # Aggregated cohort centroid
    cohort_centroid = torch.matmul(weights, entities)
    assert cohort_centroid.shape == (feature_dim,)

    # Verify non-zero gradient backprop to all cohort entities
    loss = cohort_centroid.sum()
    loss.backward()

    assert torch.isfinite(entities.grad).all()
    assert (entities.grad.abs() > 1e-6).all(), "Every entity in the bounded cohort receives non-zero gradient"
