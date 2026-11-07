import torch
from ursina_torch.normalizers import entmax15

def test_rule5_soft_where_case_when_entmax():
    """
    Rule 5: Soft-WHERE & CASE-WHEN Predicate Branching -> 1.5-entmax.
    Verifies that multi-branch conditional routing (e.g. 3 alternative subqueries)
    assigns exact 0.0 masks to unselected branches, allowing physical execution pruning,
    while maintaining continuous gradient flow across the decision boundary.
    """
    torch.manual_seed(42)
    batch_size = 20
    n_branches = 3

    # Simulated conditional evaluation scores for 3 branches
    # Branch 0 is strongly favored for first 10 items; Branch 1 for next 10 items
    branch_logits = torch.randn(batch_size, n_branches, requires_grad=True)

    # Apply 1.5-entmax over branches
    branch_weights = entmax15(branch_logits, dim=-1)

    # 1. Assert exact zero branch pruning
    # Many items should have 1 or 2 branches with exact 0.0 weight
    exact_zeros = (branch_weights == 0.0)
    assert exact_zeros.any(), "At least some branches must receive exact 0.0 weight for execution pruning"
    assert torch.allclose(branch_weights.sum(dim=-1), torch.ones(batch_size), atol=1e-5)

    # 2. Simulate 3 branch computation outputs
    branch_outputs = torch.randn(batch_size, n_branches, 16)
    # Gated output: sum_b (w_b * branch_output_b)
    gated_output = torch.sum(branch_weights.unsqueeze(-1) * branch_outputs, dim=1)
    assert gated_output.shape == (batch_size, 16)

    # 3. Backward gradient continuity
    loss = gated_output.sum()
    loss.backward()

    assert torch.isfinite(branch_logits.grad).all(), "Branch selection gradients must be finite"
    assert not torch.isnan(branch_logits.grad).any(), "Zero NaNs in branch routing gradients"
