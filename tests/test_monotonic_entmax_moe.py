import pytest
import torch
import torch.nn as nn
from ursina_torch import MonotonicTensor
from ursina_torch.normalizers import entmax15

class DualMMFTMoE(nn.Module):
    """
    Architecture combining MMFT Router + Entmax15 + Consequent MMFT Experts.
    """
    def __init__(self, in_features=4, num_routes=3, num_classes=2, num_basis=6):
        super().__init__()
        self.router = MonotonicTensor(in_features, num_routes, num_basis=num_basis)
        self.experts = nn.ModuleList([
            MonotonicTensor(in_features, num_classes, num_basis=num_basis)
            for _ in range(num_routes)
        ])

    def forward(self, x):
        route_scores = self.router(x) # (B, num_routes)
        alpha = entmax15(route_scores, dim=-1) # (B, num_routes)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1) # (B, K, num_classes)
        blended = (expert_outs * alpha.unsqueeze(-1)).sum(dim=1) # (B, num_classes)
        return blended, alpha

def test_dual_mmft_simplex_sparsity():
    """Verify that entmax15 produces exact-zero simplex routing in Dual-MMFT."""
    torch.manual_seed(42)
    model = DualMMFTMoE(in_features=4, num_routes=4, num_classes=2)
    # Scale linear weights to produce realistic routing score separation
    with torch.no_grad():
        model.router.linear_weights.mul_(10.0)
    x = torch.randn(50, 4)
    out, alpha = model(x)
    
    assert out.shape == (50, 2)
    assert alpha.shape == (50, 4)
    # Check partition of unity (sum of alphas == 1)
    assert torch.allclose(alpha.sum(dim=-1), torch.ones(50), atol=1e-5)
    # Check that routing weights hit exactly 0.0000 on boundary
    zeros_count = (alpha == 0.0).sum().item()
    assert zeros_count > 0, "Expected entmax15 to land on simplex boundary with exact zeros"

def test_dual_mmft_gradient_flow():
    """Verify end-to-end backpropagation through both router and experts."""
    model = DualMMFTMoE(in_features=3, num_routes=2, num_classes=2)
    x = torch.randn(10, 3)
    out, alpha = model(x)
    loss = out.sum()
    loss.backward()
    
    # Router parameters must have received gradients
    assert model.router.linear_weights.grad is not None
    assert model.router.linear_weights.grad.norm().item() > 0
    
    # Expert parameters must have received gradients
    for exp in model.experts:
        assert exp.linear_weights.grad is not None
        assert exp.linear_weights.grad.norm().item() > 0
