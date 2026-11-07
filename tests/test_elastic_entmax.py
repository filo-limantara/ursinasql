import torch
import torch.nn as nn
from ursina_torch.normalizers import entmax15, entmax_bisect, ElasticEntmax, EntmaxBisectFunction

def test_bisect_matches_entmax15():
    """
    Verifies that EntmaxBisectFunction at alpha=1.5 numerically converges
    to the canonical closed-form 1.5-entmax (Peters et al., 2019).
    """
    torch.manual_seed(42)
    z = torch.randn(12, 32, dtype=torch.float32)
    
    p_closed = entmax15(z, dim=-1)
    p_bisect = entmax_bisect(z, alpha=1.5, dim=-1, n_iter=30)
    
    # Assert close numerical agreement
    assert torch.allclose(p_bisect, p_closed, atol=1e-3, rtol=1e-3), (
        f"Bisection alpha=1.5 must match closed-form 1.5-entmax. "
        f"Max diff: {(p_bisect - p_closed).abs().max().item():.6f}"
    )
    
    # Assert exact zeros on both
    zeros_closed = (p_closed == 0.0)
    zeros_bisect = (p_bisect == 0.0)
    assert zeros_closed.sum() > 0
    assert zeros_bisect.sum() > 0
    # Overlap in sparsity pattern should be nearly 100%
    overlap = (zeros_closed == zeros_bisect).float().mean().item()
    assert overlap > 0.95, f"Sparsity pattern agreement should be >95%, got {overlap:.2%}"


def test_entmax_gradcheck():
    """
    Verifies that both input gradients (d L / d z) and parameter gradients (d L / d alpha)
    evaluated via the Implicit Function Theorem on Tsallis entropy pass PyTorch's gradcheck.
    """
    torch.manual_seed(123)
    z = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    alpha = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    
    # Run gradcheck on double precision
    test_passed = torch.autograd.gradcheck(
        EntmaxBisectFunction.apply,
        (z, alpha, -1, 30),
        eps=1e-5,
        atol=1e-3,
        rtol=1e-3
    )
    assert test_passed, "Analytical gradcheck for (z, alpha) failed"


def test_elastic_entmax_initialization():
    """
    Verifies that ElasticEntmax initializes alpha accurately at init_alpha
    and correctly maps through sigmoid parametrization.
    """
    gate = ElasticEntmax(init_alpha=1.5, gamma=0.05, l1=0.5, l2=0.5)
    assert abs(gate.alpha.item() - 1.5) < 1e-4, f"Expected alpha ~ 1.5, got {gate.alpha.item()}"
    assert gate.gamma == 0.05
    assert gate.l1 == 0.5
    assert gate.l2 == 0.5
    
    # Penalty at alpha=1.5: dist = 0.5
    # gamma * (l1 * 0.5 + l2 * 0.25) = 0.05 * (0.25 + 0.125) = 0.05 * 0.375 = 0.01875
    expected_pen = 0.05 * (0.5 * 0.5 + 0.5 * 0.25)
    assert abs(gate.penalty().item() - expected_pen) < 1e-5


def test_elastic_entmax_training_loop():
    """
    Verifies that ElasticEntmax dynamically optimizes alpha during training,
    where the ElasticNet penalty pulls alpha toward 2.0 (sparsemax),
    safely achieving increasing exact zeros without numerical instability or NaNs.
    """
    torch.manual_seed(42)
    gate = ElasticEntmax(init_alpha=1.5, gamma=0.2, l1=0.5, l2=0.5)
    optimizer = torch.optim.Adam(gate.parameters(), lr=0.1)
    
    z = torch.randn(8, 20)
    
    initial_alpha = gate.alpha.item()
    assert abs(initial_alpha - 1.5) < 1e-4
    
    initial_p = gate(z)
    initial_zeros = (initial_p == 0.0).float().mean().item()
    
    # Train for 35 steps with penalty
    for step in range(35):
        optimizer.zero_grad()
        p = gate(z)
        pen = gate.penalty()
        loss = pen + 0.001 * p.sum()
        loss.backward()
        optimizer.step()
    
    final_alpha = gate.alpha.item()
    final_p = gate(z)
    final_zeros = (final_p == 0.0).float().mean().item()
    
    # Assert alpha migrated towards 2.0
    assert final_alpha > 1.80, f"Alpha must increase toward 2.0 under ElasticNet penalty; got {final_alpha:.4f}"
    assert final_alpha < 2.00, f"Alpha must stay within (1, 2) bounded simplex; got {final_alpha:.4f}"
    
    # Assert zero NaNs anywhere
    assert not torch.isnan(gate.alpha), "Alpha must not be NaN"
    assert not torch.isnan(final_p).any(), "Probabilities must not contain NaNs"
    
    # Assert sparsity increased or remained strictly positive
    assert final_zeros >= initial_zeros, f"Sparsity should increase; initial={initial_zeros:.2%}, final={final_zeros:.2%}"
    assert final_zeros > 0.40, f"Sparsity at alpha={final_alpha:.3f} should be >40%; got {final_zeros:.2%}"
