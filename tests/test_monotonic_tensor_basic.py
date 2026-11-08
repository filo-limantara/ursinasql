import pytest
import torch
from ursina_torch import MonotonicTensor, MultivariateMonotonicLayer

def test_monotonic_tensor_shape():
    """Verify forward pass input and output shapes across batch sizes."""
    B, D_in, D_out = 32, 4, 3
    layer = MonotonicTensor(in_features=D_in, out_features=D_out, num_basis=6, steps=40)
    x = torch.randn(B, D_in)
    out = layer(x)
    assert out.shape == (B, D_out), f"Expected shape {(B, D_out)}, got {out.shape}"

def test_multivariate_monotonic_layer_alias():
    """Verify MultivariateMonotonicLayer alias is identical to MonotonicTensor."""
    assert MultivariateMonotonicLayer is MonotonicTensor

def test_strict_univariate_monotonicity():
    """
    Mathematical Proof of Monotonicity:
    For every feature i and output j, f_{j, i}(x) must satisfy:
    x_2 > x_1 => f_{j, i}(x_2) >= f_{j, i}(x_1)
    """
    D_in, D_out = 3, 2
    mins = [-2.0, 0.0, 10.0]
    maxs = [2.0, 5.0, 20.0]
    layer = MonotonicTensor(in_features=D_in, out_features=D_out, num_basis=8, steps=50, mins=mins, maxs=maxs)
    
    # 1000 sorted test points along the defined span
    N_pts = 1000
    x_test = torch.stack([
        torch.linspace(mins[0], maxs[0], N_pts),
        torch.linspace(mins[1], maxs[1], N_pts),
        torch.linspace(mins[2], maxs[2], N_pts)
    ], dim=1)
    
    f_val = layer.transform_features(x_test) # (N_pts, D_out, D_in)
    assert f_val.shape == (N_pts, D_out, D_in)
    
    for j in range(D_out):
        for i in range(D_in):
            curve = f_val[:, j, i]
            diffs = curve[1:] - curve[:-1]
            min_diff = diffs.min().item()
            assert min_diff >= -1e-7, f"Monotonicity violation in node j={j}, feature i={i}: min diff = {min_diff}"

def test_gradient_flow_to_all_parameters():
    """Verify non-vanishing gradients through all trainable Fourier and linear parameters."""
    layer = MonotonicTensor(in_features=4, out_features=2, num_basis=6)
    x = torch.randn(16, 4)
    out = layer(x)
    loss = out.sum()
    loss.backward()
    
    assert layer.freqs.grad is not None and layer.freqs.grad.norm().item() > 0
    assert layer.phases.grad is not None and layer.phases.grad.norm().item() > 0
    assert layer.weights.grad is not None and layer.weights.grad.norm().item() > 0
    assert layer.linear_weights.grad is not None and layer.linear_weights.grad.norm().item() > 0
    assert layer.bias.grad is not None and layer.bias.grad.norm().item() > 0

def test_explain_curves_export():
    """Verify explain_curves returns coordinate tuples for regulatory inspection."""
    layer = MonotonicTensor(in_features=2, out_features=3, num_basis=4, mins=[0.0, -1.0], maxs=[1.0, 1.0])
    curves = layer.explain_curves(num_points=50)
    
    assert len(curves) == 2 * 3 # D_in * D_out
    for j in range(3):
        for i in range(2):
            key = f"out_{j}_feat_{i}"
            assert key in curves
            x_pts, y_pts = curves[key]
            assert len(x_pts) == 50
            assert len(y_pts) == 50
            # Coordinates must be strictly monotonic
            assert torch.all(y_pts[1:] >= y_pts[:-1] - 1e-6)

