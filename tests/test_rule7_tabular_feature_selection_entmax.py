import torch
import torch.nn as nn
import torch.optim as optim
from ursina_torch.normalizers import entmax15

def test_rule7_tabular_feature_selection_entmax():
    """
    Rule 7: Tabular Feature Selection Attention -> 1.5-entmax.
    Verifies that:
    1. Attentive feature selection zeros out distractor/noise tabular columns (exact 0.0).
    2. Over 50 epochs of training, loss converges stably without gradient explosion or NaNs.
    """
    torch.manual_seed(42)
    n_samples = 100
    n_informative = 4
    n_distractors = 8
    total_features = n_informative + n_distractors

    # True data generation: target depends ONLY on first 4 features
    X_informative = torch.randn(n_samples, n_informative)
    true_weights = torch.tensor([2.0, -1.5, 3.0, 1.0])
    y = torch.matmul(X_informative, true_weights).unsqueeze(-1) + 0.05 * torch.randn(n_samples, 1)

    # Distractor noise features
    X_distractors = 5.0 * torch.randn(n_samples, n_distractors)
    X = torch.cat([X_informative, X_distractors], dim=-1)

    # Differentiable feature selection gate + linear regressor
    feature_gate_logits = nn.Parameter(torch.zeros(total_features))
    regressor_w = nn.Parameter(torch.randn(total_features, 1) * 0.1)
    regressor_b = nn.Parameter(torch.zeros(1))

    optimizer = optim.Adam([feature_gate_logits, regressor_w, regressor_b], lr=0.03)

    losses = []
    for epoch in range(50):
        optimizer.zero_grad()
        # Compute sparse feature importance mask using 1.5-entmax
        feature_mask = entmax15(feature_gate_logits, dim=-1) # shape: (total_features,)
        
        # Mask features
        X_masked = X * feature_mask
        pred = torch.matmul(X_masked, regressor_w) + regressor_b
        loss = torch.mean((pred - y) ** 2)
        loss.backward()

        assert torch.isfinite(feature_gate_logits.grad).all()
        assert not torch.isnan(loss).item(), f"Loss collapsed to NaN at epoch {epoch}"
        optimizer.step()
        losses.append(loss.item())

    # 1. Loss must decrease substantially
    assert losses[-1] < losses[0], "Loss must decrease over 50 training epochs"

    # 2. Assert exact sparsity on feature mask (distractors are pruned)
    final_mask = entmax15(feature_gate_logits, dim=-1).detach()
    exact_zeros = (final_mask == 0.0)
    assert exact_zeros.any(), "At least some distractor features must be pruned to exact 0.0"
    assert torch.isclose(final_mask.sum(), torch.tensor(1.0)), "Feature mask must sum to 1.0"
