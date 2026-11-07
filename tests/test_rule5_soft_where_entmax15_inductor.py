import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightning
from lightning.fabric import Fabric

if sys.modules.get("triton") is None:
    del sys.modules["triton"]
import triton

from ursina_torch.training import setup_inductor_environment
from ursina_torch.normalizers import entmax15


class SoftWhereEntmax15Module(nn.Module):
    """
    Rule 5: Soft-WHERE & CASE-WHEN Predicate Gating with Closed-Form 1.5-entmax.
    Produces exact 0.0 condition masks enabling CBO subtree execution pruning.
    """
    def __init__(self, in_features=16, hidden_dim=32, n_branches=3):
        super().__init__()
        self.cond_linear = nn.Linear(in_features, n_branches)
        self.val_linear = nn.Linear(in_features, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # 1. Evaluate relational predicate condition scores across branches
        cond_scores = self.cond_linear(x) # (batch, n_branches)
        
        # 2. Gate branches using 1.5-entmax
        gate_probs = entmax15(cond_scores, dim=-1) # (batch, n_branches)
        
        # 3. Apply filtered evaluation
        val = torch.relu(self.val_linear(x))
        filtered_val = gate_probs[:, 0:1] * val
        out = self.head(filtered_val)
        return out, gate_probs


def test_rule5_soft_where_entmax15_inductor():
    """Validates Rule 5 with 1.5-entmax under TorchInductor compilation and Lightning Fabric."""
    if sys.modules.get("triton") is None:
        del sys.modules["triton"]
    import triton
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    batch_size, in_dim = 64, 16
    x = fabric.to_device(torch.randn(batch_size, in_dim))
    targets = fabric.to_device(torch.randn(batch_size, 1))

    model = SoftWhereEntmax15Module(in_features=in_dim, hidden_dim=32).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_w_cond = model.cond_linear.weight.clone()
    initial_loss = None

    for epoch in range(15):
        optimizer.zero_grad()
        preds, keep_mask = compiled_model(x)
        loss = criterion(preds, targets)
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"

    # Verify exact zeros in condition mask
    exact_zeros = (keep_mask == 0.0)
    assert exact_zeros.any(), "Soft-WHERE mask must produce exact 0.0 values for pruned rows"

    # Verify non-vanishing gradients & parameter update
    assert model.cond_linear.weight.grad is not None
    assert model.cond_linear.weight.grad.abs().max().item() > 1e-5, "Vanishing gradient on cond_linear"
    assert (model.cond_linear.weight - init_w_cond).abs().max().item() > 1e-4, "Weights cond_linear did not update"
