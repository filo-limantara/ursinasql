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


class FeatureSelectionEntmax15Module(nn.Module):
    """
    Rule 7: Tabular Feature Selection Attention with Closed-Form 1.5-entmax.
    Acts as a differentiable L0 feature selector, discarding noisy distractor columns.
    """
    def __init__(self, in_features=20, hidden_dim=32):
        super().__init__()
        self.mask_generator = nn.Linear(in_features, in_features, bias=True)
        self.encoder = nn.Linear(in_features, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # 1. Compute column importance scores
        scores = self.mask_generator(x) # (batch, in_features)
        
        # 2. 1.5-entmax selects salient tabular columns, zeroes out distractors
        feature_mask = entmax15(scores, dim=-1) # (batch, in_features)
        
        # 3. Gated feature representation
        gated_x = x * feature_mask
        h = torch.relu(self.encoder(gated_x))
        out = self.head(h)
        return out, feature_mask


def test_rule7_feature_selection_entmax15_inductor():
    """Validates Rule 7 with 1.5-entmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    batch_size, num_features = 48, 20
    x = fabric.to_device(torch.randn(batch_size, num_features))
    targets = fabric.to_device(torch.randn(batch_size, 1))

    model = FeatureSelectionEntmax15Module(in_features=num_features, hidden_dim=32).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_mask_w = model.mask_generator.weight.clone()
    initial_loss = None

    for epoch in range(15):
        optimizer.zero_grad()
        preds, feature_mask = compiled_model(x)
        loss = criterion(preds, targets)
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"

    # Verify column selection sparsity: exact zeros in feature mask
    sparsity = (feature_mask == 0.0).float().mean().item()
    assert sparsity > 0.40, f"Expected tabular feature sparsity >40%; got {sparsity:.2%}"

    # Verify non-vanishing gradients & parameter update
    assert model.mask_generator.weight.grad is not None
    assert model.mask_generator.weight.grad.abs().max().item() > 1e-5, "Vanishing gradient on mask_generator"
    assert (model.mask_generator.weight - init_mask_w).abs().max().item() > 1e-4, "Weights mask_generator did not update"
