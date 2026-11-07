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
from ursina_torch.normalizers import ElasticEntmax


class FeatureSelectionElasticModule(nn.Module):
    """
    Rule 7: Tabular Feature Selection with ElasticEntmax.
    Dynamically learns feature retention sparsity under ElasticNet boundary regularization.
    """
    def __init__(self, in_features=20, hidden_dim=32, init_alpha=1.5, gamma=0.08):
        super().__init__()
        self.mask_generator = nn.Linear(in_features, in_features, bias=True)
        self.encoder = nn.Linear(in_features, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        self.gate = ElasticEntmax(init_alpha=init_alpha, gamma=gamma, l1=0.5, l2=0.5)

    def forward(self, x):
        scores = self.mask_generator(x)
        feature_mask = self.gate(scores, dim=-1)
        gated_x = x * feature_mask
        h = torch.relu(self.encoder(gated_x))
        out = self.head(h)
        return out, feature_mask

    def penalty(self):
        return self.gate.penalty()


def test_rule7_feature_selection_elastic_inductor():
    """Validates Rule 7 with ElasticEntmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    batch_size, num_features = 48, 20
    x = fabric.to_device(torch.randn(batch_size, num_features))
    targets = fabric.to_device(torch.randn(batch_size, 1))

    model = FeatureSelectionElasticModule(in_features=num_features, hidden_dim=32, init_alpha=1.5, gamma=0.1).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_alpha = model.gate.alpha.item()
    init_mask_w = model.mask_generator.weight.clone()
    initial_loss = None

    for epoch in range(20):
        optimizer.zero_grad()
        preds, feature_mask = compiled_model(x)
        loss = criterion(preds, targets) + model.penalty()
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    final_alpha = model.gate.alpha.item()

    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"

    # Verify alpha migration towards 2.0
    assert final_alpha > init_alpha, f"Alpha did not increase towards 2.0: {init_alpha} -> {final_alpha}"
    assert final_alpha <= 2.0, f"Alpha exceeded upper bound: {final_alpha}"

    # Verify exact zeros in feature mask
    assert (feature_mask == 0.0).any(), "Feature mask must contain exact zeros"

    # Verify non-vanishing gradients & parameter update
    assert model.mask_generator.weight.grad is not None
    assert model.mask_generator.weight.grad.abs().max().item() > 1e-5, "Vanishing gradient on mask_generator"
    assert model.gate.theta.grad is not None
    assert model.gate.theta.grad.abs().item() > 1e-6, "Vanishing gradient on gate parameter theta"
    assert (model.mask_generator.weight - init_mask_w).abs().max().item() > 1e-4, "Weights mask_generator did not update"
