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


class SoftJoinEntmax15Module(nn.Module):
    """
    Rule 4: Soft-JOIN with Closed-Form 1.5-entmax.
    Cross-table entity resolution matching Table A keys to Table B keys.
    """
    def __init__(self, key_dim=16, feature_dim=32):
        super().__init__()
        self.proj_a = nn.Linear(key_dim, key_dim, bias=False)
        self.proj_b = nn.Linear(key_dim, key_dim, bias=False)
        self.feature_mlp = nn.Linear(feature_dim, 1)

    def forward(self, keys_a, keys_b, features_b):
        # Projected cross-table matching
        ka = self.proj_a(keys_a)
        kb = self.proj_b(keys_b)
        scores = torch.matmul(ka, kb.t()) / (ka.shape[-1] ** 0.5)
        
        # 1.5-entmax produces sparse join matrix with exact zeros
        join_matrix = entmax15(scores, dim=-1)
        
        # Aggregate features from Table B to Table A
        joined_features = torch.matmul(join_matrix, features_b)
        out = self.feature_mlp(joined_features)
        return out, join_matrix


def test_rule4_soft_join_entmax15_inductor():
    """Validates Rule 4 with 1.5-entmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    n_a, m_b, k_dim, f_dim = 16, 32, 16, 32
    keys_a = torch.randn(n_a, k_dim)
    keys_b = torch.randn(m_b, k_dim)
    features_b = torch.randn(m_b, f_dim)
    targets = torch.randn(n_a, 1)

    keys_a = fabric.to_device(keys_a)
    keys_b = fabric.to_device(keys_b)
    features_b = fabric.to_device(features_b)
    targets = fabric.to_device(targets)

    model = SoftJoinEntmax15Module(key_dim=k_dim, feature_dim=f_dim).to(fabric.device)
    # Inductor compilation with zero graph breaks
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_w_a = model.proj_a.weight.clone()
    init_w_b = model.proj_b.weight.clone()
    initial_loss = None

    for epoch in range(15):
        optimizer.zero_grad()
        preds, join_matrix = compiled_model(keys_a, keys_b, features_b)
        loss = criterion(preds, targets)
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"

    # Verify sparsity: exact zeros in join matrix > 50%
    sparsity = (join_matrix == 0.0).float().mean().item()
    assert sparsity > 0.50, f"Expected sparse join matrix >50% zeros; got {sparsity:.2%}"

    # Verify rows sum to 1.0
    row_sums = join_matrix.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4), "Join rows must sum to 1.0"

    # Verify non-vanishing gradients & parameter update
    assert model.proj_a.weight.grad is not None
    assert model.proj_a.weight.grad.abs().max().item() > 1e-5, "Vanishing gradient on proj_a"
    assert (model.proj_a.weight - init_w_a).abs().max().item() > 1e-4, "Weights proj_a did not update"
    assert (model.proj_b.weight - init_w_b).abs().max().item() > 1e-4, "Weights proj_b did not update"
