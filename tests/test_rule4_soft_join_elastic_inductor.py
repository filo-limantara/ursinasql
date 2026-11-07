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


class SoftJoinElasticModule(nn.Module):
    """
    Rule 4: Soft-JOIN with ElasticEntmax.
    Cross-table matching with learnable alpha and boundary regularizer toward 2.0.
    """
    def __init__(self, key_dim=16, feature_dim=32, init_alpha=1.5, gamma=0.05):
        super().__init__()
        self.proj_a = nn.Linear(key_dim, key_dim, bias=False)
        self.proj_b = nn.Linear(key_dim, key_dim, bias=False)
        self.feature_mlp = nn.Linear(feature_dim, 1)
        self.gate = ElasticEntmax(init_alpha=init_alpha, gamma=gamma, l1=0.5, l2=0.5)

    def forward(self, keys_a, keys_b, features_b):
        ka = self.proj_a(keys_a)
        kb = self.proj_b(keys_b)
        scores = torch.matmul(ka, kb.t()) / (ka.shape[-1] ** 0.5)
        
        # Adaptive sparsity via ElasticEntmax
        join_matrix = self.gate(scores, dim=-1)
        joined_features = torch.matmul(join_matrix, features_b)
        out = self.feature_mlp(joined_features)
        return out, join_matrix

    def penalty(self):
        return self.gate.penalty()


def test_rule4_soft_join_elastic_inductor():
    """Validates Rule 4 with ElasticEntmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    n_a, m_b, k_dim, f_dim = 16, 32, 16, 32
    keys_a = fabric.to_device(torch.randn(n_a, k_dim))
    keys_b = fabric.to_device(torch.randn(m_b, k_dim))
    features_b = fabric.to_device(torch.randn(m_b, f_dim))
    targets = fabric.to_device(torch.randn(n_a, 1))

    model = SoftJoinElasticModule(key_dim=k_dim, feature_dim=f_dim, init_alpha=1.5, gamma=0.1).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_alpha = model.gate.alpha.item()
    init_w_a = model.proj_a.weight.clone()
    initial_loss = None

    for epoch in range(20):
        optimizer.zero_grad()
        preds, join_matrix = compiled_model(keys_a, keys_b, features_b)
        loss = criterion(preds, targets) + model.penalty()
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    final_alpha = model.gate.alpha.item()

    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"
    
    # Assert alpha migrated towards 2.0 under ElasticNet boundary penalty
    assert final_alpha > init_alpha, f"Alpha did not increase towards 2.0: {init_alpha} -> {final_alpha}"
    assert final_alpha <= 2.0, f"Alpha exceeded upper bound 2.0: {final_alpha}"

    # Verify exact zeros exist
    assert (join_matrix == 0.0).any(), "Join matrix must contain exact zeros"

    # Verify non-vanishing gradients & parameter update
    assert model.proj_a.weight.grad is not None
    assert model.proj_a.weight.grad.abs().max().item() > 1e-5, "Vanishing gradient on proj_a"
    assert model.gate.theta.grad is not None
    assert model.gate.theta.grad.abs().item() > 1e-6, "Vanishing gradient on gate parameter theta"
    assert (model.proj_a.weight - init_w_a).abs().max().item() > 1e-4, "Weights proj_a did not update"
