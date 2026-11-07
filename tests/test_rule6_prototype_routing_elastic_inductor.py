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


class PrototypeRoutingElasticModule(nn.Module):
    """
    Rule 6: Prototype Routing with ElasticEntmax.
    Dynamically discovers cluster sparsity per entity with ElasticNet regularization.
    """
    def __init__(self, in_dim=16, num_prototypes=8, proto_dim=16, init_alpha=1.5, gamma=0.08):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, proto_dim, bias=False)
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, proto_dim))
        self.proto_values = nn.Linear(proto_dim, 1)
        self.gate = ElasticEntmax(init_alpha=init_alpha, gamma=gamma, l1=0.5, l2=0.5)

    def forward(self, x):
        h = self.in_proj(x)
        scores = torch.matmul(h, self.prototypes.t()) / (h.shape[-1] ** 0.5)
        routing_weights = self.gate(scores, dim=-1)
        routed_proto = torch.matmul(routing_weights, self.prototypes)
        out = self.proto_values(routed_proto)
        return out, routing_weights

    def penalty(self):
        return self.gate.penalty()


def test_rule6_prototype_routing_elastic_inductor():
    """Validates Rule 6 with ElasticEntmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    batch_size, in_dim, num_prototypes = 32, 16, 8
    x = fabric.to_device(torch.randn(batch_size, in_dim))
    targets = fabric.to_device(torch.randn(batch_size, 1))

    model = PrototypeRoutingElasticModule(in_dim=in_dim, num_prototypes=num_prototypes, proto_dim=16, init_alpha=1.5, gamma=0.1).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_alpha = model.gate.alpha.item()
    init_prototypes = model.prototypes.clone()
    initial_loss = None

    for epoch in range(20):
        optimizer.zero_grad()
        preds, routing_weights = compiled_model(x)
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

    # Verify exact zeros in routing
    assert (routing_weights == 0.0).any(), "Routing weights must contain exact zeros"

    # Verify non-vanishing gradients & parameter update
    assert model.prototypes.grad is not None
    assert model.prototypes.grad.abs().max().item() > 1e-5, "Vanishing gradient on prototypes"
    assert model.gate.theta.grad is not None
    assert model.gate.theta.grad.abs().item() > 1e-6, "Vanishing gradient on gate parameter theta"
    assert (model.prototypes - init_prototypes).abs().max().item() > 1e-4, "Prototypes did not update"
