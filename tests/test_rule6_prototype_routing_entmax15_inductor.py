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


class PrototypeRoutingEntmax15Module(nn.Module):
    """
    Rule 6: Relational Prototype Routing (Soft-GAT / MoE) with 1.5-entmax.
    Routes entities to a sparse set of auditable prototype clusters without dead prototypes.
    """
    def __init__(self, in_dim=16, num_prototypes=8, proto_dim=16):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, proto_dim, bias=False)
        self.prototypes = nn.Parameter(torch.randn(num_prototypes, proto_dim))
        self.proto_values = nn.Linear(proto_dim, 1)

    def forward(self, x):
        h = self.in_proj(x) # (batch, proto_dim)
        scores = torch.matmul(h, self.prototypes.t()) / (h.shape[-1] ** 0.5) # (batch, num_prototypes)
        
        # 1.5-entmax prototype assignment
        routing_weights = entmax15(scores, dim=-1) # (batch, num_prototypes)
        routed_proto = torch.matmul(routing_weights, self.prototypes) # (batch, proto_dim)
        out = self.proto_values(routed_proto)
        return out, routing_weights


def test_rule6_prototype_routing_entmax15_inductor():
    """Validates Rule 6 with 1.5-entmax under TorchInductor compilation and Lightning Fabric."""
    assert setup_inductor_environment(), "MSVC C++ environment not ready"
    accelerator = "cuda" if torch.cuda.is_available() else "cpu"
    fabric = Fabric(accelerator=accelerator, devices=1)
    fabric.launch()

    torch.manual_seed(42)
    batch_size, in_dim, num_prototypes = 32, 16, 8
    x = fabric.to_device(torch.randn(batch_size, in_dim))
    targets = fabric.to_device(torch.randn(batch_size, 1))

    model = PrototypeRoutingEntmax15Module(in_dim=in_dim, num_prototypes=num_prototypes, proto_dim=16).to(fabric.device)
    compiled_model = torch.compile(model, backend="inductor", mode="default")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    optimizer = fabric.setup_optimizers(optimizer)
    criterion = nn.MSELoss()

    init_prototypes = model.prototypes.clone()
    initial_loss = None

    for epoch in range(15):
        optimizer.zero_grad()
        preds, routing_weights = compiled_model(x)
        loss = criterion(preds, targets)
        fabric.backward(loss)
        optimizer.step()

        if epoch == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    assert not torch.isnan(loss), "Loss became NaN"
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss} -> {final_loss}"

    # Verify prototype sparsity: exact zeros in assignment matrix
    sparsity = (routing_weights == 0.0).float().mean().item()
    assert sparsity > 0.40, f"Expected prototype sparsity >40%; got {sparsity:.2%}"

    # Verify non-vanishing gradients & parameter update
    assert model.prototypes.grad is not None
    assert model.prototypes.grad.abs().max().item() > 1e-5, "Vanishing gradient on prototypes"
    assert (model.prototypes - init_prototypes).abs().max().item() > 1e-4, "Prototypes did not update"
