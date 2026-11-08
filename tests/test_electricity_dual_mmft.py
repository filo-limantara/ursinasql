import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Load data BEFORE importing ursina_torch
dev_root = Path(__file__).resolve().parent.parent
data_path = dev_root / 'collab/data/electricity.parquet'
if not data_path.exists():
    data_path = dev_root / 'data/electricity.parquet'

df = pd.read_parquet(str(data_path))
feature_cols = ['date', 'day', 'period', 'nswprice', 'nswdemand', 'vicprice', 'vicdemand', 'transfer']
X_raw = df[feature_cols].values.astype(np.float32)
y_raw = df['target'].values.astype(np.int64)

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from ursina_torch.normalizers import entmax15
from ursina_torch import MonotonicTensor

class FlatMLP(nn.Module):
    def __init__(self, in_features=8, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )
    def forward(self, x):
        return self.net(x)

class DualMMFTMoENetwork(nn.Module):
    def __init__(self, in_features=8, num_routes=4, num_classes=2, mins=None, maxs=None, num_basis=6):
        super().__init__()
        self.num_routes = num_routes
        self.router = MonotonicTensor(in_features, num_routes, num_basis=num_basis, mins=mins, maxs=maxs)
        self.experts = nn.ModuleList([
            MonotonicTensor(in_features, num_classes, num_basis=num_basis, mins=mins, maxs=maxs)
            for _ in range(num_routes)
        ])
        self.cluster_priors = nn.Parameter(torch.zeros(num_routes, num_classes))

    def forward(self, x):
        route_scores = self.router(x)
        alpha = entmax15(route_scores, dim=-1)
        expert_outs = torch.stack([
            self.experts[k](x) + self.cluster_priors[k].unsqueeze(0)
            for k in range(self.num_routes)
        ], dim=1)
        blended = (expert_outs * alpha.unsqueeze(-1)).sum(dim=1)
        return blended, alpha

def test_electricity_dual_mmft_vs_mlp():
    torch.manual_seed(42)
    np.random.seed(42)
    
    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    x_mins = torch.tensor(X_train.min(axis=0), dtype=torch.float32, device=device)
    x_maxs = torch.tensor(X_train.max(axis=0), dtype=torch.float32, device=device)
    
    Xt_train = torch.tensor(X_train, device=device)
    yt_train = torch.tensor(y_train, device=device)
    Xt_test = torch.tensor(X_test, device=device)
    yt_test = torch.tensor(y_test, device=device)
    
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Xt_train, yt_train),
        batch_size=256,
        shuffle=True
    )
    
    # Train Flat MLP (10 epochs)
    mlp = FlatMLP(8, 2).to(device)
    opt_mlp = optim.Adam(mlp.parameters(), lr=0.015)
    crit = nn.CrossEntropyLoss()
    for ep in range(10):
        mlp.train()
        for xb, yb in train_loader:
            opt_mlp.zero_grad()
            loss = crit(mlp(xb), yb)
            loss.backward()
            opt_mlp.step()
            
    mlp.eval()
    with torch.no_grad():
        acc_mlp = (mlp(Xt_test).argmax(dim=-1) == yt_test).float().mean().item()
        
    # Train Dual-MMFT + Entmax15 (10 epochs)
    moe = DualMMFTMoENetwork(8, num_routes=4, num_classes=2, mins=x_mins, maxs=x_maxs, num_basis=6).to(device)
    opt_moe = optim.Adam(moe.parameters(), lr=0.015)
    for ep in range(10):
        moe.train()
        for xb, yb in train_loader:
            opt_moe.zero_grad()
            out, _ = moe(xb)
            loss = crit(out, yb)
            loss.backward()
            opt_moe.step()
            
    moe.eval()
    with torch.no_grad():
        out, alpha = moe(Xt_test)
        acc_moe = (out.argmax(dim=-1) == yt_test).float().mean().item()
        zeros_pct = (alpha == 0.0).float().mean().item() * 100.0
        
    assert acc_moe > acc_mlp, f"Dual-MMFT ({acc_moe*100:.2f}%) did not beat Flat MLP ({acc_mlp*100:.2f}%)"
    assert zeros_pct > 15.0, f"Expected routing sparsity > 15%, got {zeros_pct:.1f}%"

