import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Load data BEFORE importing ursina_torch to prevent solidthon sandbox import hook conflict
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

class SparseFeatureInteractionAttention(nn.Module):
    def __init__(self, in_features, num_classes=2, embed_dim=8):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.feat_emb = nn.Parameter(torch.randn(in_features, embed_dim) * 0.1)
        self.interaction_weights = nn.Parameter(torch.randn(num_classes, in_features, in_features) * 0.05)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, u):
        B, D = u.shape
        tokens = u.unsqueeze(-1) * self.feat_emb.unsqueeze(0)
        Q = self.q_proj(tokens)
        K = self.k_proj(tokens)
        scores = torch.bmm(Q, K.transpose(1, 2)) / (self.embed_dim ** 0.5)
        scores_sym = 0.5 * (scores + scores.transpose(1, 2))
        diag_mask = torch.eye(D, device=u.device).bool().unsqueeze(0)
        scores_sym = scores_sym.masked_fill(diag_mask, -1e4)
        A = entmax15(scores_sym, dim=-1)
        outer_u = u.unsqueeze(2) * u.unsqueeze(1)
        active_pairs = (A * outer_u).unsqueeze(1)
        pairwise_logits = (active_pairs * self.interaction_weights.unsqueeze(0)).sum(dim=[2, 3]) * 0.5
        return pairwise_logits, A

class AttentiveDualMMFT(nn.Module):
    def __init__(self, in_features=8, num_routes=6, num_classes=2, mins=None, maxs=None, num_basis=6):
        super().__init__()
        self.num_routes = num_routes
        self.num_classes = num_classes
        self.router = MonotonicTensor(in_features, num_routes, num_basis=num_basis, mins=mins, maxs=maxs)
        self.main_experts = nn.ModuleList([
            MonotonicTensor(in_features, num_classes, num_basis=num_basis, mins=mins, maxs=maxs)
            for _ in range(num_routes)
        ])
        self.interaction_experts = nn.ModuleList([
            SparseFeatureInteractionAttention(in_features, num_classes=num_classes, embed_dim=8)
            for _ in range(num_routes)
        ])
        self.cluster_priors = nn.Parameter(torch.zeros(num_routes, num_classes))

    def forward(self, x):
        route_scores = self.router(x)
        alpha = entmax15(route_scores, dim=-1)
        expert_outs = []
        attns = []
        for k in range(self.num_routes):
            main_logits = self.main_experts[k](x)
            u_feat = self.main_experts[k].transform_features(x).mean(dim=1)
            interact_logits, A = self.interaction_experts[k](u_feat)
            total_k = main_logits + interact_logits + self.cluster_priors[k].unsqueeze(0)
            expert_outs.append(total_k)
            attns.append(A)
        stacked_experts = torch.stack(expert_outs, dim=1)
        blended = (stacked_experts * alpha.unsqueeze(-1)).sum(dim=1)
        return blended, alpha, attns

def test_attentive_dual_mmft_10_epochs():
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
    
    model = AttentiveDualMMFT(8, num_routes=6, num_classes=2, mins=x_mins, maxs=x_maxs, num_basis=6).to(device)
    opt = optim.Adam(model.parameters(), lr=0.015)
    crit = nn.CrossEntropyLoss()
    
    initial_loss = None
    final_loss = None
    
    for ep in range(10):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            out, alpha, _ = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        ep_loss = total_loss / len(train_loader)
        if ep == 0:
            initial_loss = ep_loss
        if ep == 9:
            final_loss = ep_loss
            
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"
    
    model.eval()
    with torch.no_grad():
        out, alpha, attns = model(Xt_test)
        acc = (out.argmax(dim=-1) == yt_test).float().mean().item()
        route_zeros = (alpha == 0.0).float().mean().item() * 100
        pair_zeros = (attns[0] == 0.0).float().mean().item() * 100
        
    assert acc >= 0.80, f"Expected Test Accuracy >= 80%, got {acc*100:.2f}%"
    assert pair_zeros >= 50.0, f"Expected Pairwise Sparsity >= 50%, got {pair_zeros:.1f}%"
    assert route_zeros >= 20.0, f"Expected Route Sparsity >= 20%, got {route_zeros:.1f}%"

