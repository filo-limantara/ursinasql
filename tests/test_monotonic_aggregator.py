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
from sklearn.metrics import roc_auc_score, accuracy_score
from ursina_torch.normalizers import entmax15
from ursina_torch import MonotonicTensor

class MonotonicAggregator(nn.Module):
    def __init__(self, in_channels, num_classes=2, num_basis=4, score_bound=15.0, device='cpu'):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        mins = torch.full((in_channels,), -score_bound, device=device)
        maxs = torch.full((in_channels,), score_bound, device=device)
        
        self.class_aggregators = nn.ModuleList([
            MonotonicTensor(in_channels, 1, num_basis=num_basis, mins=mins, maxs=maxs)
            for _ in range(num_classes)
        ])
        for m in self.class_aggregators:
            m.linear_weights.data.abs_().add_(0.1)

    def forward(self, channels_list):
        stacked = torch.stack(channels_list, dim=-1)
        out_logits = []
        for c in range(self.num_classes):
            chan_c = stacked[:, c, :]
            f_val = self.class_aggregators[c].transform_features(chan_c)
            w = torch.abs(self.class_aggregators[c].linear_weights)
            logit_c = (f_val * w.unsqueeze(0)).sum(dim=-1) + self.class_aggregators[c].bias
            out_logits.append(logit_c)
        return torch.cat(out_logits, dim=-1)

class SparseFeatureInteractionAttention(nn.Module):
    def __init__(self, in_features, num_classes=2, embed_dim=8):
        super().__init__()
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

class LocalAttentiveMonotonicAgg(nn.Module):
    def __init__(self, in_features=8, num_routes=6, num_classes=2, mins=None, maxs=None, device='cpu'):
        super().__init__()
        self.num_routes = num_routes
        self.router = MonotonicTensor(in_features, num_routes, num_basis=6, mins=mins, maxs=maxs)
        self.main_experts = nn.ModuleList([
            MonotonicTensor(in_features, num_classes, num_basis=6, mins=mins, maxs=maxs)
            for _ in range(num_routes)
        ])
        self.interaction_experts = nn.ModuleList([
            SparseFeatureInteractionAttention(in_features, num_classes=num_classes)
            for _ in range(num_routes)
        ])
        self.cluster_priors = nn.Parameter(torch.zeros(num_routes, num_classes))
        self.aggregator = MonotonicAggregator(in_channels=2, num_classes=num_classes, num_basis=4, device=device)

    def forward(self, x):
        alpha = entmax15(self.router(x), dim=-1)
        main_outs = []
        interact_outs = []
        for k in range(self.num_routes):
            main_logits = self.main_experts[k](x) + self.cluster_priors[k].unsqueeze(0)
            u_feat = self.main_experts[k].transform_features(x).mean(dim=1)
            interact_logits, _ = self.interaction_experts[k](u_feat)
            main_outs.append(main_logits)
            interact_outs.append(interact_logits)
        
        blended_1d = (torch.stack(main_outs, dim=1) * alpha.unsqueeze(-1)).sum(dim=1)
        blended_2d = (torch.stack(interact_outs, dim=1) * alpha.unsqueeze(-1)).sum(dim=1)
        logits = self.aggregator([blended_1d, blended_2d])
        return logits

def test_monotonic_aggregator_mathematical_guarantee():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    agg = MonotonicAggregator(in_channels=2, num_classes=2, num_basis=4, device=device).to(device)
    
    # Probe monotonicity: increasing input channel 0 should produce non-decreasing output
    c1 = torch.linspace(-5.0, 5.0, 100, device=device).unsqueeze(1).repeat(1, 2) # (100, 2)
    c2 = torch.zeros(100, 2, device=device) # fixed
    
    with torch.no_grad():
        out = agg([c1, c2]) # (100, 2)
        diffs_class0 = out[1:, 0] - out[:-1, 0]
        diffs_class1 = out[1:, 1] - out[:-1, 1]
        
    assert torch.all(diffs_class0 >= -1e-5), "Monotonic aggregator violated monotonicity on class 0!"
    assert torch.all(diffs_class1 >= -1e-5), "Monotonic aggregator violated monotonicity on class 1!"

def test_monotonic_aggregator_10_epochs():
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
    
    model = LocalAttentiveMonotonicAgg(8, 6, 2, mins=x_mins, maxs=x_maxs, device=device).to(device)
    opt = optim.Adam(model.parameters(), lr=0.015)
    crit = nn.CrossEntropyLoss()
    
    initial_loss = None
    final_loss = None
    
    for ep in range(10):
        model.train()
        tot = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * xb.size(0)
        ep_loss = tot / len(Xt_train)
        if ep == 0:
            initial_loss = ep_loss
        if ep == 9:
            final_loss = ep_loss
            
    assert final_loss < initial_loss, f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"
    
    model.eval()
    with torch.no_grad():
        out = model(Xt_test)
        probs = torch.softmax(out, dim=-1)[:, 1].cpu().numpy()
        preds = out.argmax(dim=-1).cpu().numpy()
        acc = accuracy_score(y_test, preds) * 100.0
        auc = roc_auc_score(y_test, probs) * 100.0
        
    assert acc >= 80.0, f"Expected Test Accuracy >= 80%, got {acc:.2f}%"
    assert auc >= 88.0, f"Expected Test AUC >= 88%, got {auc:.2f}%"

