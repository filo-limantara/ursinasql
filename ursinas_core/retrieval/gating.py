# HMAC-SHA256: ee09263be9ce63bbe84f3afe1dd56686611b6a09edf5121eebed736c1e9dfabf
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.retrieval.gating\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Learned Dynamic Retrieval Gating Head for Hybrid Search.\n    \n    Mathematical Formulation:\n        h = [q_adapted; u_curr]\n        alpha = clamp(sigmoid(W2 · GELU(W1 · h + b1) + b2), min=0.01, max=0.99)\n    \n    Where alpha in (0, 1) balances Dense Vector vs Lexical BM25 score fusion:\n        S_hybrid = alpha · S_dense + (1 - alpha) · S_bm25\n    \n    Guarantees:\n    1. Symmetric Gradient Preservation: Clamped away from 0.0 and 1.0 to prevent gradient starvation.\n    2. Neutral Initialization: Default bias yields alpha ~= 0.5 prior.\n    3. Differentiable Link: Exposes autograd gradients to both query, user state, and head parameters.\n    '
    from typing import Optional, Union
    import torch
    import torch.nn as nn
    __all__ = ['RetrievalGatingHead']

    class RetrievalGatingHead(nn.Module):
        """Dynamic neural gating module predicting hybrid fusion weight alpha."""

        def __init__(self, query_dim: int=1024, user_dim: Optional[int]=None, hidden_dim: Optional[int]=None, min_alpha: float=0.01, max_alpha: float=0.99) -> None:
            """Initialize RetrievalGatingHead.
    
            Args:
                query_dim: Dimensionality of query vector D.
                user_dim: Dimensionality of user state vector Du. Defaults to query_dim.
                hidden_dim: Hidden layer size for gating MLP. Defaults to max(32, query_dim // 4).
                min_alpha: Lower bound for alpha to preserve bidirectional gradient flow.
                max_alpha: Upper bound for alpha.
            """
            super().__init__()
            self.query_dim = query_dim
            self.user_dim = user_dim if user_dim is not None else query_dim
            self.min_alpha = min_alpha
            self.max_alpha = max_alpha
            in_dim = self.query_dim + self.user_dim
            h_dim = hidden_dim if hidden_dim is not None else max(32, in_dim // 4)
            self.net = nn.Sequential(nn.Linear(in_dim, h_dim), nn.GELU(), nn.Linear(h_dim, 1))
            nn.init.normal_(self.net[0].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.net[0].bias)
            nn.init.normal_(self.net[2].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, q: torch.Tensor, u: Optional[torch.Tensor]=None, as_float: bool=False) -> Union[torch.Tensor, float]:
            """Compute the dynamic fusion weight alpha in (0, 1).
    
            Args:
                q: Query vector tensor of shape (D,) or (B, D).
                u: Optional user state vector of shape (Du,) or (B, Du). If None, zeros are used.
                as_float: If True and input is a single vector, returns a Python float.
    
            Returns:
                alpha: Scalar float or tensor of shape (B, 1) or (1,) clamped in [min_alpha, max_alpha].
            """
            is_1d = q.ndim == 1
            if is_1d:
                q = q.unsqueeze(0)
            batch_size = q.size(0)
            device = q.device
            dtype = q.dtype
            if u is None:
                u = torch.zeros(batch_size, self.user_dim, device=device, dtype=dtype)
            elif u.ndim == 1:
                u = u.unsqueeze(0)
            h = torch.cat([q, u], dim=-1)
            logits = self.net(h)
            raw_alpha = torch.sigmoid(logits)
            alpha = torch.clamp(raw_alpha, min=self.min_alpha, max=self.max_alpha)
            if is_1d and as_float:
                return float(alpha.item())
            return alpha.squeeze(0) if is_1d else alpha
finally:
    system.watchdog.stop()
    system.exit_sandbox()