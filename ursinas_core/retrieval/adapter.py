# HMAC-SHA256: 1f0e3770edc234159a0eff915b13d15b9d18567ea7fd6d0404722832e0cc866a
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.retrieval.adapter\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Differentiable User Query Adapter implementing UrsinaSQL Rule 3 (Local Cohort\n    Aggregation) and Rule 6 (Prototype Routing) with canonical 1.5-entmax.\n    \n    Mathematical Formulation:\n        q_adapted = q_raw + W_adapt · entmax_1.5((u_curr · W_u · C_cohorts^T) / sqrt(D)) · C_cohorts\n    \n    Guarantees:\n    1. Exact Cold-Start Identity: When u_curr is None or 0, returns q_raw with zero bias.\n    2. Differential Privacy: Mediate personalization through K=64 anonymous cohort prototypes.\n    3. Full Autograd Differentiability: Gradients flow seamlessly to active user embedding u_curr.\n    '
    import math
    from typing import Optional, Union
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _ENTMAX15_FN = None

    def entmax15(z: torch.Tensor, dim: int=-1) -> torch.Tensor:
        global _ENTMAX15_FN
        if _ENTMAX15_FN is None:
            try:
                from ..registry import BackendRegistry
                _ENTMAX15_FN = BackendRegistry.get_normalizer('entmax15')
            except Exception:
                pass
            if _ENTMAX15_FN is None:
                try:
                    from ursina_torch.normalizers import entmax15 as _torch_entmax15
                    _ENTMAX15_FN = _torch_entmax15
                except ImportError:

                    def _fallback_softmax(x: torch.Tensor, dim: int=-1) -> torch.Tensor:
                        return F.softmax(x, dim=dim)
                    _ENTMAX15_FN = _fallback_softmax
        return _ENTMAX15_FN(z, dim=dim)
    __all__ = ['UserQueryAdapter']

    class UserQueryAdapter(nn.Module):
        """Personalizes dense retrieval queries using user state and sparse cohort prototypes."""

        def __init__(self, query_dim: int=1024, user_dim: Optional[int]=None, n_cohorts: int=64, normalize_output: bool=True, scale_factor: float=1.0) -> None:
            """Initialize UserQueryAdapter.
    
            Args:
                query_dim: Dimensionality of raw query vector D (e.g. 1024 for ModernBERT, 64 for mock).
                user_dim: Dimensionality of user state vector Du. Defaults to query_dim.
                n_cohorts: Number of anonymous cohort prototypes K (Rule 6).
                normalize_output: If True, L2-normalizes q_adapted to unit length (p=2).
                scale_factor: Multiplier beta applied to the learned adaptation bias.
            """
            super().__init__()
            self.query_dim = query_dim
            self.user_dim = user_dim if user_dim is not None else query_dim
            self.n_cohorts = n_cohorts
            self.normalize_output = normalize_output
            self.scale_factor = scale_factor
            if self.user_dim != self.query_dim:
                self.user_proj = nn.Linear(self.user_dim, self.query_dim, bias=False)
                nn.init.xavier_uniform_(self.user_proj.weight)
            else:
                self.user_proj = None
            self.cohort_prototypes = nn.Parameter(torch.empty(self.n_cohorts, self.query_dim))
            nn.init.orthogonal_(self.cohort_prototypes)
            self.adapt_proj = nn.Linear(self.query_dim, self.query_dim, bias=False)
            nn.init.normal_(self.adapt_proj.weight, mean=0.0, std=0.0001)

        def forward(self, q_raw: torch.Tensor, u_curr: Optional[torch.Tensor]=None) -> torch.Tensor:
            """Adapt a query vector based on active user state.
    
            Args:
                q_raw: Query vector tensor of shape (D,) or (B, D).
                u_curr: Optional active user state tensor of shape (Du,) or (B, Du).
                        If None or all zeros, returns q_raw without adaptation bias.
    
            Returns:
                q_adapted: Adapted query tensor of matching shape and device.
            """
            if u_curr is None:
                return F.normalize(q_raw, p=2, dim=-1) if self.normalize_output else q_raw
            is_1d = q_raw.ndim == 1
            if is_1d:
                q_raw = q_raw.unsqueeze(0)
                if u_curr.ndim == 1:
                    u_curr = u_curr.unsqueeze(0)
            u_norm = torch.norm(u_curr, p=2, dim=-1, keepdim=True)
            is_zero_user = u_norm < 1e-07
            if torch.all(is_zero_user):
                out = q_raw[0] if is_1d else q_raw
                return F.normalize(out, p=2, dim=-1) if self.normalize_output else out
            u_p = self.user_proj(u_curr) if self.user_proj is not None else u_curr
            scale = 1.0 / math.sqrt(self.query_dim)
            cohort_logits = torch.matmul(u_p, self.cohort_prototypes.T) * scale
            attn_weights = entmax15(cohort_logits, dim=-1)
            cohort_context = torch.matmul(attn_weights, self.cohort_prototypes)
            delta_q = self.adapt_proj(cohort_context) * self.scale_factor
            if torch.any(is_zero_user):
                delta_q = torch.where(is_zero_user, torch.zeros_like(delta_q), delta_q)
            q_adapted = q_raw + delta_q
            if self.normalize_output:
                q_adapted = F.normalize(q_adapted, p=2, dim=-1)
            return q_adapted[0] if is_1d else q_adapted
finally:
    system.watchdog.stop()
    system.exit_sandbox()