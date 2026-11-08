import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Dict, Tuple

class MonotonicTensor(nn.Module):
    """
    Multivariate Monotonic Feature Transform (MMFT) Layer.
    
    Implements an inherently interpretable Generalized Additive Model (GAM) node:
        y_j(x) = sum_{i=1}^{D_in} W_{j, i} * f_{j, i}(x_i) + b_j
        
    Where each univariate curve f_{j, i}(x_i) is guaranteed to be strictly monotonic:
        f'_{j, i}(x_i) = softplus(s_{j, i} + sum_{k=1}^K w_{j, i, k} * sin(omega_k * x_i + phi_{j, i, k})) > 0
        
    Properties:
    1. Pure Vectorization: No Python loops across outputs or batch elements.
    2. Exact Additivity: Zero cross-feature interaction leakage (d^2 y_j / dx_i dx_k == 0).
    3. Transparent Auditing: Direct univariate spline curve export via explain_curves().
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_basis: int = 8,
        steps: int = 50,
        mins: Optional[Union[torch.Tensor, list]] = None,
        maxs: Optional[Union[torch.Tensor, list]] = None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_basis = num_basis
        self.steps = steps
        
        if mins is None:
            mins = torch.zeros(in_features, dtype=torch.float32)
        elif not isinstance(mins, torch.Tensor):
            mins = torch.tensor(mins, dtype=torch.float32)
            
        if maxs is None:
            maxs = torch.ones(in_features, dtype=torch.float32)
        elif not isinstance(maxs, torch.Tensor):
            maxs = torch.tensor(maxs, dtype=torch.float32)
            
        dev = mins.device
        self.register_buffer('mins', mins)
        self.register_buffer('maxs', maxs)
        
        grids = []
        for i in range(in_features):
            grids.append(torch.linspace(mins[i].item(), maxs[i].item(), steps, device=dev))
        self.register_buffer('grid', torch.stack(grids, dim=0)) # (D_in, steps)
        self.register_buffer('dx', ((maxs - mins) / (steps - 1)).view(1, in_features, 1)) # (1, D_in, 1)
        
        span = (maxs - mins + 1e-6).view(1, in_features, 1)
        freq_scale = 2.0 * 3.141592653589793 / span
        base_freqs = torch.linspace(1, num_basis, num_basis, device=dev).view(1, 1, num_basis)
        
        # Trainable Parameters: shape (out_features, in_features, num_basis)
        self.freqs = nn.Parameter(base_freqs * freq_scale.expand(out_features, in_features, num_basis))
        phases_1d = torch.linspace(0, 2.0 * 3.141592653589793, num_basis, device=dev).unsqueeze(0).unsqueeze(0)
        self.phases = nn.Parameter(phases_1d.expand(out_features, in_features, num_basis).clone())
        self.weights = nn.Parameter(torch.randn(out_features, in_features, num_basis, device=dev) * 0.1)
        self.base_slope = nn.Parameter(torch.ones(out_features, in_features, device=dev), requires_grad=False)
        self.linear_weights = nn.Parameter(torch.randn(out_features, in_features, device=dev) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features, device=dev))

    def _compute_integrals(self) -> torch.Tensor:
        """
        Integrates softplus derivative across static grid using trapezoidal rule.
        Returns tensor of shape (out_features, in_features, steps).
        """
        g = self.grid.unsqueeze(0).unsqueeze(-1) # (1, D_in, steps, 1)
        f = self.freqs.unsqueeze(2)              # (D_out, D_in, 1, K)
        p = self.phases.unsqueeze(2)             # (D_out, D_in, 1, K)
        w = self.weights.unsqueeze(2)            # (D_out, D_in, 1, K)
        
        wave = torch.sin(f * g + p)              # (D_out, D_in, steps, K)
        slope = self.base_slope.unsqueeze(-1) + (w * wave).sum(dim=-1) # (D_out, D_in, steps)
        deriv = F.softplus(slope)                # (D_out, D_in, steps)
        
        trapezoids = 0.5 * self.dx * (deriv[..., :-1] + deriv[..., 1:]) # (D_out, D_in, steps-1)
        zeros = torch.zeros(self.out_features, self.in_features, 1, device=deriv.device)
        integral = torch.cat([zeros, torch.cumsum(trapezoids, dim=-1)], dim=-1) # (D_out, D_in, steps)
        return integral

    def transform_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transforms input tensor x into univariate monotonic representations.
        Input: (B, D_in)
        Output: (B, D_out, D_in) where entry (b, j, i) is f_{j, i}(x_{b, i})
        """
        B, D_in = x.shape
        integral = self._compute_integrals() # (D_out, D_in, steps)
        x_clamped = torch.max(torch.min(x, self.maxs), self.mins)
        
        # Vectorized bucket lookup along grid
        idx_list = []
        for i in range(D_in):
            idx_i = torch.searchsorted(self.grid[i], x_clamped[:, i].contiguous()).clamp(1, self.steps - 1)
            idx_list.append(idx_i)
        idx = torch.stack(idx_list, dim=1) # (B, D_in)
        idx_m1 = idx - 1
        
        # Grid bounds
        x0 = torch.stack([self.grid[i, idx_m1[:, i]] for i in range(D_in)], dim=1) # (B, D_in)
        x1 = torch.stack([self.grid[i, idx[:, i]] for i in range(D_in)], dim=1)    # (B, D_in)
        
        # Permute indices for tensor gather across D_out
        idx_gather = idx.unsqueeze(0).expand(self.out_features, B, D_in).permute(0, 2, 1)      # (D_out, D_in, B)
        idx_m1_gather = idx_m1.unsqueeze(0).expand(self.out_features, B, D_in).permute(0, 2, 1) # (D_out, D_in, B)
        
        y0 = torch.gather(integral, 2, idx_m1_gather).permute(2, 0, 1) # (B, D_out, D_in)
        y1 = torch.gather(integral, 2, idx_gather).permute(2, 0, 1)    # (B, D_out, D_in)
        
        x0_exp = x0.unsqueeze(1)       # (B, 1, D_in)
        x1_exp = x1.unsqueeze(1)       # (B, 1, D_in)
        x_exp = x_clamped.unsqueeze(1) # (B, 1, D_in)
        
        slope = (y1 - y0) / (x1_exp - x0_exp + 1e-8)
        f_val = y0 + slope * (x_exp - x0_exp) # (B, D_out, D_in)
        return f_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        y_j = sum_i (W_{j, i} * f_{j, i}(x_i)) + b_j
        Input: (B, D_in)
        Output: (B, D_out)
        """
        f_val = self.transform_features(x) # (B, D_out, D_in)
        out = (f_val * self.linear_weights.unsqueeze(0)).sum(dim=-1) + self.bias # (B, D_out)
        return out

    def explain_curves(self, num_points: int = 100) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Extracts coordinate curves (x_eval, f_{j, i}(x_eval)) for every output j and feature i.
        Returns a dictionary keyed by 'out_{j}_feat_{i}' with (x_points, y_points).
        Used by regulatory auditors to visualize shape functions directly.
        """
        device = self.linear_weights.device
        curves = {}
        with torch.no_grad():
            for i in range(self.in_features):
                x_eval = torch.linspace(self.mins[i].item(), self.maxs[i].item(), num_points, device=device)
                # Create probe tensor where feature i varies and others are at midpoint
                x_probe = 0.5 * (self.mins + self.maxs).unsqueeze(0).repeat(num_points, 1)
                x_probe[:, i] = x_eval
                f_val = self.transform_features(x_probe) # (num_points, D_out, D_in)
                for j in range(self.out_features):
                    curves[f"out_{j}_feat_{i}"] = (x_eval.cpu(), f_val[:, j, i].cpu())
        return curves

# Alias for compatibility
MultivariateMonotonicLayer = MonotonicTensor

