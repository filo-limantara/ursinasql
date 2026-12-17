"""Phase 2a Autograd & Gradient-Control Runtime Primitives for UrsinaTorch."""

from __future__ import annotations

from typing import Optional, Sequence, Union
import torch


class _GradReverseFn(torch.autograd.Function):
    """Gradient Reversal Layer (Ganin & Lempitsky): identity forward, -alpha * grad backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: Union[float, torch.Tensor]):
        ctx.alpha = alpha.detach() if torch.is_tensor(alpha) else float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if grad_output is None:
            return None, None
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: Union[float, torch.Tensor] = 1.0) -> torch.Tensor:
    """Identity in forward pass; multiplies backward gradients by `-alpha`."""
    return _GradReverseFn.apply(x, alpha)


def stop_grad(x: torch.Tensor) -> torch.Tensor:
    """Detaches `x` from the autograd graph (`sg[x]`)."""
    return x.detach()


def compute_grad(
    y: torch.Tensor,
    x: torch.Tensor,
    cols_idx: Optional[Sequence[int]] = None,
    squeeze_dim: Optional[int] = None,
) -> torch.Tensor:
    """Computes higher-order-compatible `dy/dx` via `torch.autograd.grad(..., create_graph=True)`."""
    if not torch.is_tensor(x):
        raise TypeError(f"GRAD(y, x) target `x` must be a torch.Tensor, got {type(x).__name__}")
    if not torch.is_tensor(y):
        g = torch.zeros_like(x)
    else:
        g = torch.autograd.grad(
            y.sum(),
            x,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if g is None:
            g = torch.zeros_like(x)

    if cols_idx is not None and g.ndim >= 2:
        idxs = list(cols_idx)
        if idxs and idxs == list(range(idxs[0], idxs[-1] + 1)):
            g = g[:, idxs[0] : idxs[-1] + 1]
        else:
            g = g[:, idxs]

    if squeeze_dim is not None and g.ndim > squeeze_dim and g.shape[squeeze_dim] == 1:
        g = g.squeeze(squeeze_dim)
    return g
