"""Phase 2b Differentiable Linear Algebra Runtime Primitives for UrsinaTorch."""

from __future__ import annotations

from typing import Optional, Union
import torch


def module_device(mod: torch.nn.Module) -> torch.device:
    """Resolve active device for a compiled nn.Module from its parameters or buffers."""
    p = next(mod.parameters(), None)
    if p is not None:
        return p.device
    b = next(mod.buffers(), None)
    if b is not None:
        return b.device
    return torch.device("cpu")


def _to_float_tensor(
    x: Union[torch.Tensor, int, float, list, tuple],
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    if not torch.is_tensor(x):
        target_dtype = dtype or torch.float32
        return torch.as_tensor(x, dtype=target_dtype, device=device)
    out = x
    if not out.is_floating_point():
        out = out.to(dtype=dtype or torch.float32)
    elif dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    if device is not None and out.device != device:
        out = out.to(device=device)
    return out


def _ensure_2d(a: Union[torch.Tensor, int, float, list, tuple]) -> torch.Tensor:
    t = _to_float_tensor(a)
    if t.ndim == 0:
        return t.reshape(1, 1)
    if t.ndim == 1:
        return t.unsqueeze(-1)
    return t


def _symmetrize(a: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + a.transpose(-2, -1))


def _add_jitter(a: torch.Tensor, jitter: Union[None, int, float, torch.Tensor]) -> torch.Tensor:
    if jitter is None:
        return a
    n = a.shape[-1]
    eye_n = torch.eye(n, dtype=a.dtype, device=a.device)
    if torch.is_tensor(jitter):
        j_val = _to_float_tensor(jitter, dtype=a.dtype, device=a.device).reshape(())
        return a + j_val * eye_n
    j_float = float(jitter)
    if j_float == 0.0:
        return a
    return a + j_float * eye_n


def pinv(
    a: torch.Tensor,
    rcond: Union[None, int, float, torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable Moore-Penrose pseudoinverse via SVD (`torch.linalg.pinv`)."""
    a2 = _ensure_2d(a)
    if rcond is None:
        return torch.linalg.pinv(a2)
    if torch.is_tensor(rcond):
        rc = _to_float_tensor(rcond, dtype=a2.dtype, device=a2.device).reshape(())
        return torch.linalg.pinv(a2, rcond=rc)
    return torch.linalg.pinv(a2, rcond=float(rcond))


def solve(
    a: torch.Tensor,
    b: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Differentiable linear system solver `A X = B` with optional diagonal jitter."""
    a2 = _add_jitter(_ensure_2d(a), jitter)
    b_t = _to_float_tensor(b, dtype=a2.dtype, device=a2.device)
    if b_t.ndim == 0:
        b_t = b_t.reshape(1, 1)
    return torch.linalg.solve(a2, b_t)


def cholesky(
    a: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 1e-6,
) -> torch.Tensor:
    """Differentiable Cholesky factor `L` such that `L @ L^T = sym(A) + jitter * I`."""
    a2 = _add_jitter(_symmetrize(_ensure_2d(a)), jitter)
    return torch.linalg.cholesky(a2)


def eigh_vals(
    a: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Ascending eigenvalues `(..., N, 1)` of symmetrized `A`."""
    a2 = _add_jitter(_symmetrize(_ensure_2d(a)), jitter)
    return torch.linalg.eigvalsh(a2).unsqueeze(-1)


def eigh_vecs(
    a: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Orthonormal eigenvectors `(..., N, N)` of symmetrized `A`."""
    a2 = _add_jitter(_symmetrize(_ensure_2d(a)), jitter)
    return torch.linalg.eigh(a2).eigenvectors


def eigh_packed(
    a: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Packed eigendecomposition `(..., N, N + 1)` with `[vals, vecs]`."""
    a2 = _add_jitter(_symmetrize(_ensure_2d(a)), jitter)
    vals, vecs = torch.linalg.eigh(a2)
    return torch.cat([vals.unsqueeze(-1), vecs], dim=-1)


def logdet(
    a: torch.Tensor,
    jitter: Union[None, int, float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """Log absolute determinant `log|det(A)|` as shape `(1,)` (or `(..., 1)`)."""
    a2 = _add_jitter(_ensure_2d(a), jitter)
    _, ld = torch.linalg.slogdet(a2)
    return ld.reshape(1) if a2.ndim == 2 else ld.unsqueeze(-1)


def det(a: torch.Tensor) -> torch.Tensor:
    """Determinant `det(A)` as shape `(1,)` (or `(..., 1)`)."""
    a2 = _ensure_2d(a)
    d = torch.linalg.det(a2)
    return d.reshape(1) if a2.ndim == 2 else d.unsqueeze(-1)


def trace(a: torch.Tensor) -> torch.Tensor:
    """Matrix trace `tr(A)` as shape `(1,)` (or `(..., 1)`)."""
    a2 = _ensure_2d(a)
    if a2.ndim == 2:
        return torch.trace(a2).reshape(1)
    return a2.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)


def diag(a: torch.Tensor) -> torch.Tensor:
    """Extract diagonal `(min(R, C), 1)` from a matrix, or build diagonal `(N, N)` from a vector."""
    t = _to_float_tensor(a)
    if t.ndim >= 2 and t.shape[-2] > 1 and t.shape[-1] > 1:
        return torch.diagonal(t, dim1=-2, dim2=-1).unsqueeze(-1)
    return torch.diag(t.reshape(-1))


def transpose(a: torch.Tensor) -> torch.Tensor:
    """2D/batched matrix transpose; promotes 1D vectors `(N,)` to `(1, N)`."""
    t = _to_float_tensor(a)
    if t.ndim == 0:
        return t.reshape(1, 1)
    if t.ndim == 1:
        return t.unsqueeze(0)
    return t.transpose(-2, -1)


def eye(
    n: Union[int, float, torch.Tensor],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct `(N, N)` identity matrix on `device`."""
    if torch.is_tensor(n):
        if n.numel() != 1:
            raise ValueError(f"EYE(n) expects a scalar size, got shape {tuple(n.shape)}")
        raw_n = n.item()
    else:
        raw_n = n
    if isinstance(raw_n, bool):
        raise ValueError("EYE(n) size cannot be boolean")
    if isinstance(raw_n, float) and not raw_n.is_integer():
        raise ValueError(f"EYE(n) expects a positive integer size, got {raw_n}")
    n_int = int(raw_n)
    if n_int < 1:
        raise ValueError(f"EYE(n) expects n >= 1, got {n_int}")
    return torch.eye(n_int, dtype=dtype, device=device)


def sq_l2_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distance ||a_i - b_j||_2^2 with C^infinity zero-distance gradients."""
    a2 = _ensure_2d(a)
    b2 = _ensure_2d(b).to(dtype=a2.dtype, device=a2.device)
    if a2.shape[0] * b2.shape[0] * a2.shape[-1] <= 4_000_000:
        diff = a2.unsqueeze(1) - b2.unsqueeze(0)
        return (diff * diff).sum(dim=-1)
    a_sq = (a2 * a2).sum(dim=-1, keepdim=True)
    b_sq = (b2 * b2).sum(dim=-1).unsqueeze(0)
    return torch.clamp(a_sq + b_sq - 2.0 * torch.matmul(a2, b2.transpose(-1, -2)), min=0.0)
