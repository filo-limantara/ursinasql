"""
ops.py — Plugin registry for custom UrsinaSQL operators.

Users register custom PyTorch-compatible functions here, and the transpiler
automatically picks them up via exp.Anonymous (standard SQL function-call syntax).
"""

import torch
from typing import Callable, Dict, Any, Optional, List

__version__ = "0.7.0-beta"
__all__ = ["register", "get", "is_registered", "list_ops", "reset"]

# ---------------------------------------------------------------------------
# Registry storage
# ---------------------------------------------------------------------------

_OP_REGISTRY: Dict[str, Dict[str, Any]] = {}


def register(name: str, *, codegen: Optional[str] = None) -> Callable:
    """Decorator that registers a PyTorch-callable as a custom UrsinaSQL operator.

    Usage::

        @ops.register('COSINE_DIST')
        def cosine_dist(left: torch.Tensor, right: torch.Tensor, **kw) -> torch.Tensor:
            return torch.cosine_similarity(left, right, dim=1)

    Args:
        name: The SQL function name (case-insensitive at lookup time).
        codegen: Optional inline code template override. If omitted, the
                 runtime callable is invoked via the op registry at execution time.
    """
    def decorator(fn: Callable) -> Callable:
        _OP_REGISTRY[name.upper()] = {
            'fn': fn,
            'codegen': codegen,
        }
        return fn
    return decorator


def get(name: str) -> Optional[Dict[str, Any]]:
    """Looks up a registered operator by name (case-insensitive)."""
    return _OP_REGISTRY.get(name.upper())


def is_registered(name: str) -> bool:
    """Returns True if an operator with the given name is registered."""
    return name.upper() in _OP_REGISTRY


def list_ops() -> List[str]:
    """Returns all registered operator names."""
    return list(_OP_REGISTRY.keys())


def reset() -> None:
    """Clears the registry (useful for testing)."""
    _OP_REGISTRY.clear()

def fuzzy_and(a: torch.Tensor, b: torch.Tensor, variant: str = 'DEFAULT') -> torch.Tensor:
    if variant == 'DEFAULT':
        return torch.mul(a, b)
    elif variant == 'LUKASIEWICZ':
        return torch.clamp(a + b - 1.0, min=0.0)
    elif variant == 'EINSTEIN':
        ab = a * b
        return ab / (2.0 - (a + b - ab))
    elif variant == 'ZADEH':
        return torch.min(a, b)
    elif variant == 'DRASTIC':
        return torch.where(a == 1.0, b, torch.where(b == 1.0, a, torch.zeros_like(a)))
    elif variant == 'NILPOTENT':
        return torch.where(a + b > 1.0, torch.min(a, b), torch.zeros_like(a))
    elif variant == 'HAMACHER':
        ab = a * b
        return ab / torch.clamp(a + b - ab, min=1e-8)
    else:
        raise ValueError(f"Unknown FUZZYMV AND variant: {variant}")

def fuzzy_or(a: torch.Tensor, b: torch.Tensor, variant: str = 'DEFAULT') -> torch.Tensor:
    if variant == 'DEFAULT':
        return a + b - torch.mul(a, b)
    elif variant == 'LUKASIEWICZ':
        return torch.clamp(a + b, max=1.0)
    elif variant == 'EINSTEIN':
        ab = a * b
        return (a + b) / (1.0 + ab)
    elif variant == 'ZADEH':
        return torch.max(a, b)
    elif variant == 'DRASTIC':
        return torch.where(a == 0.0, b, torch.where(b == 0.0, a, torch.ones_like(a)))
    elif variant == 'NILPOTENT':
        return torch.where(a + b < 1.0, torch.max(a, b), torch.ones_like(a))
    elif variant == 'HAMACHER':
        ab = a * b
        return (a + b - 2.0 * ab) / torch.clamp(1.0 - ab, min=1e-8)
    else:
        raise ValueError(f"Unknown FUZZYMV OR variant: {variant}")

def fuzzy_einstein_and(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fuzzy_and(a, b, variant='EINSTEIN')

def fuzzy_einstein_or(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return fuzzy_or(a, b, variant='EINSTEIN')

