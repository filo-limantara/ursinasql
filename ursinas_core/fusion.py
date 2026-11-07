# HMAC-SHA256: 2c73c99ea93a644e6d9861c7d3bffc298a5f56b42ec5e01ecd6b5e59e0f03954
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.fusion\n    ~~~~~~~~~~~~~~~~~~~\n    Late Fusion Algebra — runtime vector operations for compound semantic matching.\n    \n    This module provides two dimension-aware fusion strategies:\n    \n        1. Vector Concatenation (Lossless):\n           [v1 || v2] -> super-vector of dim(v1) + dim(v2).\n           Preserves all information from both columns.\n    \n        2. Weighted Average (Lossy but stable-dim):\n           (v1 * w1 + v2 * w2) / sum(weights) -> same dim as inputs.\n           Fast, memory-efficient, but loses per-column signal separation.\n    \n    Design Decisions:\n        - Pure Python lists for CPU-side routing (zero dependencies).\n        - Optional torch acceleration via lazy import.\n        - All operations are stateless functions (no classes needed).\n        - Input validation prevents silent dimension mismatches.\n    \n    This module has ZERO hard external dependencies (torch is optional).\n    '
    import math
    from typing import Dict, List, Optional, Sequence, Tuple, Union
    Vector = Union[List[float], 'torch.Tensor']

    def concat_vectors(vectors: Sequence[List[float]]) -> List[float]:
        """Concatenate multiple vectors into a single super-vector.
    
        This is the "Lossless" fusion path. Each column's embedding
        occupies a dedicated segment of the result, preserving all signals.
    
        Args:
            vectors: Sequence of float lists to concatenate.
    
        Returns:
            A single list of floats with dim = sum(dim(v) for v in vectors).
    
        Raises:
            ValueError: If vectors is empty.
    
        Example:
            >>> concat_vectors([[1.0, 2.0], [3.0, 4.0, 5.0]])
            [1.0, 2.0, 3.0, 4.0, 5.0]
        """
        if not vectors:
            raise ValueError('Cannot concatenate empty vector sequence')
        result: List[float] = []
        for v in vectors:
            result.extend(v)
        return result

    def concat_vectors_torch(tensors: Sequence['torch.Tensor']) -> 'torch.Tensor':
        """GPU-accelerated vector concatenation via torch.cat.
    
        Args:
            tensors: Sequence of 1D torch tensors.
    
        Returns:
            Concatenated tensor.
        """
        import torch
        return torch.cat([t.flatten() for t in tensors], dim=0)

    def weighted_average(vectors: Sequence[List[float]], weights: Sequence[float]) -> List[float]:
        """Compute the weighted average of multiple vectors.
    
        This is the "Speed" fusion path. The result has the same
        dimensionality as each input vector.
    
        All input vectors MUST have the same dimensionality.
    
        Args:
            vectors: Sequence of float lists (same length each).
            weights: Weight for each vector (must sum to > 0).
    
        Returns:
            Weighted average vector.
    
        Raises:
            ValueError: If dimensions mismatch, empty inputs, or zero weight sum.
        """
        if not vectors:
            raise ValueError('Cannot average empty vector sequence')
        if len(vectors) != len(weights):
            raise ValueError(f'Vector count ({len(vectors)}) != weight count ({len(weights)})')
        dim = len(vectors[0])
        for i, v in enumerate(vectors):
            if len(v) != dim:
                raise ValueError(f'Dimension mismatch: vector 0 has {dim} dims, vector {i} has {len(v)} dims')
        w_sum = sum(weights)
        if w_sum == 0:
            raise ValueError('Weight sum cannot be zero')
        result = [0.0] * dim
        for v, w in zip(vectors, weights):
            for j in range(dim):
                result[j] += v[j] * w
        for j in range(dim):
            result[j] /= w_sum
        return result

    def weighted_average_torch(tensors: Sequence['torch.Tensor'], weights: Sequence[float]) -> 'torch.Tensor':
        """GPU-accelerated weighted average via torch.
    
        Args:
            tensors: Sequence of 1D torch tensors (same shape).
            weights: Weight for each tensor.
    
        Returns:
            Weighted average tensor.
        """
        import torch
        w_sum = sum(weights)
        if w_sum == 0:
            raise ValueError('Weight sum cannot be zero')
        stacked = torch.stack([t.flatten() for t in tensors], dim=0)
        w_tensor = torch.tensor(weights, dtype=stacked.dtype, device=stacked.device)
        return (stacked * w_tensor.unsqueeze(1)).sum(dim=0) / w_sum

    def render_template(template: str, row: Dict[str, str]) -> str:
        """Render an f-string-style template using column values from a row.
    
        This is the helper for Early Fusion (Technique 1). It takes a
        template like "{city} in {weather} season" and replaces placeholders
        with actual column values.
    
        Args:
            template: A string with {column_name} placeholders.
            row:      A dict mapping column names to string values.
    
        Returns:
            The rendered string.
    
        Raises:
            KeyError: If a placeholder references a column not in the row.
    
        Example:
            >>> render_template("{city} in {weather} season",
            ...                 {"city": "Jakarta", "weather": "rainy"})
            "Jakarta in rainy season"
        """
        return template.format_map(row)

    def render_template_batch(template: str, rows: Sequence[Dict[str, str]]) -> List[str]:
        """Render a template for multiple rows.
    
        Args:
            template: A string with {column_name} placeholders.
            rows:     Sequence of row dicts.
    
        Returns:
            List of rendered strings, one per row.
        """
        return [template.format_map(row) for row in rows]

    def fuse_vectors(vectors: Sequence[List[float]], method: str='concat', weights: Optional[Sequence[float]]=None) -> List[float]:
        """Dispatch to the appropriate fusion method.
    
        Args:
            vectors: Sequence of float lists.
            method:  "concat" or "weighted_avg".
            weights: Required if method is "weighted_avg".
    
        Returns:
            The fused vector.
    
        Raises:
            ValueError: For unknown method or missing weights.
        """
        if method == 'concat':
            return concat_vectors(vectors)
        elif method == 'weighted_avg':
            if weights is None:
                raise ValueError('weighted_avg fusion requires weights')
            return weighted_average(vectors, weights)
        else:
            raise ValueError(f'Unknown fusion method: {method!r}')
finally:
    system.watchdog.stop()
    system.exit_sandbox()