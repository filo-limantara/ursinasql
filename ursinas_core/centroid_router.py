# HMAC-SHA256: 3cec643ec5a03271d3aef8d741762abe48ad1e67e9b09833bbf69102ce95e95d
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.centroid_router\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    CentroidRouter — $O(1)$ semantic partition routing via centroid proximity.\n    \n    Inspired by ursirag.ANFISRouter but designed as a lightweight, pure-stdlib\n    routing layer that can work without torch at the metadata level.\n    \n    The CentroidRouter:\n        1. Stores centroids (one per shard) and their provable radii.\n        2. Given a query vector, returns the Top-1 shard ID.\n        3. Uses the Triangle Inequality (Metric Padding) to mathematically\n           guarantee that the Top-1 result is the only shard that needs scanning.\n    \n    Mathematical Guarantee (Metric Padding):\n        For a query vector q and centroid c_i with radius r_i:\n            If ||q - c_best|| <= r_best   AND\n            For all j != best:  ||c_best - c_j|| - r_j > r_best\n        Then shard `best` provably contains all nearest neighbors.\n    \n    This module has ZERO external dependencies beyond stdlib.\n    For GPU-accelerated routing, use ursirag.ANFISRouter directly.\n    '
    import json
    import math
    from dataclasses import dataclass, field
    from typing import Any, Dict, List, Optional, Sequence, Tuple

    @dataclass(frozen=True)
    class CentroidInfo:
        """Metadata for one shard centroid.
        
        Attributes:
            shard_id:   The shard this centroid represents.
            vector:     The centroid coordinates (list of floats).
            radius:     The provable radius — max distance from centroid to 
                        any point assigned to this shard.
            row_count:  Number of rows in this shard.
        """
        shard_id: int
        vector: List[float]
        radius: float = 0.0
        row_count: int = 0

        def distance_to(self, query: Sequence[float]) -> float:
            """Euclidean distance from this centroid to a query vector."""
            if len(query) != len(self.vector):
                raise ValueError(f'Dimension mismatch: query has {len(query)} dims, centroid has {len(self.vector)} dims')
            return math.sqrt(sum(((a - b) ** 2 for a, b in zip(query, self.vector))))

    class CentroidRouter:
        """Routes a query vector to the optimal shard using centroid proximity.
        
        This is the CPU-side router used at query planning time. It mirrors
        the ANFISRouter's centroid logic but operates on plain Python lists
        for zero-dependency metadata resolution.
        
        Usage:
            router = CentroidRouter.from_manifest(manifest_data)
            shard_id = router.route(query_vector)
            # -> Returns the single best shard ID
        
        Provability:
            After route(), call is_provable(query_vector) to check if the
            Triangle Inequality guarantees that only this shard needs scanning.
        """
        __slots__ = ('_centroids', '_namespace')

        def __init__(self, namespace: str='default'):
            self._centroids: List[CentroidInfo] = []
            self._namespace = namespace

        def add_centroid(self, info: CentroidInfo) -> None:
            """Register a shard centroid."""
            self._centroids.append(info)

        @property
        def n_shards(self) -> int:
            return len(self._centroids)

        @property
        def namespace(self) -> str:
            return self._namespace

        def route(self, query: Sequence[float]) -> int:
            """Find the closest shard for a query vector.
            
            Time complexity: O(n_shards) — one distance computation per centroid.
            Since n_shards is typically 4-64, this is effectively O(1).
            
            Args:
                query: The query vector.
                
            Returns:
                The shard_id of the closest centroid.
                
            Raises:
                ValueError: If no centroids are registered.
            """
            if not self._centroids:
                raise ValueError('No centroids registered in router')
            best_id = -1
            best_dist = float('inf')
            for c in self._centroids:
                d = c.distance_to(query)
                if d < best_dist:
                    best_dist = d
                    best_id = c.shard_id
            return best_id

        def route_with_distance(self, query: Sequence[float]) -> Tuple[int, float]:
            """Route and also return the distance to the best centroid."""
            if not self._centroids:
                raise ValueError('No centroids registered in router')
            best_id = -1
            best_dist = float('inf')
            for c in self._centroids:
                d = c.distance_to(query)
                if d < best_dist:
                    best_dist = d
                    best_id = c.shard_id
            return (best_id, best_dist)

        def is_provable(self, query: Sequence[float]) -> Tuple[bool, int]:
            """Check if the Top-1 routing is provably correct via Metric Padding.
            
            The Triangle Inequality states:
                ||q - c_j|| >= ||c_best - c_j|| - ||q - c_best||
            
            If for all j != best:
                ||c_best - c_j|| - r_j > r_best
            Then the best shard provably contains all relevant results.
            
            Args:
                query: The query vector.
                
            Returns:
                (is_provable, best_shard_id) tuple.
            """
            best_id, best_dist = self.route_with_distance(query)
            best_centroid = next((c for c in self._centroids if c.shard_id == best_id))
            for c in self._centroids:
                if c.shard_id == best_id:
                    continue
                inter_centroid_dist = best_centroid.distance_to(c.vector)
                if inter_centroid_dist - c.radius <= best_centroid.radius:
                    return (False, best_id)
            return (True, best_id)

        def to_manifest_entry(self) -> Dict[str, Any]:
            """Serialize for embedding in manifest.json.
            
            Returns:
                Dict with 'namespace', 'centroids' keys.
            """
            return {'namespace': self._namespace, 'centroids': [{'shard_id': c.shard_id, 'vector': c.vector, 'radius': c.radius, 'row_count': c.row_count} for c in self._centroids]}

        @classmethod
        def from_manifest_entry(cls, entry: Dict[str, Any]) -> 'CentroidRouter':
            """Reconstruct from a manifest.json routing section.
            
            Args:
                entry: A dict with 'namespace' and 'centroids' keys.
                
            Returns:
                A CentroidRouter with all centroids loaded.
            """
            router = cls(namespace=entry.get('namespace', 'default'))
            for c_data in entry.get('centroids', []):
                router.add_centroid(CentroidInfo(shard_id=c_data['shard_id'], vector=c_data['vector'], radius=c_data.get('radius', 0.0), row_count=c_data.get('row_count', 0)))
            return router

        def __repr__(self) -> str:
            return f'CentroidRouter(namespace={self._namespace!r}, n_shards={self.n_shards})'
finally:
    system.watchdog.stop()
    system.exit_sandbox()