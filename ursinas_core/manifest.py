# HMAC-SHA256: 0cded78eb4b699bc02e9c90acb80ddb9cd5f1ef4a363ebc90add801d65c18a24
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.manifest\n    ~~~~~~~~~~~~~~~~~~~~~\n    Standardized manifest.json schema for .urs files.\n    \n    The manifest is the "brain" of a .urs archive. It stores:\n        1. Table metadata (columns, row count, partition count).\n        2. Global Symbolic Map (Integer Dictionaries).\n        3. Shard-to-RowGroup routing table.\n        4. Neural centroids per semantic index namespace.\n        5. Semantic index definitions (singular + compound).\n    \n    Schema Version: 2.0\n    \n    This module has ZERO external dependencies beyond stdlib.\n    '
    import copy
    import json
    from dataclasses import dataclass, field
    from typing import Any, Dict, List, Optional
    from .centroid_router import CentroidRouter, CentroidInfo
    from .global_dict import GlobalDictionaryRegistry

    @dataclass
    class SemanticIndexDef:
        """Definition of a semantic index (singular or compound).
        
        Attributes:
            name:       Unique index name (e.g. 'city_idx', 'title_desc_idx').
            columns:    List of column names this index covers.
            index_type: 'singular' (one column) or 'compound' (multi-column).
            fusion:     For compound: 'template', 'concat', or 'weighted_avg'.
            template:   f-string template (only for fusion='template').
                        e.g. "{city} in {weather} season"
            weights:    Column weights (only for fusion='weighted_avg').
                        e.g. {"city": 0.7, "weather": 0.3}
            embedding_dim: Dimensionality of the embeddings for this index.
        """
        name: str
        columns: List[str]
        index_type: str = 'singular'
        fusion: str = 'none'
        template: Optional[str] = None
        weights: Optional[Dict[str, float]] = None
        embedding_dim: int = 0

        def validate(self) -> List[str]:
            """Validate this index definition. Returns list of error messages."""
            errors = []
            if not self.name:
                errors.append('Index name is required')
            if not self.columns:
                errors.append(f"Index '{self.name}' has no columns")
            if self.index_type not in ('singular', 'compound'):
                errors.append(f"Index '{self.name}' has invalid type: {self.index_type}")
            if self.index_type == 'singular' and len(self.columns) != 1:
                errors.append(f"Singular index '{self.name}' must have exactly 1 column, got {len(self.columns)}")
            if self.index_type == 'singular' and self.fusion != 'none':
                errors.append(f"Singular index '{self.name}' must use fusion='none', got '{self.fusion}'")
            if self.fusion == 'template' and (not self.template):
                errors.append(f"Template fusion index '{self.name}' requires a template string")
            if self.fusion == 'weighted_avg' and (not self.weights):
                errors.append(f"Weighted average fusion index '{self.name}' requires weights")
            if self.fusion == 'weighted_avg' and self.weights:
                missing = set(self.columns) - set(self.weights.keys())
                if missing:
                    errors.append(f"Weighted average index '{self.name}' missing weights for columns: {missing}")
            return errors

        def to_dict(self) -> Dict[str, Any]:
            d: Dict[str, Any] = {'name': self.name, 'columns': self.columns, 'index_type': self.index_type, 'fusion': self.fusion}
            if self.template is not None:
                d['template'] = self.template
            if self.weights is not None:
                d['weights'] = self.weights
            if self.embedding_dim > 0:
                d['embedding_dim'] = self.embedding_dim
            return d

        @classmethod
        def from_dict(cls, data: Dict[str, Any]) -> 'SemanticIndexDef':
            return cls(name=data['name'], columns=data['columns'], index_type=data.get('index_type', 'singular'), fusion=data.get('fusion', 'none'), template=data.get('template'), weights=data.get('weights'), embedding_dim=data.get('embedding_dim', 0))

    class ManifestV2:
        """Standardized manifest.json schema (Version 2.0).
        
        This is the single source of truth for a .urs archive.
        
        Sections:
            - meta:         Table-level metadata.
            - columns:      Column schemas.
            - partitions:   Shard-to-RowGroup routing table.
            - dictionaries: Global Symbolic Map (Integer Dictionaries).
            - routing:      Neural centroids per namespace.
            - indexes:      Semantic index definitions.
        
        Usage:
            # Write
            manifest = ManifestV2()
            manifest.set_table_meta(row_count=1000, partition_count=4)
            manifest.add_column("city", "categorical", dictionary_id="city_dict")
            manifest.add_partition(0, row_count=250, row_group_idx=0)
            manifest.set_dictionaries(registry.to_manifest())
            manifest.add_routing(router)
            manifest.add_index(SemanticIndexDef(...))
            manifest.save_to_zip(zipfile_obj)
            
            # Read
            manifest = ManifestV2.load_from_dict(json_dict)
        """
        SCHEMA_VERSION = '2.0'

        def __init__(self):
            self._data: Dict[str, Any] = {'schema_version': self.SCHEMA_VERSION, 'meta': {'row_count': 0, 'size_bytes': 0, 'partition_count': 0}, 'columns': [], 'partitions': [], 'dictionaries': {}, 'routing': [], 'indexes': []}

        def set_table_meta(self, row_count: int=0, size_bytes: int=0, partition_count: int=0, **extra: Any) -> None:
            self._data['meta'] = {'row_count': row_count, 'size_bytes': size_bytes, 'partition_count': partition_count, **extra}

        @property
        def row_count(self) -> int:
            return self._data['meta'].get('row_count', 0)

        @property
        def partition_count(self) -> int:
            return self._data['meta'].get('partition_count', 0)

        def add_column(self, name: str, dtype: Any='float32', nullable: bool=False, dictionary_id: Optional[str]=None) -> None:
            dtype_str = dtype.value if hasattr(dtype, 'value') else str(dtype)
            if dtype_str.startswith('ColumnType.'):
                dtype_str = dtype_str.split('.')[-1].lower()
            col: Dict[str, Any] = {'name': name, 'dtype': dtype_str, 'nullable': nullable}
            if dictionary_id:
                col['dictionary_id'] = dictionary_id
            self._data['columns'].append(col)

        @property
        def columns(self) -> List[Dict[str, Any]]:
            return self._data['columns']

        def add_partition(self, partition_id: int, row_count: int=0, byte_offset: int=0, byte_length: int=0, row_group_idx: Optional[int]=None, **extra: Any) -> None:
            entry: Dict[str, Any] = {'id': partition_id, 'row_count': row_count, 'byte_offset': byte_offset, 'byte_length': byte_length}
            if row_group_idx is not None:
                entry['row_group_idx'] = row_group_idx
            if extra:
                entry['extra'] = extra
            self._data['partitions'].append(entry)

        @property
        def partitions(self) -> List[Dict[str, Any]]:
            return self._data['partitions']

        def set_dictionaries(self, dicts: Dict[str, Dict[str, str]]) -> None:
            """Set the global dictionary section from a GlobalDictionaryRegistry."""
            self._data['dictionaries'] = dicts

        @property
        def dictionaries(self) -> Dict[str, Dict[str, str]]:
            return self._data.get('dictionaries', {})

        def add_routing(self, router: CentroidRouter) -> None:
            """Add a centroid router's data for one namespace."""
            self._data['routing'].append(router.to_manifest_entry())

        def get_routers(self) -> List[CentroidRouter]:
            """Reconstruct all CentroidRouters from the manifest."""
            return [CentroidRouter.from_manifest_entry(entry) for entry in self._data.get('routing', [])]

        def get_router(self, namespace: str) -> Optional[CentroidRouter]:
            """Get a specific router by namespace."""
            for entry in self._data.get('routing', []):
                if entry.get('namespace') == namespace:
                    return CentroidRouter.from_manifest_entry(entry)
            return None

        def add_index(self, index_def: SemanticIndexDef) -> None:
            """Add a semantic index definition."""
            errors = index_def.validate()
            if errors:
                raise ValueError(f"Invalid index definition: {'; '.join(errors)}")
            self._data['indexes'].append(index_def.to_dict())

        def get_indexes(self) -> List[SemanticIndexDef]:
            """Get all semantic index definitions."""
            return [SemanticIndexDef.from_dict(d) for d in self._data.get('indexes', [])]

        def get_index(self, name: str) -> Optional[SemanticIndexDef]:
            """Get a specific index by name."""
            for d in self._data.get('indexes', []):
                if d.get('name') == name:
                    return SemanticIndexDef.from_dict(d)
            return None

        def to_dict(self) -> Dict[str, Any]:
            """Serialize the entire manifest to a dict (defensive copy)."""
            return copy.deepcopy(self._data)

        def to_json(self, indent: int=2) -> str:
            """Serialize to a JSON string."""
            return json.dumps(self._data, indent=indent)

        @classmethod
        def load_from_dict(cls, data: Dict[str, Any]) -> 'ManifestV2':
            """Load from a parsed JSON dict.
            
            Handles both V1 (flat) and V2 (structured) manifests.
            """
            manifest = cls()
            version = data.get('schema_version', '1.0')
            if version.startswith('2'):
                manifest._data = copy.deepcopy(data)
            else:
                manifest._data = {'schema_version': '2.0', 'meta': {'row_count': data.get('row_count', 0), 'size_bytes': data.get('size_bytes', 0), 'partition_count': data.get('partition_count', 0)}, 'columns': data.get('columns', []), 'partitions': data.get('extra', {}).get('partitions', []), 'dictionaries': data.get('dictionaries', {}), 'routing': [], 'indexes': []}
            return manifest

        def validate(self) -> List[str]:
            """Validate the manifest for consistency. Returns error messages."""
            errors = []
            declared = self._data['meta'].get('partition_count', 0)
            actual = len(self._data['partitions'])
            if declared != actual and declared > 0:
                errors.append(f'Partition count mismatch: declared={declared}, actual={actual}')
            for idx_data in self._data.get('indexes', []):
                idx = SemanticIndexDef.from_dict(idx_data)
                errors.extend(idx.validate())
                col_names = {c['name'] for c in self._data.get('columns', [])}
                for col in idx.columns:
                    if col not in col_names:
                        errors.append(f"Index '{idx.name}' references column '{col}' which is not in the table schema")
            routing_ns = {e.get('namespace', 'default') for e in self._data.get('routing', [])}
            index_names = {d.get('name', '') for d in self._data.get('indexes', [])}
            for ns in routing_ns:
                if ns not in index_names and ns != 'default':
                    errors.append(f"Routing namespace '{ns}' has no matching index definition")
            return errors

        def __repr__(self) -> str:
            return f"ManifestV2(rows={self.row_count}, partitions={self.partition_count}, dicts={len(self.dictionaries)}, indexes={len(self._data.get('indexes', []))})"
finally:
    system.watchdog.stop()
    system.exit_sandbox()