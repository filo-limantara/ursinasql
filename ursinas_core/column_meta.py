# HMAC-SHA256: 6c72a4f8753210e7a0d3ff46c8914e21c252becf835373fcd8507b4914369663
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    from solidthon.system import system
    system.exit_sandbox()
    import os
    from typing import Any, Optional
    from solidthon.core import solid, Void as ABC

    @solid
    class ColumnMeta(ABC):
        """Immutable metadata for a single column.
        Solidified to prevent metadata mutation after graph construction."""

        def _invariants(self) -> bool:
            """Design-by-Contract: schema integrity check at construction time."""
            strict = os.environ.get('URSINA_STRICT_SCHEMA', '1') == '1'
            if strict:
                if self.original_dtype == 'string' and self.source_id is None:
                    raise ValueError(f"Column '{self.name}' typed 'string' but has no source_id. String columns MUST have source_id for graph-safe joins.")
                if self.needs_embedding and self.string_mapping is None:
                    raise ValueError(f"Column '{self.name}' needs embedding but has no string_mapping.")
            return True

        @classmethod
        def __solid_init__(cls, name: str, original_dtype: Any=None, source_id: Any=None, string_mapping: Any=None, one_hot_group: Any=None, needs_embedding: bool=False):
            obj = object.__new__(cls)
            obj.r_name = name
            obj.r_original_dtype = original_dtype
            obj.r_source_id = source_id
            obj.r_string_mapping = tuple(string_mapping) if string_mapping else None
            obj.r_one_hot_group = tuple(one_hot_group) if one_hot_group else None
            obj.r_needs_embedding = needs_embedding
            obj._invariants()
            return obj

        @property
        def name(self):
            return self.r_name

        @property
        def original_dtype(self):
            return self.r_original_dtype

        @property
        def source_id(self):
            return self.r_source_id

        @property
        def string_mapping(self):
            return self.r_string_mapping

        @property
        def one_hot_group(self):
            return self.r_one_hot_group

        @property
        def needs_embedding(self):
            return self.r_needs_embedding

        def renamed(self, new_name: str) -> 'ColumnMeta':
            return ColumnMeta(name=new_name, original_dtype=self.r_original_dtype, source_id=self.r_source_id, string_mapping=self.r_string_mapping, one_hot_group=self.r_one_hot_group, needs_embedding=self.r_needs_embedding)

        def __repr__(self) -> str:
            return f'ColumnMeta(name={self.r_name!r}, dtype={self.r_original_dtype!r}, sid={self.r_source_id!r})'

    @solid
    class DFSchema(ABC):
        """Schema container for a DataFrame. Manages column metadata as a unit."""

        def _invariants(self) -> bool:
            for name, meta in self.columns_map.items():
                if name != meta.name:
                    raise ValueError(f"DFSchema invariant violation: key '{name}' maps to ColumnMeta with name '{meta.name}'")
            return True

        @classmethod
        def __solid_init__(cls, columns_map: Any=None):
            obj = object.__new__(cls)
            obj.r_columns_map = dict(columns_map) if columns_map else {}
            obj._invariants()
            return obj

        @property
        def columns_map(self):
            return self.r_columns_map

        def select(self, col_names: list) -> 'DFSchema':
            filtered = {c: self.r_columns_map[c] for c in col_names if c in self.r_columns_map}
            return DFSchema(columns_map=filtered)

        def rename(self, mapping: dict) -> 'DFSchema':
            new_cols = {}
            for name, meta in self.r_columns_map.items():
                new_name = mapping.get(name, name)
                new_cols[new_name] = meta.renamed(new_name)
            return DFSchema(columns_map=new_cols)

        def union(self, other: 'DFSchema') -> 'DFSchema':
            merged = dict(self.r_columns_map)
            for name, meta in other.r_columns_map.items():
                if name not in merged:
                    merged[name] = meta
            return DFSchema(columns_map=merged)

        def get(self, col_name: str):
            return self.r_columns_map.get(col_name)

        def validate_join(self, other: 'DFSchema', left_col: str, right_col: str):
            left_meta = self.get(left_col)
            right_meta = other.get(right_col)
            if left_meta is None or right_meta is None:
                raise ValueError(f'Column not found: {left_col} or {right_col}')
            if left_meta.original_dtype == 'string' or right_meta.original_dtype == 'string':
                if left_meta.source_id != right_meta.source_id:
                    raise ValueError(f"GraphBreak: Cannot GPU-join string columns '{left_col}'(sid={left_meta.source_id}) and '{right_col}'(sid={right_meta.source_id}). A Master Table is required.")

        @property
        def column_names(self):
            return list(self.r_columns_map.keys())

        @property
        def string_columns(self):
            return [n for n, m in self.r_columns_map.items() if m.original_dtype == 'string']

        @property
        def embeddings_needed(self):
            return [n for n, m in self.r_columns_map.items() if m.needs_embedding]

        def to_metadata_dict(self) -> dict:
            result = {'string_mappings': {}, 'original_dtypes': {}, 'source_ids': {}, 'one_hot_groups': {}, 'embeddings_needed': []}
            for name, m in self.r_columns_map.items():
                if m.string_mapping is not None:
                    result['string_mappings'][name] = list(m.string_mapping)
                if m.original_dtype is not None:
                    result['original_dtypes'][name] = m.original_dtype
                if m.source_id is not None:
                    result['source_ids'][name] = m.source_id
                if m.one_hot_group is not None:
                    result['one_hot_groups'][name] = list(m.one_hot_group)
                if m.needs_embedding:
                    result['embeddings_needed'].append(name)
            return result

        def __repr__(self) -> str:
            return f'DFSchema(cols={self.column_names})'

    def empty_schema() -> DFSchema:
        return DFSchema(columns_map={})

    def schema_from_columns(metas: list) -> DFSchema:
        return DFSchema(columns_map={m.name: m for m in metas})

    def schema_from_metadata_dict(metadata: dict, col_meta: dict=None) -> DFSchema:
        columns = {}
        all_cols = set()
        for key in ['string_mappings', 'original_dtypes', 'source_ids', 'one_hot_groups']:
            all_cols.update(metadata.get(key, {}).keys())
        for name in all_cols:
            columns[name] = ColumnMeta(name=name, original_dtype=metadata.get('original_dtypes', {}).get(name), source_id=metadata.get('source_ids', {}).get(name), string_mapping=tuple(metadata['string_mappings'][name]) if name in metadata.get('string_mappings', {}) else None, one_hot_group=tuple(metadata['one_hot_groups'][name]) if name in metadata.get('one_hot_groups', {}) else None, needs_embedding=name in metadata.get('embeddings_needed', []))
        return DFSchema(columns_map=columns)
finally:
    system.watchdog.stop()
    system.exit_sandbox()