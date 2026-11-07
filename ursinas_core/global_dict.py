# HMAC-SHA256: 77d79d81f5b681ada4b17383545d2e13efddc5dbda9e45013d8f9707955d9e78
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.global_dict\n    ~~~~~~~~~~~~~~~~~~~~~~~~\n    Global Integer Dictionary — the Master Symbolic Map for cross-shard consistency.\n    Solidified for strict memory protection.\n    '
    from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
    import json
    from solidthon.core import solid, factory
    from .protocols import IDictionaryBuilder, IGlobalDictionaryRegistry

    @solid
    class DictionaryBuilder(IDictionaryBuilder):
        """Builds and manages a Global Integer Dictionary for one column."""

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls):
            obj = object.__new__(cls)
            obj._str_to_id = {}
            obj._id_to_str = {}
            obj._frozen = False
            return obj

        def fit(self, values: Sequence[Any]) -> 'DictionaryBuilder':
            if self._frozen:
                raise RuntimeError('Cannot fit a frozen DictionaryBuilder. Use extend() for append-safe additions.')
            unique_sorted = sorted(set((str(v) for v in values)))
            for val in unique_sorted:
                if val not in self._str_to_id:
                    new_id = len(self._str_to_id)
                    self._str_to_id[val] = new_id
                    self._id_to_str[new_id] = val
            return self

        def extend(self, values: Sequence[Any]) -> List[str]:
            new_vals = []
            next_id = len(self._str_to_id)
            for v in values:
                sv = str(v)
                if sv not in self._str_to_id:
                    self._str_to_id[sv] = next_id
                    self._id_to_str[next_id] = sv
                    new_vals.append(sv)
                    next_id += 1
            return new_vals

        def freeze(self) -> 'DictionaryBuilder':
            from solidthon.runtime import TransactionManager
            with TransactionManager.acquire_atomic(write=[self], read=[]):
                self._frozen = True
            return self

        def encode(self, values: Sequence[Any]) -> List[int]:
            result = []
            for v in values:
                sv = str(v)
                if sv not in self._str_to_id:
                    raise KeyError(f'Value {sv!r} not in dictionary. Call fit() or extend() first.')
                result.append(self._str_to_id[sv])
            return result

        def decode(self, ids: Sequence[int]) -> List[str]:
            result = []
            for i in ids:
                if i not in self._id_to_str:
                    raise KeyError(f'ID {i} not in dictionary.')
                result.append(self._id_to_str[i])
            return result

        def to_dict(self) -> Dict[str, str]:
            return {str(k): v for k, v in self._id_to_str.items()}

        @classmethod
        @factory
        def from_dict(cls, mapping: dict) -> 'DictionaryBuilder':
            builder = DictionaryBuilder()
            seen_values = set()
            for str_id, value in mapping.items():
                if value in seen_values:
                    raise ValueError(f'Duplicate value {value!r}')
                seen_values.add(value)
                int_id = int(str_id)
                builder._id_to_str[int_id] = value
                builder._str_to_id[value] = int_id
            builder._frozen = True
            return builder

        @property
        def size(self) -> int:
            return len(self._str_to_id)

        @property
        def is_frozen(self) -> bool:
            return self._frozen

        def __contains__(self, value: Any) -> bool:
            return str(value) in self._str_to_id

    @solid
    class GlobalDictionaryRegistry(IGlobalDictionaryRegistry):
        """Registry of DictionaryBuilders for a table."""

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls):
            obj = object.__new__(cls)
            obj._builders = {}
            return obj

        @factory
        def fit_column(self, dict_id: str, values: Sequence[Any]) -> DictionaryBuilder:
            if dict_id in self._builders:
                self._builders[dict_id].extend(values)
            else:
                builder = DictionaryBuilder()
                builder.fit(values)
                self._builders[dict_id] = builder
            return self._builders[dict_id]

        def get_builder(self, dict_id: str) -> Any:
            return self._builders.get(dict_id)

        def __contains__(self, dict_id: str) -> bool:
            return dict_id in self._builders

        def encode_column(self, dict_id: str, values: Sequence[Any]) -> List[int]:
            builder = self._builders.get(dict_id)
            if builder is None:
                raise KeyError(f"No dictionary registered for '{dict_id}'")
            return builder.encode(values)

        def decode_column(self, dict_id: str, ids: Sequence[int]) -> List[str]:
            builder = self._builders.get(dict_id)
            if builder is None:
                raise KeyError(f"No dictionary registered for '{dict_id}'")
            return builder.decode(ids)

        def to_manifest(self) -> Dict[str, Dict[str, str]]:
            return {dict_id: builder.to_dict() for dict_id, builder in self._builders.items()}

        @property
        def dict_ids(self) -> List[str]:
            return list(self._builders.keys())

        @classmethod
        @factory
        def from_manifest(cls, manifest_dicts: dict) -> 'GlobalDictionaryRegistry':
            registry = GlobalDictionaryRegistry()
            for dict_id, mapping in manifest_dicts.items():
                b = DictionaryBuilder.from_dict(mapping)
                registry._builders[dict_id] = b
            return registry
finally:
    system.watchdog.stop()
    system.exit_sandbox()