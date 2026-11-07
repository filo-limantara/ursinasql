# HMAC-SHA256: 6726bd21513d6a3985766841272910ce842dd4af5edc6049288e49217a073465
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.registry\n    ~~~~~~~~~~~~~~~~~~~~~\n    Thread-safe, lock-free Dependency Injection registry for UrsinaSQL.\n    \n    Manages pluggable execution providers:\n    - Tensor Backends (e.g. ursina_torch.engine.TorchBackendEngine)\n    - Storage & Persistence Backends (e.g. ursirag.storage.UrsiRAGStorageEngine)\n    - Differentiable Relation DataFrames (e.g. ursina_torch.dataframe.DataFrame)\n    - Continuous Normalizers (e.g. entmax15, sparsemax, softmax)\n    '
    import sys
    import importlib
    from typing import Dict, Type, Any, Optional, Callable
    from ursinas_core.protocols import ITensorBackendEngine, IStorageBackend, IRelationDataFrame, INormalizer

    class BackendRegistry:
        """Thread-safe, atomic Dependency Injection container."""
        _tensor_backends: Dict[str, Type[Any]] = {}
        _storage_backends: Dict[str, Type[Any]] = {}
        _normalizers: Dict[str, Any] = {}
        _dataframe_cls: Optional[Type[Any]] = None

        @classmethod
        def register_tensor_engine(cls, name: str, engine_cls: Type[Any]) -> None:
            """Atomically register a tensor backend engine class."""
            cls._tensor_backends = {**cls._tensor_backends, name.lower(): engine_cls}

        @classmethod
        def get_tensor_engine(cls, name: str='torch') -> Optional[Type[Any]]:
            """Retrieve a registered tensor backend engine class."""
            key = name.lower()
            if key in cls._tensor_backends:
                return cls._tensor_backends[key]
            cls._discover_tensor_backend(key)
            return cls._tensor_backends.get(key)

        @classmethod
        def register_storage_engine(cls, name: str, engine_cls: Type[Any]) -> None:
            """Atomically register a storage / persistence engine class."""
            cls._storage_backends = {**cls._storage_backends, name.lower(): engine_cls}

        @classmethod
        def get_storage_engine(cls, name: str='ursirag') -> Optional[Type[Any]]:
            """Retrieve a registered storage engine class."""
            key = name.lower()
            if key in cls._storage_backends:
                return cls._storage_backends[key]
            cls._discover_storage_backend(key)
            return cls._storage_backends.get(key)

        @classmethod
        def register_dataframe_class(cls, dataframe_cls: Type[Any]) -> None:
            """Register the active differentiable relation DataFrame implementation."""
            cls._dataframe_cls = dataframe_cls

        @classmethod
        def get_dataframe_class(cls) -> Type[Any]:
            """Return the active DataFrame class, falling back to BaseDF if none registered."""
            if cls._dataframe_cls is not None:
                return cls._dataframe_cls
            try:
                import ursina_torch.dataframe
                if cls._dataframe_cls is not None:
                    return cls._dataframe_cls
                from ursina_torch.dataframe import DataFrame as TorchDF
                cls._dataframe_cls = TorchDF
                return TorchDF
            except ImportError:
                from ursinas_core.df import BaseDF
                return BaseDF

        @classmethod
        def register_normalizer(cls, name: str, normalizer_fn: Any) -> None:
            """Register a continuous probability normalizer (e.g. entmax15, sparsemax)."""
            cls._normalizers = {**cls._normalizers, name.lower(): normalizer_fn}

        @classmethod
        def get_normalizer(cls, name: str) -> Optional[Any]:
            """Retrieve a registered normalizer by name."""
            key = name.lower()
            if key in cls._normalizers:
                return cls._normalizers[key]
            try:
                import ursina_torch.normalizers as norm_mod
                if hasattr(norm_mod, key):
                    fn = getattr(norm_mod, key)
                    cls.register_normalizer(key, fn)
                    return fn
            except ImportError:
                pass
            return None

        @classmethod
        def _discover_tensor_backend(cls, name: str) -> None:
            """Discover tensor backend from entry points or standard module path."""
            try:
                if sys.version_info >= (3, 10):
                    from importlib.metadata import entry_points
                    eps = entry_points(group='ursinas_core.tensor_backends')
                else:
                    from importlib_metadata import entry_points
                    eps = entry_points().get('ursinas_core.tensor_backends', [])
                for ep in eps:
                    if ep.name == name:
                        cls.register_tensor_engine(name, ep.load())
                        return
            except Exception:
                pass
            if name in ('torch', 'ursina_torch', 'auto'):
                try:
                    import ursina_torch.engine as eng
                    eng_cls = getattr(eng, 'TorchBackendEngine', getattr(eng, 'TorchEngine', None))
                    if eng_cls is not None:
                        cls.register_tensor_engine('torch', eng_cls)
                        cls.register_tensor_engine('ursina_torch', eng_cls)
                        cls.register_tensor_engine('auto', eng_cls)
                except ImportError:
                    pass

        @classmethod
        def _discover_storage_backend(cls, name: str) -> None:
            """Discover storage backend from entry points or standard module path."""
            try:
                if sys.version_info >= (3, 10):
                    from importlib.metadata import entry_points
                    eps = entry_points(group='ursinas_core.storage_backends')
                else:
                    from importlib_metadata import entry_points
                    eps = entry_points().get('ursinas_core.storage_backends', [])
                for ep in eps:
                    if ep.name == name:
                        cls.register_storage_engine(name, ep.load())
                        return
            except Exception:
                pass
            if name in ('ursirag', 'rag', 'auto'):
                try:
                    import ursirag.storage as ust
                    if hasattr(ust, 'UrsiRAGStorageEngine'):
                        cls.register_storage_engine('ursirag', ust.UrsiRAGStorageEngine)
                        cls.register_storage_engine('auto', ust.UrsiRAGStorageEngine)
                        return
                except (ImportError, AttributeError):
                    pass
                try:
                    from ursinas_core.file_engine import FileStorageEngine
                    cls.register_storage_engine('file', FileStorageEngine)
                    cls.register_storage_engine('auto', FileStorageEngine)
                except ImportError:
                    pass
finally:
    system.watchdog.stop()
    system.exit_sandbox()