# HMAC-SHA256: 29ad4b54d69a2d713a08e36eefb031fc56fb952a39fdf5a0367be1b010f0e68f
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.context\n    ~~~~~~~~~~~~~~~~~~~~\n    Generic SSA graph context — the registry for all nodes and their wiring.\n    Zero external dependencies.\n    \n    Framework-specific subclasses (e.g. ursina_torch.ssa.CTX) extend this with\n    methods like register_parameter(), get_param(), training_spec, etc.\n    '
    from typing import Any, Optional
    from .ir import IRNode
    from .utils import uuid_as_variable
    from solidthon.core import solid
    from .protocols import IBaseCTX

    class SolidthonLoopLimitExceeded(Exception):
        pass

    @solid
    class CTX(IBaseCTX):
        """Base graph context for any ursinas backend.
        
        Manages:
            - hash_table:   id → node-object mapping (DF or subclass instances)
            - ops_log:      id → IRNode mapping (the actual graph)
            - id_to_uuid:   id → uuid mapping for variable-name generation
            - inputs:       id → input metadata (name, shape, dtype)
            - exec_locals / exec_globals: namespace for code execution
        
        Subclasses add framework-specific behaviour.
        """

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, name: str='Model', input_map: Any=None, exec_locals: Any=None, exec_globals: Any=None):
            obj = object.__new__(cls)
            obj.hash_table = {}
            obj.ops_log = {}
            obj.inputs = {}
            obj.id_to_uuid = {}
            obj._counter = 0
            obj.name = name
            obj.input_map = input_map or {}
            obj.exec_locals = exec_locals or {}
            obj.exec_globals = exec_globals or {}
            return obj

        def add_input(self, id: str, name: str='', shape: Any=None, dtype: Any=None):
            """Register a named input to the graph."""
            with TransactionManager.acquire_atomic([self], []):
                self.inputs[id] = {'name': name, 'shape': shape, 'dtype': dtype}

        def register_node(self, node: Any):
            """Register an IRNode into the graph operations log."""
            with TransactionManager.acquire_atomic([self], []):
                self.ops_log[node.target_id] = node

        def get_next_id(self, prefix: str='df_') -> str:
            """Return a monotonically increasing node ID."""
            with TransactionManager.acquire_atomic([self], []):
                _id = f'{prefix}{self._counter}'
                self._counter += 1
                return _id

        def new_uuid(self) -> str:
            """Generate a UUID that is unique within this graph."""
            with TransactionManager.acquire_atomic([self], []):
                _id = uuid_as_variable()
                for _solidthon_iter in range(100000):
                    if not _id in self.hash_table:
                        break
                    _id = uuid_as_variable()
                else:
                    raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
                self.hash_table[_id] = None
                return _id

    def load_dotenv_safe(env_path: Optional[str]=None) -> dict:
        """Pure stdlib .env parser with zero external dependencies."""
        import os
        if env_path is None:
            candidates = ['.env', os.path.join(os.path.dirname(__file__), '..', '.env'), os.path.join(os.path.dirname(__file__), '..', '..', '.env')]
            for c in candidates:
                if os.path.exists(c) and os.path.isfile(c):
                    env_path = c
                    break
        if not env_path or not os.path.exists(env_path):
            return {}
        env_vars = {}
        try:
            with open(env_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    k = k.strip()
                    v = v.strip().strip("'").strip('"')
                    env_vars[k] = v
                    if k not in os.environ:
                        os.environ[k] = v
        except Exception:
            pass
        return env_vars

    class UrsinasContext:
        """The central Micro-Kernel runtime context for UrsinaSQL.
        
        Orchestrates:
        - Control Plane: Relational catalog, manifest, AST node registry.
        - Compute Plane: Injected tensor backend (ITensorBackendEngine).
        - State Plane: Injected storage/retrieval engine (IStorageBackend).
        """

        def __init__(self, tensor_backend: Optional[Any]=None, storage_backend: Optional[Any]=None, strict_sandbox: bool=True, config: Optional[dict]=None) -> None:
            self.tensor_backend = tensor_backend
            self.storage_backend = storage_backend
            self.strict_sandbox = strict_sandbox
            self.config = config or {}

        def get_tensor_backend(self) -> Optional[Any]:
            return self.tensor_backend

        def get_storage_backend(self) -> Optional[Any]:
            return self.storage_backend

        def __repr__(self) -> str:
            tb_name = type(self.tensor_backend).__name__ if self.tensor_backend else 'None'
            sb_name = type(self.storage_backend).__name__ if self.storage_backend else 'None'
            return f'<UrsinasContext tensor_backend={tb_name} storage_backend={sb_name} strict_sandbox={self.strict_sandbox}>'
    _AMBIENT_CONTEXT: Optional[UrsinasContext] = None

    def get_default_context() -> UrsinasContext:
        """Pattern B: Resolves and memoizes the default context based on .env / environment.
        Guarantees 100% backward compatibility for all existing test files.
        """
        global _AMBIENT_CONTEXT
        if _AMBIENT_CONTEXT is not None:
            return _AMBIENT_CONTEXT
        import os
        env_config = load_dotenv_safe()
        tensor_pref = os.getenv('URSINAS_TENSOR_BACKEND', 'auto')
        storage_pref = os.getenv('URSINAS_STORAGE_BACKEND', 'auto')
        sandbox_strict = os.getenv('URSINAS_SANDBOX_STRICT', 'true').lower() in ('true', '1')
        from .registry import BackendRegistry
        tensor_cls = BackendRegistry.get_tensor_engine(tensor_pref)
        tensor_instance = tensor_cls() if tensor_cls is not None else None
        storage_cls = BackendRegistry.get_storage_engine(storage_pref)
        storage_path = os.getenv('URSINAS_STORAGE_PATH', './dsql_storage')
        storage_instance = None
        if storage_cls is not None:
            try:
                storage_instance = storage_cls(root_dir=storage_path)
            except TypeError:
                try:
                    storage_instance = storage_cls(folder_path=storage_path)
                except TypeError:
                    try:
                        storage_instance = storage_cls()
                    except Exception:
                        storage_instance = None
            except Exception:
                storage_instance = None
        _AMBIENT_CONTEXT = UrsinasContext(tensor_backend=tensor_instance, storage_backend=storage_instance, strict_sandbox=sandbox_strict, config=env_config)
        return _AMBIENT_CONTEXT

    def set_default_context(ctx: UrsinasContext) -> None:
        """Manually override ambient default context."""
        global _AMBIENT_CONTEXT
        _AMBIENT_CONTEXT = ctx

    def reset_default_context() -> None:
        """Reset ambient default context singleton."""
        global _AMBIENT_CONTEXT
        _AMBIENT_CONTEXT = None
finally:
    system.watchdog.stop()
    system.exit_sandbox()