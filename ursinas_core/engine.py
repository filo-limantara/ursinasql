# HMAC-SHA256: e58df02466d95964fa4ad693c594e01aca64ed091d6c3a9a6cb2955854f07fa8
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.engine\n    ~~~~~~~~~~~~~~~~~~~\n    Abstract BackendEngine — the contract that every execution backend must fulfil.\n    \n    By programming against this interface, ursina_sql can be backend-agnostic:\n        executor = Executor(engine=TorchEngine())   # or JaxEngine(), etc.\n    '
    from abc import ABC, abstractmethod
    from typing import Any, Optional
    from .context import CTX

    class BackendEngine(ABC):
        """Abstract base for framework-specific execution engines.
        
        Any backend (PyTorch, JAX, TF, NumPy) must implement this interface
        to be usable with ursina_sql via dependency injection.
        
        Lifecycle:
            1. User builds an SSA graph (CTX + DF nodes).
            2. User calls engine.codegen() to inspect generated source.
            3. User calls engine.compile_graph() to get a callable model.
            4. User trains / infers with the returned model.
        """

        @abstractmethod
        def compile_graph(self, ctx: CTX, output_node: Any, **kwargs: Any) -> Any:
            """Compile an SSA graph into a framework-specific executable model.
            
            Args:
                ctx:          The graph context containing ops_log.
                output_node:  The terminal DF/node of the graph.
                **kwargs:     Backend-specific options (class_name, classtype, etc.)
            
            Returns:
                A callable model object (e.g. nn.Module for PyTorch).
            """
            ...

        @abstractmethod
        def codegen(self, ctx: CTX, output_node: Any, **kwargs: Any) -> str:
            """Generate source code from the SSA graph.
            
            Args:
                ctx:          The graph context containing ops_log.
                output_node:  The terminal DF/node of the graph.
                **kwargs:     Backend-specific options.
            
            Returns:
                String of generated source code.
            """
            ...

        @abstractmethod
        def create_tensor(self, shape: tuple, dtype: Optional[str]=None, init: str='randn') -> Any:
            """Create a framework-specific tensor.
            
            Args:
                shape: Dimensions of the tensor.
                dtype: Data type string (e.g. 'float32', 'int64').
                init:  Initialization strategy ('randn', 'zeros', 'ones').
            
            Returns:
                A tensor object native to this backend.
            """
            ...

        @abstractmethod
        def create_dataframe(self, ctx: CTX, **kwargs) -> Any:
            """Create a framework-specific DataFrame wrapper."""
            ...

        @abstractmethod
        def from_pandas(self, df: Any, ctx: CTX, **kwargs) -> Any:
            """Create a framework-specific DataFrame wrapper from a pandas DataFrame."""
            ...

        @abstractmethod
        def from_tensor(self, tensor: Any, ctx: CTX, **kwargs) -> Any:
            """Create a framework-specific DataFrame wrapper from a tensor."""
            ...

        @property
        @abstractmethod
        def name(self) -> str:
            """Human-readable name of this backend (e.g. 'PyTorch', 'JAX')."""
            ...
finally:
    system.watchdog.stop()
    system.exit_sandbox()