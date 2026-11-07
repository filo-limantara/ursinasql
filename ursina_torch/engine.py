import os
# HMAC-SHA256: 0c1084a864bde6bd3d8d063631a4b482dfbe20c2f4a11dd45e8ddd8be0cbea74
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:
    from typing import Any
    from ursinas_core.engine import BackendEngine

    class TorchEngine(BackendEngine):
        """
        Concrete implementation of BackendEngine for PyTorch.
        Delegates graph compilation and code generation to the internal PyTorch SSA logic.
        """

        @property
        def name(self) -> str:
            return 'pytorch'

        def compile_graph(self, df: Any, **kwargs) -> Any:
            from .ssa import pytorch_compile
            return pytorch_compile(df, **kwargs)

        def codegen(self, df: Any, **kwargs) -> str:
            from .ssa import pytorch_codegen
            return pytorch_codegen(df, **kwargs)

        def create_tensor(self, data: Any, dtype: Any=None, **kwargs) -> Any:
            import torch
            if dtype is None:
                dtype = torch.float32
            return torch.tensor(data, dtype=dtype, **kwargs)

        def create_dataframe(self, ctx: Any = None, data: Any = None, columns: Any = None, differentiable: bool = False, **kwargs) -> Any:
            from .dataframe import DataFrame
            if ctx is not None:
                return DataFrame(ctx=ctx, **kwargs)
            return DataFrame(data=data, columns=columns, differentiable=differentiable, **kwargs)

        def from_pandas(self, df: Any, ctx: Any = None, **kwargs) -> Any:
            from .dataframe import DataFrame
            return DataFrame.from_pandas(df, ctx, **kwargs)

        def from_tensor(self, tensor: Any, ctx: Any = None, **kwargs) -> Any:
            from .dataframe import DataFrame
            return DataFrame.from_tensor(tensor, ctx, **kwargs)

        def execute_graph(self, ssa_ir: Any, context: Any = None, **kwargs) -> Any:
            return self.compile_graph(ssa_ir, **kwargs)

        def register_parameter(self, name: str, tensor: Any) -> None:
            pass

    TorchBackendEngine = TorchEngine
finally:
    system.watchdog.stop()
    system.exit_sandbox()