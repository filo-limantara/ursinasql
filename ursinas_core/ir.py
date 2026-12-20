# HMAC-SHA256: a7b1c8df4fa5819fd9d6334e1ab4fa6198795dd4160fcd61d9c5ade6d20633ea
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.ir\n    ~~~~~~~~~~~~~~~\n    Framework-agnostic Intermediate Representation primitives.\n    Solidified for strict memory protection.\n    '
    from typing import List, Any, Optional
    import os
    import sys
    import linecache
    from solidthon.core import solid
    from .protocols import ISchema, IRNodeProtocol

    @solid
    class Schema(ISchema):
        """Describes the logical shape of a DataFrame node."""

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, columns: Any=(), types: Any=(), shape: Any=None):
            obj = object.__new__(cls)
            obj.columns = list(columns)
            obj.types = list(types)
            obj.shape = shape
            return obj

    @solid
    class IRNode(IRNodeProtocol):
        """A single operation in the SSA graph.
        Solidified to prevent AST manipulation after generation.
        """

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, target_id: str, op_type: str, func_name: str, inputs: Any=(), params: Any=None):
            obj = object.__new__(cls)
            obj.target_id = target_id
            obj.op_type = op_type
            obj.func_name = func_name
            obj.inputs = list(inputs)
            obj.params = params if params is not None else {}
            obj.metadata = {}
            _source_context = ''
            if os.environ.get('URSINA_CAPTURE_SOURCE_CONTEXT') == '1':
                _SKIP_PATTERNS = ('ursina_torch.ssa.py', 'ursina_torch', 'ursinas_core', '<string>', 'importlib', 'solidthon')
                try:
                    frame = sys._getframe(1)
                    while frame is not None:
                        filename = frame.f_code.co_filename
                        if not any(pat in filename for pat in _SKIP_PATTERNS):
                            line = linecache.getline(filename, frame.f_lineno).strip()
                            _source_context = line or 'Unknown'
                            break
                        frame = frame.f_back
                except Exception:
                    _source_context = ''
            obj.source_context = _source_context
            return obj

        def __repr__(self) -> str:
            return f'IRNode(id={self.target_id!r}, op={self.op_type!r}, fn={self.func_name!r}, inputs={self.inputs!r})'
finally:
    system.watchdog.stop()
    system.exit_sandbox()