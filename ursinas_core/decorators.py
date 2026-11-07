# HMAC-SHA256: 5c95e1f749b4cf51e0efc28f5ccb169498dc318cbd8491cc3322b8288f28c9e7
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.decorators\n    ~~~~~~~~~~~~~~~~~~~~~~~\n    Enterprise Decorators for Differentiable Relational Systems.\n    Provides @relational_tensor and compile/load-time contract validators.\n    \n    Core Mathematical Invariant:\n        Every @relational_tensor must return a Differentiable Relational Tensor\n        (ursina_torch.DataFrame or BaseDF). Raw pandas.DataFrame is strictly prohibited\n        mid-graph because it is non-differentiable and destroys autograd continuity.\n    '
    import inspect
    from typing import Any, Callable, Optional, Type, Union
    __all__ = ['relational_tensor', 'check_relational_tensor_contract', 'validate_relational_tensor_output']

    def relational_tensor(fn: Optional[Callable]=None, *, name: Optional[str]=None) -> Callable:
        """Decorator marking a method as an authorized Differentiable Relational Tensor Function (UDTF).
    
        Invariants:
        1. Must return a differentiable Relation (ursina_torch.DataFrame or BaseDF).
        2. Raw pandas.DataFrame is strictly forbidden as a return type to prevent graph decapitation.
        3. Exposes udf_type='udtf' for ahead-of-time SQL compiler resolution.
        """

        def decorator(func: Callable) -> Callable:
            func._is_relational_tensor = True
            func.udf_type = 'udtf'
            func._udtf_name = name or func.__name__
            hints = getattr(func, '__annotations__', {})
            ret = hints.get('return')
            if ret is not None:
                ret_name = getattr(ret, '__name__', str(ret))
                if ret_name in ('DataFrame',) and getattr(ret, '__module__', '').startswith('pandas'):
                    raise TypeError(f"Autograd Closure Violation: Function '{func.__name__}' is decorated with @relational_tensor but has return annotation 'pandas.DataFrame'. Pandas DataFrames are non-differentiable and break autograd graphs. You must return an ursina_torch.DataFrame or BaseDF.")
                if ret in (int, float, str, bool, dict, list, set, tuple, type(None)):
                    raise TypeError(f"Relational Type Violation: Function '{func.__name__}' is decorated with @relational_tensor but returns non-relational scalar/collection '{ret}'.")
            return func
        if fn is not None:
            return decorator(fn)
        return decorator

    def check_relational_tensor_contract(cls_or_obj: Union[Type, Any]) -> None:
        """Load-time / schema-verification health check.
    
        Scans all methods decorated with @relational_tensor on a class or instance
        and asserts their type hints do not violate differentiable relational closure.
        """
        target = cls_or_obj if isinstance(cls_or_obj, type) else type(cls_or_obj)
        for attr_name in dir(target):
            if attr_name.startswith('__'):
                continue
            try:
                attr = getattr(target, attr_name, None)
            except Exception:
                continue
            if callable(attr) and getattr(attr, '_is_relational_tensor', False):
                hints = getattr(attr, '__annotations__', {})
                ret = hints.get('return')
                if ret is not None:
                    ret_name = getattr(ret, '__name__', str(ret))
                    if ret_name in ('DataFrame',) and getattr(ret, '__module__', '').startswith('pandas'):
                        raise TypeError(f"Autograd Closure Violation on '{target.__name__}.{attr_name}': decorated with @relational_tensor but returns pandas.DataFrame.")
                    if ret in (int, float, str, bool, dict, list, set, tuple, type(None)):
                        raise TypeError(f"Relational Type Violation on '{target.__name__}.{attr_name}': annotated return type is non-relational '{ret}'.")

    def validate_relational_tensor_output(result: Any, func_name: str='method') -> Any:
        """Runtime execution validator asserting differentiable relational closure."""
        is_pd = False
        try:
            import pandas as pd
            if isinstance(result, pd.DataFrame):
                is_pd = True
        except ImportError:
            pass
        from .protocols import IRelationDataFrame
        from .df import BaseDF
        cls_name = type(result).__name__
        module_name = type(result).__module__ or ''
        is_ursina_df = isinstance(result, IRelationDataFrame) or isinstance(result, BaseDF) or ('DataFrame' in cls_name and 'ursina' in module_name) or ('BaseDF' in cls_name) or ('DF' in cls_name and 'ssa' in module_name)
        if is_pd and (not is_ursina_df):
            raise TypeError(f"Autograd Closure Violation: @relational_tensor '{func_name}' returned a raw pandas.DataFrame. Pandas DataFrames are non-differentiable and detach the autograd computational graph. Expected an IRelationDataFrame, ursina_torch.DataFrame or BaseDF.")
        if not is_ursina_df and (not hasattr(result, 'cols')) and (not hasattr(result, 'columns')):
            raise TypeError(f"Relational Type Error: @relational_tensor '{func_name}' returned non-relation type '{type(result).__name__}'. Expected a differentiable DataFrame.")
        return result
finally:
    system.watchdog.stop()
    system.exit_sandbox()