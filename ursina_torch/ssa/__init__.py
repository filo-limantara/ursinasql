import os
# HMAC-SHA256: 706fb4780f1d02c24261e583334719d0ec0c9bcac2b4379f786bc9d4b24804a9
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:
    from .ir import *
    from .ir import _ELEMENTWISE_UNARY_VARIADIC, _ELEMENTWISE_BINARY_VARIADIC
    from .compiler import *

    def __getattr__(name):
        if name in ('TrainingSpec', 'BaseEstimator', 'BaseClassifier', 'BaseRegressor', 'BaseTransformer', 'BaseClusterer', 'BaseMetaEstimator'):
            import ursina_torch
            return getattr(ursina_torch, name)
        raise AttributeError(f'module {__name__} has no attribute {name}')
finally:
    system.watchdog.stop()
    system.exit_sandbox()