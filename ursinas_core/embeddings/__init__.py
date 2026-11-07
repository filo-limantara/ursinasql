# HMAC-SHA256: 9b9eef7d062c866d95731b04edeb49eec8ad7902aa9ba9466574bbf4308c7940
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.embeddings\n    ~~~~~~~~~~~~~~~~~~~~~~~\n    Pluggable multi-model embedding provider framework and registry.\n    '
    from .base import IEmbeddingProvider, MockDeterministicProvider
    from .local_hf import LocalHFEmbeddingProvider
    from .remote_http import RemoteHTTPEmbeddingProvider, expand_env_vars
    from .registry import ModelRegistry
    __all__ = ['IEmbeddingProvider', 'MockDeterministicProvider', 'LocalHFEmbeddingProvider', 'RemoteHTTPEmbeddingProvider', 'ModelRegistry', 'expand_env_vars']
finally:
    system.watchdog.stop()
    system.exit_sandbox()