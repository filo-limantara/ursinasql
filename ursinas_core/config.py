# HMAC-SHA256: dc3a70dd963200406a3fd8ca6473b2977a18748137a4d48c95ff53862ef7773e
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.config\n    ~~~~~~~~~~~~~~~~~~~\n    Centralized configuration for the Ursinas storage layer.\n    \n    All security-critical limits are read from environment variables\n    (typically loaded from a .env file). Each setting has a safe default,\n    so the system works out-of-the-box without any .env configuration.\n    \n    Naming convention:  URSINAS_<CATEGORY>_<SETTING>\n    \n    This module has ZERO external dependencies beyond stdlib.\n    '
    from typing import Optional
    from solidthon.system import system
    system.exit_sandbox()
    import os

    def _env_int(key: str, default: int, max_val: Optional[int]=None) -> int:
        """Read an integer from the environment, falling back to default."""
        raw = os.environ.get(key)
        if raw is None:
            return default
        try:
            val = int(raw)
        except (ValueError, TypeError):
            return default
        if max_val is not None and val > max_val:
            return max_val
        return val

    def _env_str(key: str, default: str) -> str:
        """Read a string from the environment, falling back to default."""
        raw = os.environ.get(key)
        if raw is None:
            return default
        try:
            val = str(raw)
        except (ValueError, TypeError):
            return default
        return val
    MAX_ZIP_ENTRY_BYTES: int = _env_int('URSINAS_MAX_ZIP_ENTRY_BYTES', 500 * 1024 * 1024)
    ZIP_READ_CHUNK_BYTES: int = _env_int('URSINAS_ZIP_READ_CHUNK_BYTES', 8 * 1024 * 1024)
    _CPU_COUNT = os.cpu_count() or 4
    MAX_WORKERS: int = _env_int('URSINAS_MAX_WORKERS', default=_CPU_COUNT, max_val=_CPU_COUNT * 4)
    ALLOWED_IPS: str = _env_str('URSINAS_ALLOWED_IPS', default='192.168.1.1,10.0.0.5,127.0.0.1')
finally:
    system.watchdog.stop()
    system.exit_sandbox()