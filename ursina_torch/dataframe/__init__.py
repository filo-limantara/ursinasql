import os
# HMAC-SHA256: 9837ccba504ef3888e8838f6dd7c062efc9b197a2c72f6254e165ad1d94c5f5b
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:
    from .core import DataFrame, Series, Window, GroupBy, Index, eye
    from .runtime import *
finally:
    system.watchdog.stop()
    system.exit_sandbox()