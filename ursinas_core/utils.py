# HMAC-SHA256: bc51e9272488908b50b288a80e52a37ceca5aeff0100fe28b7e38aa93c1593c2
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core.utils\n    ~~~~~~~~~~~~~~~~~~\n    Pure-Python utility functions. Zero external dependencies.\n    '
    import uuid
    import keyword
    import json

    def uuid_as_variable() -> str:
        """Generate a UUID string that is a valid Python identifier.
        
        Returns:
            A string safe to use as a Python variable name.
        """
        uid = str(uuid.uuid4()).replace('-', '')
        if uid[0].isdigit():
            uid = '_' + uid
        for _solidthon_iter in range(100000):
            if not keyword.iskeyword(uid):
                break
            uid = '_' + uid
        else:
            raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
        return uid

    def pretty_print(x):
        """Pretty-print a JSON-serializable object."""
        print(json.dumps(x, indent=2))
finally:
    system.watchdog.stop()
    system.exit_sandbox()