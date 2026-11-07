# HMAC-SHA256: a19e5f705fda7234215de67d531b98c2820b611eb02b299bfcecf5b92b90f3f2
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.uri\n    ~~~~~~~~~~~~~~~~\n    URI Resolver and Engine Registry for the Ursinas storage layer.\n    \n    Provides a single entry point to resolve any URI to the correct\n    BaseStorageEngine implementation:\n    \n        registry = EngineRegistry()\n        registry.register("file", FileStorageEngine())\n        registry.register("https", VfsStorageEngine())\n    \n        engine = registry.resolve("file://./data/iris.urs")\n        meta   = engine.get_metadata("file://./data/iris.urs")\n    \n    Design Decisions:\n        - Protocol is extracted from the URI prefix (before "://").\n        - If no protocol is specified, defaults to "file" (local disk).\n        - The registry is a simple dict; no service locator or DI container.\n        - URIs are validated against path traversal attacks.\n    \n    This module has ZERO external dependencies beyond stdlib.\n    '
    from solidthon.system import system
    system.exit_sandbox()
    import os
    import re
    from typing import Dict, Optional, Tuple
    from .storage import BaseStorageEngine
    _URI_PATTERN = re.compile('^(?:([a-zA-Z][a-zA-Z0-9+\\-.]*):\\/\\/)?(.+)$')
    _DANGEROUS_PATTERNS = ('..', '~', '\x00')

    def parse_uri(uri: str) -> Tuple[str, str]:
        """Parse a URI into (protocol, path).
        
        Rules:
            - "file://./data/iris.urs"  -> ("file", "./data/iris.urs")
            - "https://api.example.com" -> ("https", "api.example.com")
            - "ursinas://db/table1"     -> ("ursinas", "db/table1")
            - "./data/iris.urs"         -> ("file", "./data/iris.urs")
            - "C:\\data\\iris.urs"      -> ("file", "C:\\data\\iris.urs")
        
        Args:
            uri: The raw URI string.
        
        Returns:
            Tuple of (protocol, path).
        
        Raises:
            ValueError: If the URI is empty or malformed.
        """
        if not uri or not uri.strip():
            raise ValueError('URI cannot be empty')
        uri = uri.strip()
        match = _URI_PATTERN.match(uri)
        if not match:
            raise ValueError(f'Malformed URI: {uri!r}')
        protocol = match.group(1)
        path = match.group(2)
        if protocol is None:
            protocol = 'file'
        protocol = protocol.lower()
        return (protocol, path)

    def validate_path(path: str) -> str:
        """Validate a file path against path traversal attacks.
        
        Args:
            path: The raw path component from the URI.
        
        Returns:
            The normalized, validated path.
        
        Raises:
            ValueError: If the path contains dangerous patterns.
        """
        for pattern in _DANGEROUS_PATTERNS:
            if pattern in path:
                raise ValueError(f"Path traversal detected: {path!r} contains '{pattern}'")
        normalized = os.path.normpath(path)
        for pattern in _DANGEROUS_PATTERNS:
            if pattern in normalized:
                raise ValueError(f"Path traversal detected after normalization: {normalized!r} contains '{pattern}'")
        return normalized

    class EngineRegistry:
        """Maps URI protocols to BaseStorageEngine instances.
        
        This is the "DI Container" for storage engines. It uses Manual DI
        (explicit register calls) to avoid configuration magic.
        
        Usage:
            registry = EngineRegistry()
            registry.register("file", my_file_engine)
            registry.register("https", my_vfs_engine)
            
            engine = registry.resolve("file://./data/iris.urs")
            # Returns: my_file_engine
        
        Thread Safety:
            The registry is NOT thread-safe. It is expected to be configured
            once at startup and then used read-only during execution.
        """

        def __init__(self):
            self._engines: Dict[str, BaseStorageEngine] = {}
            self._default_protocol: str = 'file'

        def register(self, protocol: str, engine: BaseStorageEngine) -> None:
            """Register a storage engine for a URI protocol.
            
            Args:
                protocol: The URI protocol (e.g. "file", "https", "ursinas").
                engine:   The engine instance that handles this protocol.
            
            Raises:
                TypeError: If engine is not a BaseStorageEngine.
                ValueError: If protocol is empty.
            """
            if not protocol or not protocol.strip():
                raise ValueError('Protocol cannot be empty')
            if not hasattr(engine, 'get_metadata') or not hasattr(engine, 'open_stream'):
                raise TypeError(f'Engine must implement IStorageEngine, got {type(engine).__name__}')
            self._engines[protocol.lower().strip()] = engine

        def unregister(self, protocol: str) -> Optional[BaseStorageEngine]:
            """Remove and return an engine for a protocol.
            
            Args:
                protocol: The URI protocol to unregister.
            
            Returns:
                The removed engine, or None if not found.
            """
            return self._engines.pop(protocol.lower().strip(), None)

        def resolve(self, uri: str) -> BaseStorageEngine:
            """Resolve a URI to its registered storage engine.
            
            Args:
                uri: The full URI (e.g. "file://./data/iris.urs").
            
            Returns:
                The BaseStorageEngine instance for this URI's protocol.
            
            Raises:
                KeyError: If no engine is registered for the protocol.
            """
            protocol, _ = parse_uri(uri)
            if protocol not in self._engines:
                raise KeyError(f"No storage engine registered for protocol '{protocol}'. Available: {list(self._engines.keys())}")
            return self._engines[protocol]

        def resolve_with_path(self, uri: str) -> Tuple[BaseStorageEngine, str]:
            """Resolve a URI to (engine, validated_path).
            
            Convenience method that combines resolution and path validation.
            For 'file' protocol, also validates against path traversal.
            
            Args:
                uri: The full URI.
            
            Returns:
                Tuple of (engine, path).
            """
            protocol, path = parse_uri(uri)
            if protocol == 'file':
                path = validate_path(path)
            engine = self.resolve(uri)
            return (engine, path)

        @property
        def protocols(self) -> list:
            """List all registered protocols."""
            return list(self._engines.keys())

        def __contains__(self, protocol: str) -> bool:
            return protocol.lower().strip() in self._engines

        def __repr__(self) -> str:
            return f'EngineRegistry(protocols={self.protocols})'
finally:
    system.watchdog.stop()
    system.exit_sandbox()