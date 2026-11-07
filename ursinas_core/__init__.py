# HMAC-SHA256: 91f368195c2053a58b5cd6b7c9db27610b0ee9d3044c10e45832592847502857
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    '\n    ursinas_core\n    ~~~~~~~~~~~~\n    The pure, dependency-free core of the Ursinas ecosystem.\n    \n    Provides:\n        - IRNode / Schema        — framework-agnostic IR primitives\n        - CTX                    — generic SSA graph context\n        - BackendEngine          — abstract contract for execution backends\n        - BaseStorageEngine      — abstract contract for data storage backends\n        - EngineRegistry         — URI-based protocol-to-engine dispatcher\n        - FileStorageEngine      — local disk storage with mmap + ZIP\n        - VfsStorageEngine       — remote storage via HTTP Range Requests\n        - DictionaryBuilder      — Global Integer Dictionary per column\n        - GlobalDictionaryRegistry — cross-shard dictionary coordination\n        - CentroidRouter         — O(1) semantic routing via centroid proximity\n        - ManifestV2             — standardized .urs manifest schema\n        - SemanticIndexDef       — semantic index definitions\n        - Late Fusion Algebra    — vector concat, weighted avg, template rendering\n        - LookaheadBuffer        — prefetch partitions for latency hiding\n        - uuid_as_variable       — utility for safe identifier generation\n    \n    This package has ZERO hard external dependencies (no torch, pandas, numpy).\n    Optional: pyarrow (for Parquet), torch (for GPU fusion).\n    '
    __version__ = '0.4.0'
    from .ir import IRNode, Schema
    from .context import CTX, UrsinasContext, get_default_context, set_default_context, reset_default_context
    from .engine import BackendEngine
    from .df import BaseDF
    from .utils import uuid_as_variable, pretty_print
    from .storage import BaseStorageEngine, TableMetadata, PartitionInfo, ColumnSchema, ColumnType
    from .uri import EngineRegistry, parse_uri, validate_path
    from .file_engine import FileStorageEngine
    from .vfs_engine import VfsStorageEngine
    from .global_dict import DictionaryBuilder, GlobalDictionaryRegistry
    from .centroid_router import CentroidRouter, CentroidInfo
    from .manifest import ManifestV2, SemanticIndexDef
    from .fusion import concat_vectors, weighted_average, render_template, render_template_batch, fuse_vectors
    from .prefetch import LookaheadBuffer, sync_read_partitions
    from .dataset import UrsinasDataset
    from .protocols import IRelationDataFrame, ITensorBackendEngine, IStorageBackend, INormalizer
    from .registry import BackendRegistry
    __all__ = ['IRNode', 'Schema', 'CTX', 'UrsinasContext', 'get_default_context', 'set_default_context', 'reset_default_context', 'BackendEngine', 'BaseDF', 'BackendRegistry', 'IRelationDataFrame', 'ITensorBackendEngine', 'IStorageBackend', 'INormalizer', 'uuid_as_variable', 'pretty_print', 'BaseStorageEngine', 'FileStorageEngine', 'TableMetadata', 'PartitionInfo', 'ColumnSchema', 'ColumnType', 'EngineRegistry', 'parse_uri', 'validate_path', 'DictionaryBuilder', 'GlobalDictionaryRegistry', 'CentroidRouter', 'CentroidInfo', 'ManifestV2', 'SemanticIndexDef', 'VfsStorageEngine', 'concat_vectors', 'weighted_average', 'render_template', 'render_template_batch', 'fuse_vectors', 'LookaheadBuffer', 'sync_read_partitions', 'UrsinasDataset']
finally:
    system.watchdog.stop()
    system.exit_sandbox()