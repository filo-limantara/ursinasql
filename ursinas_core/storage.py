# HMAC-SHA256: 3933dcd0e8973cb94dd078ed267834e06fc6947a3e45c93db793761436e6eac2
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.storage\n    ~~~~~~~~~~~~~~~~~~~~\n    Abstract BaseStorageEngine — the contract that every data storage backend must fulfil.\n    \n    By programming against this interface, ursina_torch (and any future backend)\n    can be location-agnostic:\n        engine = FileStorageEngine()   # local disk\n        engine = VfsStorageEngine()    # remote REST API\n    \n    This module has ZERO external dependencies beyond stdlib.\n    \n    Design Decisions:\n        - Strategy Pattern via ABC: concrete engines are injected at runtime.\n        - Lazy I/O: no disk/network access happens until open_stream() or read_partition().\n        - Immutable metadata: TableMetadata and PartitionInfo are frozen dataclasses\n          to prevent accidental mutation after discovery.\n    '
    from abc import ABC, abstractmethod
    from dataclasses import dataclass, field
    from typing import Any, BinaryIO, Dict, List, Optional, Union
    from enum import Enum

    class ColumnType(Enum):
        """Logical column types for the storage layer.
        
        These are storage-level types, independent of any ML framework.
        The BackendEngine (e.g. TorchEngine) is responsible for mapping
        these to framework-specific dtypes (e.g. torch.float32).
        """
        FLOAT32 = 'float32'
        FLOAT64 = 'float64'
        INT32 = 'int32'
        INT64 = 'int64'
        BOOL = 'bool'
        STRING = 'string'
        BYTES = 'bytes'
        DATETIME = 'datetime'
        CATEGORICAL = 'categorical'

    @dataclass(frozen=True)
    class ColumnSchema:
        """Schema for a single column.
        
        Attributes:
            name:           Column name.
            dtype:          Logical data type.
            nullable:       Whether the column may contain nulls.
            dictionary_id:  If set, references an Integer Dictionary for this column.
                            This enables the "Integer Dictionary" feature for 
                            ultra-fast categorical operations on the GPU.
        """
        name: str
        dtype: ColumnType = ColumnType.FLOAT32
        nullable: bool = False
        dictionary_id: Optional[str] = None

    @dataclass(frozen=True)
    class TableMetadata:
        """Describes the logical structure of a stored table.
        
        This is the "manifest" that the storage engine returns before any
        data is read. It allows the query planner and DataFrame layer to
        make decisions (e.g. which partitions to fetch) without loading data.
        
        Attributes:
            columns:         Ordered list of column schemas.
            row_count:       Total number of rows (may be approximate for remote).
            size_bytes:      Total size in bytes on disk/network.
            partition_count: Number of physical partitions (Row Groups / Shards).
            dictionaries:    Integer Dictionary mappings {dict_id: {int_key: original_value}}.
                             Used for the "Integer Dictionary" feature.
            extra:           Arbitrary metadata (e.g. centroid vectors, shard radii).
        """
        columns: List[ColumnSchema] = field(default_factory=list)
        row_count: int = 0
        size_bytes: int = 0
        partition_count: int = 0
        dictionaries: Dict[str, Dict[int, str]] = field(default_factory=dict)
        extra: Dict[str, Any] = field(default_factory=dict)

    @dataclass(frozen=True)
    class PartitionInfo:
        """Describes one physical partition (shard) within a table.
        
        Attributes:
            partition_id:  Unique identifier for this partition (e.g. shard index).
            row_count:     Number of rows in this partition.
            byte_offset:   Start byte within the file (for Range Requests / mmap).
            byte_length:   Length in bytes of this partition's data.
            row_group_idx: Parquet Row Group index (if applicable).
            extra:         Arbitrary metadata (e.g. centroid vector for neural sharding).
        """
        partition_id: Union[int, str]
        row_count: int = 0
        byte_offset: int = 0
        byte_length: int = 0
        row_group_idx: Optional[int] = None
        extra: Dict[str, Any] = field(default_factory=dict)

    class BaseStorageEngine(ABC):
        """Abstract base for all data storage backends.
        
        Any storage implementation (local file, remote VFS, cloud blob) must
        implement this interface to be usable with the Ursinas ecosystem
        via Dependency Injection.
        
        Contract:
            1. get_metadata()      — Discover table structure without reading data.
            2. list_partitions()   — Enumerate physical shards / row groups.
            3. open_stream()       — Open a seekable binary stream to raw data.
            4. read_partition()    — Read a specific partition into a dict of columns.
            5. write_table()       — Persist a table (dict of columns) to storage.
        
        Lifecycle:
            1. Engine is created (no I/O happens).
            2. User calls get_metadata(uri) to inspect the table.
            3. User calls list_partitions(uri) to discover shards.
            4. User calls read_partition(uri, partition_id) to load specific data.
            5. (Optional) User calls write_table(uri, data) to persist.
        
        Security:
            - Implementations MUST validate URIs against path traversal.
            - No I/O is permitted in __init__ (Lazy Instantiation).
        """

        @abstractmethod
        def get_metadata(self, uri: str) -> TableMetadata:
            """Fetch table metadata without reading the actual data.
            
            This is the first call in the lifecycle. It returns schema,
            row counts, partition maps, and Integer Dictionary mappings.
            
            Args:
                uri: The resource identifier (e.g. "file://./data/iris.urs").
            
            Returns:
                TableMetadata describing the table structure.
            
            Raises:
                FileNotFoundError: If the resource does not exist.
                PermissionError: If access is denied.
            """
            ...

        @abstractmethod
        def list_partitions(self, uri: str) -> List[PartitionInfo]:
            """Enumerate all physical partitions (shards) for a table.
            
            Each partition corresponds to a contiguous block of rows,
            typically mapped to a Parquet Row Group or a binary shard file.
            
            Args:
                uri: The resource identifier.
            
            Returns:
                Ordered list of PartitionInfo objects.
            """
            ...

        @abstractmethod
        def open_stream(self, uri: str, offset: int=0, length: int=-1) -> BinaryIO:
            """Open a seekable binary stream to the raw data.
            
            Supports Range-based access for efficient partition loading.
            The returned object must support .read(), .seek(), and .close().
            
            Args:
                uri:    The resource identifier.
                offset: Start byte (0-indexed). Default 0 = start of file.
                length: Number of bytes to expose. -1 = until EOF.
            
            Returns:
                A file-like object (BinaryIO) positioned at `offset`.
            """
            ...

        @abstractmethod
        def read_partition(self, uri: str, partition_id: Union[int, str], columns: Optional[List[str]]=None) -> Dict[str, Any]:
            """Read a specific partition into a dict of column arrays.
            
            This is the primary data ingestion method. It loads exactly one
            partition (shard / Row Group) and returns columnar data.
            
            Args:
                uri:          The resource identifier.
                partition_id: Which partition to read (from list_partitions()).
                columns:      Optional subset of columns to read (projection pushdown).
            
            Returns:
                Dict mapping column_name -> array-like data (list, numpy array, etc.).
                The arrays are framework-agnostic; the BackendEngine converts them.
            """
            ...

        @abstractmethod
        def write_table(self, uri: str, data: Dict[str, Any], metadata: Optional[TableMetadata]=None, mode: str='overwrite') -> None:
            """Persist a table (dict of columns) to storage.
            
            Args:
                uri:      The target resource identifier.
                data:     Dict mapping column_name -> array-like data.
                metadata: Optional TableMetadata (schema, dictionaries, etc.).
                          If None, schema is inferred from the data.
                mode:     "overwrite" (default) or "append".
            
            Raises:
                PermissionError: If the target is read-only (e.g. remote VFS).
            """
            ...

        @property
        @abstractmethod
        def name(self) -> str:
            """Human-readable name of this storage engine (e.g. 'file', 'vfs')."""
            ...

        @property
        @abstractmethod
        def protocol(self) -> str:
            """URI protocol this engine handles (e.g. 'file', 'https', 'ursinas')."""
            ...

        def close(self) -> None:
            """Release any resources held by this engine.
            
            Default implementation is a no-op. Override if the engine
            holds open file handles, connections, or mmap objects.
            """
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()
            return False

        def read_table(self, uri: str, columns: Optional[List[str]]=None) -> Dict[str, Any]:
            """Read ALL partitions of a table and merge into a single dict.
            
            Default implementation: iterates over list_partitions() and
            concatenates results. Concrete engines may override this with
            a more efficient bulk-read path.
            
            Args:
                uri:     The resource identifier.
                columns: Optional column subset.
            
            Returns:
                Dict mapping column_name -> concatenated array-like data.
            """
            partitions = self.list_partitions(uri)
            if not partitions:
                return {}
            merged: Dict[str, list] = {}
            for part in partitions:
                chunk = self.read_partition(uri, part.partition_id, columns=columns)
                for col_name, col_data in chunk.items():
                    if col_name not in merged:
                        merged[col_name] = []
                    if isinstance(col_data, list):
                        merged[col_name].extend(col_data)
                    else:
                        merged[col_name].append(col_data)
            return merged
finally:
    system.watchdog.stop()
    system.exit_sandbox()