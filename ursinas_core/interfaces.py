# HMAC-SHA256: 0bf0af6af5bc4b19c0a6ac7aa45b268aba062279ab9b7233b813f0c7829c8a46
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    from typing import Any, BinaryIO, Dict, List, Optional, Union
    from enum import Enum
    from solidthon.core import solid
    from .protocols import IColumnSchema, ITableMetadata, IPartitionInfo

    class ColumnType(Enum):
        FLOAT32 = 'float32'
        FLOAT64 = 'float64'
        INT32 = 'int32'
        INT64 = 'int64'
        BOOL = 'bool'
        STRING = 'string'
        BYTES = 'bytes'
        DATETIME = 'datetime'
        CATEGORICAL = 'categorical'

    @solid
    class ColumnSchema(IColumnSchema):

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, name: str, dtype: Union[str, ColumnType]=ColumnType.FLOAT32, nullable: bool=False, dictionary_id: str=''):
            obj = object.__new__(cls)
            obj.name = name
            obj.dtype = dtype
            obj.nullable = nullable
            obj.dictionary_id = dictionary_id
            return obj

    @solid
    class TableMetadata(ITableMetadata):

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, columns: tuple=(), row_count: int=0, size_bytes: int=0, partition_count: int=0, dictionaries: Any=None, extra: Any=None):
            obj = object.__new__(cls)
            obj.columns = list(columns)
            obj.row_count = row_count
            obj.size_bytes = size_bytes
            obj.partition_count = partition_count
            obj.dictionaries = dictionaries if dictionaries is not None else {}
            obj.extra = extra if extra is not None else {}
            return obj

    @solid
    class PartitionInfo(IPartitionInfo):

        @classmethod
        def _invariants(cls) -> bool:
            return True

        @classmethod
        def __solid_init__(cls, partition_id: Union[int, str], row_count: int=0, byte_offset: int=0, byte_length: int=0, row_group_idx: int=-1, extra: Any=None):
            obj = object.__new__(cls)
            obj.partition_id = partition_id
            obj.row_count = row_count
            obj.byte_offset = byte_offset
            obj.byte_length = byte_length
            obj.row_group_idx = row_group_idx
            obj.extra = extra if extra is not None else {}
            return obj
finally:
    system.watchdog.stop()
    system.exit_sandbox()