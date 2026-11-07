# HMAC-SHA256: 60b8971827d4a3c35268b4b5c469246d0695452b6f2026d6f5fac322752e20f7
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    from typing import Protocol, runtime_checkable, Any, List, Dict, Sequence, Union

    @runtime_checkable
    class IColumnSchema(Protocol):
        name: str
        dtype: Any
        nullable: bool
        dictionary_id: str

    @runtime_checkable
    class ITableMetadata(Protocol):
        columns: list
        row_count: int
        size_bytes: int
        partition_count: int
        dictionaries: dict
        extra: dict

    @runtime_checkable
    class IPartitionInfo(Protocol):
        partition_id: Union[int, str]
        row_count: int
        byte_offset: int
        byte_length: int
        row_group_idx: int
        extra: dict

    @runtime_checkable
    class IStorageEngine(Protocol):
        """Abstract interface for all data storage backends."""
        pass

    @runtime_checkable
    class IFileSystem(Protocol):
        """Abstract interface for local file system operations."""
        pass

    @runtime_checkable
    class IVirtualFileSystem(Protocol):
        """Abstract interface for remote/virtual file system operations."""
        pass

    @runtime_checkable
    class IBaseCTX(Protocol):
        hash_table: dict
        ops_log: dict
        inputs: dict
        id_to_uuid: dict
        _counter: int
        name: str
        input_map: dict
        exec_locals: dict
        exec_globals: dict

        def add_input(self, id: str, name: str='', shape: Any=None, dtype: Any=None) -> None:
            ...

        def get_next_id(self, prefix: str='df_') -> str:
            ...

        def new_uuid(self) -> str:
            ...

        def register_node(self, node: Any) -> None:
            ...

    @runtime_checkable
    class ISchema(Protocol):
        columns: list
        types: list
        shape: Any

    @runtime_checkable
    class IRNodeProtocol(Protocol):
        target_id: str
        op_type: str
        func_name: str
        inputs: list
        params: dict
        metadata: dict
        source_context: str

    @runtime_checkable
    class IDictionaryBuilder(Protocol):
        _str_to_id: dict
        _id_to_str: dict
        _frozen: bool

        def fit(self, values: Sequence[Any]) -> 'IDictionaryBuilder':
            ...

        def extend(self, values: Sequence[Any]) -> List[str]:
            ...

        def freeze(self) -> 'IDictionaryBuilder':
            ...

        def encode(self, values: Sequence[Any]) -> List[int]:
            ...

        def decode(self, ids: Sequence[int]) -> List[str]:
            ...

        def to_dict(self) -> Dict[str, str]:
            ...

        @property
        def size(self) -> int:
            ...

        @property
        def is_frozen(self) -> bool:
            ...

        def __contains__(self, value: Any) -> bool:
            ...

    @runtime_checkable
    class IGlobalDictionaryRegistry(Protocol):
        _builders: dict

        def fit_column(self, dict_id: str, values: Sequence[Any]) -> IDictionaryBuilder:
            ...

        def get_builder(self, dict_id: str) -> Any:
            ...

        def __contains__(self, dict_id: str) -> bool:
            ...

        def encode_column(self, dict_id: str, values: Sequence[Any]) -> List[int]:
            ...

        def decode_column(self, dict_id: str, ids: Sequence[int]) -> List[str]:
            ...

        def to_manifest(self) -> Dict[str, Dict[str, str]]:
            ...

        @property
        def dict_ids(self) -> List[str]:
            ...

    @runtime_checkable
    class IPrefetchBuffer(Protocol):
        """Abstract interface for prefetch buffers."""
        pass

    @runtime_checkable
    class IRelationDataFrame(Protocol):
        """Abstract protocol for differentiable relation DataFrames."""
        data: Any
        columns: List[str]
        differentiable: bool

        def to_tensor(self) -> Any:
            ...

        def to_pandas(self) -> Any:
            ...

    @runtime_checkable
    class ITensorBackendEngine(Protocol):
        """Abstract protocol for tensor IR execution and parameter management."""

        def execute_graph(self, ssa_ir: Any, context: Any) -> Any:
            ...

        def register_parameter(self, name: str, tensor: Any) -> None:
            ...

        def create_dataframe(self, data: Any, columns: List[str], differentiable: bool=False) -> IRelationDataFrame:
            ...

    @runtime_checkable
    class IStorageBackend(Protocol):
        """Abstract protocol for table persistence, index management, and WAL transactions."""

        def save_table(self, table_name: str, df: Any, metadata: Dict[str, Any]) -> bool:
            ...

        def load_table(self, table_name: str) -> Any:
            ...

        def append_documents(self, table_name: str, doc_ids: List[str], vectors: Any, texts: List[str]) -> bool:
            ...

        def search_hybrid(self, table_name: str, query_vector: Any, query_text: str, top_k: int, alpha: float) -> Any:
            ...

        def flush_wal(self) -> None:
            ...

    @runtime_checkable
    class INormalizer(Protocol):
        """Abstract protocol for continuous probability normalizers (entmax, sparsemax, softmax)."""

        def __call__(self, logits: Any, dim: int=-1) -> Any:
            ...
finally:
    system.watchdog.stop()
    system.exit_sandbox()