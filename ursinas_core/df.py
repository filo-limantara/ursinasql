# HMAC-SHA256: f84022ce6d161987bf4277e519a19277c5f19f95233d25ce335555491a089f23
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    from typing import List, Union, Optional, Any, Type
    from ursinas_core.ir import IRNode, Schema
    from ursinas_core.context import CTX

    class BaseDF:
        """
        Framework-agnostic base class for SSA DataFrames.
        Responsible for tracking graph metadata, schemas, and providing generic
        node-building methods that do not depend on a specific execution backend.
        """

        @classmethod
        def from_uri(cls, uri: str, ctx: CTX, registry: Optional[Any]=None, **kwargs: Any) -> 'BaseDF':
            """Initialize a DataFrame from a URI using the storage engine registry.
            
            Args:
                uri: The resource identifier (e.g. 'file://data.urs').
                ctx: The graph context.
                registry: Optional EngineRegistry. If None, uses a default logic.
                **kwargs: Extra params for the storage engine.
            """
            from ursinas_core.uri import EngineRegistry
            if registry is None:
                from solidthon.system import system
                system.exit_sandbox()
                import os
                from ursinas_core.file_engine import FileStorageEngine
                from ursinas_core.uri import parse_uri as _parse_uri
                _, _path = _parse_uri(uri)
                _root = os.path.dirname(os.path.abspath(_path)) or os.getcwd()
                registry = EngineRegistry()
                registry.register('file', FileStorageEngine(root_dir=_root))
            engine = registry.resolve(uri)
            meta = engine.get_metadata(uri)
            _new_id = ctx.get_next_id()
            return cls(ctx=ctx, cols=[c.name for c in meta.columns], types=[c.dtype for c in meta.columns], db_name=engine.name, role='data', metadata={'uri': uri, 'storage_meta': meta}, prev_ops=IRNode(target_id=_new_id, op_type='source', func_name='read_uri', inputs=[], params={'uri': uri}), id=_new_id)

        def __init__(self, ctx: CTX, cols: list, types: list, db_name: str='self', prev_ops: Union[IRNode, None]=None, id: Union[str, None]=None, metadata: dict=None, shape: tuple=None, role: str='param', df_schema: Any=None):
            self.ctx = ctx
            self.metadata = metadata or {}
            self.uuid = ctx.new_uuid()
            self.role = role
            if id is not None:
                self.id = id
            else:
                self.id = self.ctx.get_next_id()
            ctx.hash_table[self.id] = self
            ctx.id_to_uuid[self.id] = self.uuid
            if prev_ops:
                ctx.register_node(prev_ops)
            self.db_name = db_name
            self.cols = cols
            self.types = types
            self.shape = shape
            if cols:
                self.columns_dict = {k: i for i, k in enumerate(cols)}
                self.type_dict = {k: types[i] for i, k in enumerate(cols)}
            else:
                self.columns_dict = {}
                self.type_dict = {}
            self.prev_ops = prev_ops
            self.sub_node = []
            self._schema_cache = None
            self.df_schema = df_schema

        def _emit_op(self, op_type: str, func_name: str, params: dict=None, inputs: list=None) -> 'BaseDF':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            _inputs = inputs if inputs is not None else [self.id]
            _params = params or {}
            return self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type=op_type, func_name=func_name, inputs=_inputs, params=_params), id=_new_id, df_schema=self.df_schema)

        def resolve_schema(self) -> Schema:
            """Propagate and resolve schema for this DataFrame."""
            if self._schema_cache:
                return self._schema_cache
            if self.cols is not None and self.types is not None:
                self._schema_cache = Schema(columns=tuple(self.cols), types=tuple(self.types), shape=self.shape)
                return self._schema_cache
            if self.prev_ops is None:
                if self.cols is None:
                    return Schema(shape=self.shape)
                return Schema(columns=self.cols, types=self.types, shape=self.shape)
            input_schemas = []
            for inp_id in self.prev_ops.inputs:
                obj = self.ctx.hash_table.get(inp_id)
                if hasattr(obj, 'resolve_schema'):
                    input_schemas.append(obj.resolve_schema())
                else:
                    input_schemas.append(None)
            schema = self.compute_schema(self.prev_ops, input_schemas)
            self._schema_cache = schema
            if schema.columns:
                self.cols = schema.columns
                self.columns_dict = {k: i for i, k in enumerate(self.cols)}
            if schema.types:
                self.types = schema.types
                self.type_dict = {k: self.types[i] for i, k in enumerate(self.cols)}
            if schema.shape:
                self.shape = schema.shape
            return schema

        def compute_schema(self, op: IRNode, input_schemas: List[Schema]) -> Schema:
            """Override this in subclasses to handle specific operations."""
            if input_schemas and input_schemas[0]:
                return input_schemas[0]
            return Schema()

        def mk_node(self, id):
            self.sub_node = list(set(self.sub_node + [id]))

        def rm_node(self, id):
            self.sub_node = list(set(self.sub_node) - set([id]))

        def create_new_uuid(self):
            return 'df_' + self.ctx.new_uuid()

        def select(self, cols: list[str]) -> 'BaseDF':
            self.resolve_schema()
            if self.prev_ops and self.prev_ops.op_type == 'concat' and (self.prev_ops.params.get('axis') == 1):
                if len(cols) == 1:
                    colname = cols[0]
                    for inp_id in self.prev_ops.inputs:
                        inp_obj = self.ctx.hash_table.get(inp_id)
                        if inp_obj and colname in inp_obj.cols:
                            return inp_obj.select([colname])
            for col in cols:
                if col not in self.columns_dict:
                    raise ValueError(f"Column '{col}' not found. Available: {self.cols}")
            list_idx = [str(self.columns_dict.get(colname)) for colname in cols]
            list_types = [str(self.type_dict.get(colname)) for colname in cols]
            _str_list_idx = ','.join(list_idx)
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_shape = None
            if self.shape and len(self.shape) >= 2:
                new_shape = (self.shape[0], len(cols))
            return self.__class__(ctx=self.ctx, cols=cols, types=list_types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='select', func_name=self.db_name or 'select', inputs=[self.id], params={'cols_idx': _str_list_idx}), id=_new_id, shape=new_shape)

        def unary_op(self, fx: str, **kwargs) -> 'BaseDF':
            """Unary operation that preserves columns and types."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            return self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='unary_op', func_name=fx, inputs=[self.id], params=kwargs), id=_new_id)

        def op(self, fx: str, x: Union[int, float, str, 'BaseDF']) -> 'BaseDF':
            return self._op_internal(fx, self, x)

        @classmethod
        def _op_internal(cls, fx: str, left: Union[int, float, str, 'BaseDF'], right: Union[int, float, str, 'BaseDF']) -> 'BaseDF':
            if isinstance(left, BaseDF):
                ctx = left.ctx
                ref_df = left
            elif isinstance(right, BaseDF):
                ctx = right.ctx
                ref_df = right
            else:
                raise Exception('At least one operand must be a BaseDF object')
            if isinstance(left, BaseDF) and isinstance(right, BaseDF):
                left_types = [str(t) for t in left.types]
                right_types = [str(t) for t in right.types]
                if left_types != right_types:
                    if len(left_types) == 1 or len(right_types) == 1:
                        pass
                    else:
                        raise TypeError(f'Incompatible types for {fx}: {left.types} vs {right.types}')
            _new_id = ctx.get_next_id()
            if isinstance(left, BaseDF):
                left.mk_node(_new_id)
            if isinstance(right, BaseDF):
                right.mk_node(_new_id)
            inputs = [left.id if isinstance(left, BaseDF) else left, right.id if isinstance(right, BaseDF) else right]
            effective_cls: Type[BaseDF] = left.__class__ if isinstance(left, BaseDF) else right.__class__
            return effective_cls(ctx=ctx, cols=[f'{_new_id}_c{i}' for i in range(len(ref_df.cols))], types=ref_df.types, db_name=ref_df.db_name, prev_ops=IRNode(target_id=_new_id, op_type='binary_op', func_name=fx, inputs=inputs), id=_new_id)

        def rename(self, columns: Union[dict, list]) -> 'BaseDF':
            """
            Return a copy of the DF with renamed columns.
            Warning: This creates a new DF object but pointing to the SAME underlying graph node (same ID).
            """
            if isinstance(columns, list):
                if len(columns) != len(self.cols):
                    raise ValueError('Length mismatch for list-based rename')
                new_cols = columns
            else:
                new_cols = [columns.get(c, c) for c in self.cols]
            return self.__class__(ctx=self.ctx, cols=new_cols, types=self.types, db_name=self.db_name, prev_ops=self.prev_ops, id=self.id)

        def save(self, uri: str, mode: str='overwrite', registry: Optional[Any]=None) -> None:
            """Save this DataFrame's materialized data to a URI.
    
            This writes the DataFrame's column data to storage using the
            appropriate engine resolved from the URI protocol.
    
            Args:
                uri:      Target URI (e.g. 'file://output.urs', './output_dir').
                mode:     'overwrite' (default) or 'append'.
                registry: Optional EngineRegistry. If None, uses FileStorageEngine.
    
            Raises:
                ValueError: If the DataFrame has no materialized data.
            """
            from ursinas_core.uri import EngineRegistry
            from ursinas_core.file_engine import FileStorageEngine
            from ursinas_core.interfaces import TableMetadata, ColumnSchema, ColumnType
            if registry is None:
                from solidthon.system import system
                system.exit_sandbox()
                import os
                from ursinas_core.uri import parse_uri as _parse_uri
                _, _path = _parse_uri(uri)
                _root = os.path.dirname(os.path.abspath(_path)) or os.getcwd()
                registry = EngineRegistry()
                registry.register('file', FileStorageEngine(root_dir=_root))
            engine = registry.resolve(uri)
            data = {}
            if hasattr(self, '_data_tensor'):
                import torch
                tensor = self._data_tensor
                if tensor is not None:
                    for i, col_name in enumerate(self.cols):
                        if tensor.ndim == 1:
                            data[col_name] = tensor.tolist()
                        else:
                            data[col_name] = tensor[:, i].tolist()
            elif hasattr(self, '_materialized_data') and self._materialized_data:
                data = self._materialized_data
            else:
                for col_name in self.cols:
                    data[col_name] = []
            columns = []
            for i, col_name in enumerate(self.cols):
                dtype_str = str(self.types[i]) if self.types else 'float32'
                dtype_str = dtype_str.replace('torch.', '')
                dtype = dtype_str
                dict_id = ''
                if hasattr(self, 'metadata') and isinstance(self.metadata, dict):
                    storage_meta = self.metadata.get('storage_meta')
                    if storage_meta:
                        for c in storage_meta.columns:
                            if c.name == col_name and c.dictionary_id:
                                dict_id = c.dictionary_id
                                break
                columns.append(ColumnSchema.__solid_init__(name=col_name, dtype=dtype, nullable=False, dictionary_id=dict_id))
            row_count = len(data[self.cols[0]]) if self.cols and data.get(self.cols[0]) else 0
            metadata = TableMetadata.__solid_init__(columns=columns, row_count=row_count, partition_count=1, dictionaries=self.metadata.get('storage_meta', {}).dictionaries if hasattr(self, 'metadata') and isinstance(self.metadata, dict) and self.metadata.get('storage_meta') and hasattr(self.metadata['storage_meta'], 'right_dictionaries') else {})
            engine.write_table(uri, data, metadata=metadata, mode=mode)

        @classmethod
        def load(cls, uri: str, ctx: Optional[CTX]=None, registry: Optional[Any]=None) -> 'BaseDF':
            """Load a DataFrame from a URI (convenience wrapper around from_uri).
    
            If no CTX is provided, creates a fresh one.
    
            Args:
                uri:      Source URI (e.g. 'file://data.urs', './data_dir').
                ctx:      Optional graph context. Created if not provided.
                registry: Optional EngineRegistry.
    
            Returns:
                A BaseDF initialized from the stored data.
            """
            if ctx is None:
                ctx = CTX(name='loaded_table')
            return cls.from_uri(uri, ctx=ctx, registry=registry)
finally:
    system.watchdog.stop()
    system.exit_sandbox()