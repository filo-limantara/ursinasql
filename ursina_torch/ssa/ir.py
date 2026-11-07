from __future__ import annotations
import os
# HMAC-SHA256: 8b82f27aafdc3e7be7e9994cca04351f61f07a8b698f08dfe7ada702c8aa628b
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    from typing import TYPE_CHECKING
    import importlib
    __version__ = '0.7.0-beta'
    from ursinas_core import IRNode, Schema, BackendEngine, BaseDF
    from ursinas_core import uuid_as_variable, pretty_print
    from ursinas_core.context import CTX as _BaseCTX
    if TYPE_CHECKING:
        import torch
        import torch.nn as nn
    else:

        class LazyProxy:

            def __init__(self, name):
                self._name = name
                self._mod = None

            def _load(self):
                if not self._mod:
                    self._mod = importlib.import_module(self._name)
                return self._mod

            def __getattr__(self, item):
                return getattr(self._load(), item)
        torch = LazyProxy('torch')
        nn = LazyProxy('torch.nn')
    from typing import Union, List, Any
    import functools
    if TYPE_CHECKING:
        from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator

    def patch_torch_ops():
        import ursina_torch as pp
        if not hasattr(torch.matmul, '_patched'):
            _orig_matmul = torch.matmul

            def _pm(*args, **kwargs):
                if len(args) == 3:
                    return _orig_matmul(args[0], args[2])
                return _orig_matmul(*args, **kwargs)
            _pm._patched = True
            torch.matmul = _pm
        if not hasattr(torch.add, '_patched'):
            _orig_add = torch.add

            def _pa(*args, **kwargs):
                if len(args) == 3:
                    return _orig_add(args[0], args[1])
                return _orig_add(*args, **kwargs)
            _pa._patched = True
            torch.add = _pa
        if not hasattr(torch.mul, '_patched'):
            _orig_mul = torch.mul

            def _pmu(*args, **kwargs):
                if len(args) == 3:
                    return _orig_mul(args[0], args[1])
                return _orig_mul(*args, **kwargs)
            _pmu._patched = True
            torch.mul = _pmu

    class CTX:
        """PyTorch-specific graph context.
        
        Wraps generic graph management (hash_table, ops_log, id generation)
        from ursinas_core.CTX and adds PyTorch-specific fields:
            - training_spec: Training hyperparameters
            - forward_input_varname: Variable name for the PyTorch forward pass
            - register_parameter / get_param: External parameter management
        """

        def __init__(self, name='Model', input_map=None, exec_locals=None, exec_globals=None, training_spec: TrainingSpec=None, forward_input_varname: str='x'):
            self.core = _BaseCTX(name=name, input_map=input_map, exec_locals=exec_locals, exec_globals=exec_globals)
            self.forward_input_varname = forward_input_varname
            self.training_spec = training_spec

        @property
        def name(self):
            return self.core.name

        @property
        def input_map(self):
            return self.core.input_map

        @property
        def ops_log(self):
            return self.core.ops_log

        def __getattr__(self, name: str):
            """Forward missing attributes/methods to the core BaseCTX."""
            if hasattr(self.core, name):
                return getattr(self.core, name)
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        @property
        def hash_table(self):
            return self.core.hash_table
            
        def register_node(self, node):
            self.ops_log[node.target_id] = node


        @property
        def id_to_uuid(self):
            return self.core.id_to_uuid

        @property
        def exec_locals(self):
            return self.core.exec_locals

        @property
        def exec_globals(self):
            return self.core.exec_globals

        def get_next_id(self, prefix: str='df_'):
            return self.core.get_next_id(prefix)

        def new_uuid(self):
            return self.core.new_uuid()

        def register_parameter(self, param_obj, name, optimized=True, inplace=False):
            """
            Registers an external parameter/module for use in the graph.
            
            Args:
                param_obj: The PyTorch Module or Tensor.
                name: Unique name (ID) for this parameter in the graph.
                optimized (bool): If True, requires_grad will be set to True (trainable).
                inplace (bool): If True, uses the object reference directly (Reference/Shared).
                                If False, initializes a new object using the provided one as template (Copy).
            """
            self.core.exec_locals[name] = param_obj
            import torch.nn as nn
            op_type = 'external_module' if isinstance(param_obj, nn.Module) else 'external_tensor'
            self.core.ops_log[name] = IRNode(target_id=name, op_type=op_type, func_name='external', inputs=[], params={'optimized': optimized, 'inplace': inplace, 'source_obj': name})
            self.core.id_to_uuid[name] = name

        def get_param(self, name: str) -> 'DF':
            """
            Retrieves a registered parameter as a DataFrame/Node for use in the graph.
            """
            if name not in self.ops_log:
                raise ValueError(f"Parameter '{name}' not found. Register it first using register_parameter().")
            obj = self.exec_locals.get(name)
            import torch
            shape = tuple(obj.shape) if hasattr(obj, 'shape') else None
            dtype = obj.dtype if hasattr(obj, 'dtype') else torch.float32
            cols = None
            if shape and len(shape) > 0:
                feat_dim = shape[-1]
                cols = [f'{name}_{i}' for i in range(feat_dim)]
                types = [dtype] * feat_dim
            else:
                cols = [name]
                types = [dtype]
            return DF(ctx=self, cols=cols, types=types, db_name=name, id=name, shape=shape, prev_ops=self.ops_log[name])

    class DF(BaseDF):

        def codegen(self, uuid_varname: bool=False) -> list[str]:
            """Returns deduplicated topological list of operations required for this DF."""
            visited = set()
            code = []

            def render_op(df_id):
                ir = self.ctx.ops_log.get(df_id)
                if not ir:
                    return None

                def get_name(uid):
                    return self.ctx.id_to_uuid.get(uid, uid) if uuid_varname else uid
                target = get_name(ir.target_id)
                inputs = [get_name(i) if isinstance(i, str) and i in self.ctx.id_to_uuid else repr(i) for i in ir.inputs]
                if ir.op_type == 'select':
                    cols_idx = ir.params.get('cols_idx', '')
                    return f'{target} = {ir.func_name}.{inputs[0]}[{cols_idx}]'
                elif ir.op_type == 'binary_op':
                    return f'{target} = {ir.func_name}({inputs[0]}, {inputs[1]})'
                elif ir.op_type == 'concat':
                    axis = ir.params.get('axis', 0)
                    items_str = ', '.join([str(x) for x in inputs])
                    return f'_c_objs_{target} = [x if x.ndim > 1 else x.view(-1, 1) for x in [{items_str}]]\n            _max_b_{target} = max([x.shape[0] for x in _c_objs_{target}])\n            {target} = torch.cat([x.expand(_max_b_{target}, -1) for x in _c_objs_{target}], dim={axis})'
                elif ir.op_type == 'soft_filter':
                    return f'{target} = {inputs[0]} * {inputs[1]}'
                elif ir.op_type == 'soft_merge':
                    sdim = ir.params.get('softmax_dim')
                    expr = f'torch.matmul({inputs[2]}, {inputs[1]})'
                    if sdim is not None:
                        expr = f'torch.softmax({expr}, dim={sdim})'
                    return f'{target}_f = {expr} \n            {target} = torch.cat(({inputs[0]}, {target}_f), dim=1)'
                elif ir.op_type == 'unary_op':
                    kwarg_str = ', '.join([f'{k}={v}' for k, v in ir.params.items()])
                    if kwarg_str:
                        kwarg_str = ', ' + kwarg_str
                    return f'{target} = {ir.func_name}({inputs[0]}{kwarg_str})'
                elif ir.op_type == 'hard_filter':
                    t = ir.params.get('threshold', 0.5)
                    return f'{target}_mask = ({inputs[0]} >= {t}).float()\n            {target} = {inputs[0]} * ({target}_mask - {inputs[0]}.detach() + {inputs[0]})'
                elif ir.op_type == 'hard_merge':
                    return f'{target}_w_idx = torch.argmax({inputs[2]}, dim=1)\n            {target}_w_hard = torch.nn.functional.one_hot({target}_w_idx, num_classes={inputs[2]}.shape[1]).float()\n            {target}_w_ste = {target}_w_hard - {inputs[2]}.detach() + {inputs[2]}\n            {target}_f = torch.matmul({target}_w_ste, {inputs[1]})\n            {target} = torch.cat(({inputs[0]}, {target}_f), dim=1)'
                elif ir.op_type == 'embedding':
                    idx = ir.params.get('idx', 0)
                    emb_name = f'emb_{target}'
                    return f'{target} = self.{emb_name}({inputs[0]}[:, {idx}].long())'
                elif ir.op_type == 'external_tensor':
                    return f'{target} = self.p_{target}'
                elif ir.op_type == 'parameter':
                    return f'{target} = self.{target}'
                elif ir.op_type == 'agg':
                    dim = ir.params.get('dim', 0)
                    return f'{target} = {ir.func_name}({inputs[0]}, dim={dim})'
                elif ir.op_type == 'variadic_op':
                    args_str = ', '.join([str(x) for x in inputs])
                    if ir.func_name in ['stack', 'cat']:
                        return f'{target} = torch.{ir.func_name}([{args_str}], dim=1)'
                    if ir.func_name in ['torch.matmul', 'torch.add', 'torch.sub', 'torch.mul', 'torch.div', 'matmul', 'add', 'sub', 'mul', 'div']:
                        if ir.func_name in ['torch.add', 'torch.sub', 'torch.mul', 'torch.div', 'add', 'sub', 'mul', 'div'] and len(inputs) == 2:
                            return f'''_tensors_{target} = [(x if not isinstance(x, torch.Tensor) or x.ndim > 1 else x.view(-1, 1)) for x in [{args_str}]]
            {target} = {ir.func_name if ir.func_name.startswith('torch.') else 'torch.' + ir.func_name}(*_tensors_{target})'''
                        return f"{target} = {ir.func_name if ir.func_name.startswith('torch.') else 'torch.' + ir.func_name}({args_str})"
                    if ir.func_name == 'l2_dist':
                        return f'{target} = torch.cdist({args_str})'
                    if ir.func_name == 'min_index':
                        return f'{target} = torch.argmin({args_str}, dim=1)'
                    if ir.func_name == 'min':
                        return f'{target} = torch.min({args_str}, dim=1)[0]'
                    if ir.func_name == 'mean':
                        return f'{target} = torch.mean({args_str})'
                    return f'{target} = {ir.func_name}({args_str})'
                elif ir.op_type == 'argsort':
                    desc = ir.params.get('descending', False)
                    stable = ir.params.get('stable', True)
                    return f'{target} = torch.argsort({inputs[0]}, dim=0, descending={desc}, stable={stable})'
                elif ir.op_type == 'take':
                    return f'{target} = torch.index_select({inputs[0]}, 0, {inputs[1]}.squeeze())'
                elif ir.op_type == 'merge':
                    how = ir.params.get('how', 'inner')
                    right_key_idx = ir.params.get('right_on_idx', 0)
                    return f"{target} = pp.merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, {inputs[3]}, how='{how}')"
                elif ir.op_type == 'window_function':
                    func = ir.params.get('func')
                    args_str = ', '.join(inputs)
                    kwargs_str = f"func='{func}', ascending={ir.params.get('ascending')}, n_part={ir.params.get('num_partition_keys')}, n_order={ir.params.get('num_order_keys')}"
                    return f'{target} = pp.apply_window_function({args_str}, {kwargs_str})'
                elif ir.op_type == 'case_when':
                    return f"{target} = pp.apply_case_when({', '.join(inputs)}, cases={ir.params.get('cases')}, default={ir.params.get('default')})"
                elif ir.op_type.startswith('dt_'):
                    part = ir.op_type.replace('dt_', '')
                    return f"{target} = pp.apply_dt_part({inputs[0]}, part='{part}')"
                elif ir.op_type == 'shift':
                    p = ir.params.get('periods', 1)
                    fv = ir.params.get('fill_value', 0)
                    return f'{target} = pp.apply_shift({inputs[0]}, periods={p}, fill_value={fv})'
                elif ir.op_type == 'isin':
                    vals = ir.params.get('values', [])
                    return f'{target} = pp.apply_isin({inputs[0]}, values={vals})'
                elif ir.op_type == 'rolling':
                    w = ir.params.get('window', 3)
                    mp = ir.params.get('min_periods')
                    c = ir.params.get('center', False)
                    f = ir.params.get('func', 'mean')
                    return f"{target} = pp.apply_rolling({inputs[0]}, window={w}, min_periods={mp}, center={c}, func='{f}')"
                    f = ir.params.get('func', 'mean')
                    return f"{target} = pp.apply_rolling({inputs[0]}, window={w}, min_periods={mp}, center={c}, func='{f}')"
                elif ir.op_type == 'fillna':
                    v = ir.params.get('value', 0.0)
                    return f'{target} = pp.apply_fillna({inputs[0]}, value={v})'
                elif ir.op_type == 'interpolate':
                    m = ir.params.get('method', 'linear')
                    return f"{target} = pp.apply_interpolate({inputs[0]}, method='{m}')"
                elif ir.op_type == 'melt':
                    id_v = ir.params.get('id_vars')
                    val_v = ir.params.get('value_vars')
                    return f"{target} = pp.apply_melt({inputs[0]}, id_vars={id_v}, value_vars={val_v}, all_cols={(ir.inputs[0].cols if hasattr(ir.inputs[0], 'cols') else [])})"
                elif ir.op_type == 'melt':
                    id_v = ir.params.get('id_vars')
                    val_v = ir.params.get('value_vars')
                    return f"{target} = pp.apply_melt({inputs[0]}, id_vars={id_v}, value_vars={val_v}, all_cols={(ir.inputs[0].cols if hasattr(ir.inputs[0], 'cols') else [])})"
                elif ir.op_type == 'pivot_table':
                    idx = ir.params.get('index')
                    col = ir.params.get('columns')
                    val = ir.params.get('values')
                    agg = ir.params.get('aggfunc', 'mean')
                    fill = ir.params.get('fill_value', 0.0)
                    return f"{target} = pp.apply_pivot_table({inputs[0]}, index={idx}, columns={col}, values={val}, aggfunc='{agg}', fill_value={fill})"
                elif ir.op_type == 'head':
                    n = ir.params.get('n', 5)
                    return f'{target} = {inputs[0]}[:{n}]'
                elif ir.op_type == 'tail':
                    n = ir.params.get('n', 5)
                    return f'{target} = {inputs[0]}[-{n}:]'
                return f'# unknown op type: {ir.op_type}'

            def traverse(df_id):
                if df_id in visited:
                    return
                ir = self.ctx.ops_log.get(df_id)
                if ir:
                    for prev in ir.inputs:
                        if isinstance(prev, str) and prev in self.ctx.id_to_uuid:
                            traverse(prev)
                    line = render_op(df_id)
                    if line:
                        code.append(line)
                visited.add(df_id)
            traverse(self.id)
            return code

        def soft_filter(self, mask: Union[float, DF]) -> DF:
            """Fuzzy filtering: df * mask (broadcasting supported)"""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            if isinstance(mask, DF):
                mask.mk_node(_new_id)
            return self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='soft_filter', func_name='torch.mul', inputs=[self.id, mask.id if isinstance(mask, DF) else mask]), id=_new_id, shape=self.shape)

        def soft_merge(self, other: DF, weights: Union[torch.Tensor, DF], softmax_dim: Union[int, None]=None) -> DF:
            """
            Fuzzy Join/Merge: new_features = weights @ other.
            Result is concat(self, new_features).
            """
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            other.mk_node(_new_id)
            if isinstance(weights, DF):
                weights.mk_node(_new_id)
            new_cols = [f'soft_{c}' for c in other.cols]
            final_cols = self.cols + new_cols
            final_types = self.types + other.types
            return self.__class__(ctx=self.ctx, cols=final_cols, types=final_types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='soft_merge', func_name='torch.matmul', inputs=[self.id, other.id, weights.id if isinstance(weights, DF) else weights], params={'softmax_dim': softmax_dim}), id=_new_id)

        def hard_filter(self, threshold: float=0.5) -> DF:
            """Binary filtering with STE: forward=Step, backward=Identity"""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            return self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='hard_filter', func_name='ste_filter', inputs=[self.id], params={'threshold': threshold}), id=_new_id, shape=self.shape)

        def hard_merge(self, other: DF, weights: Union[torch.Tensor, DF]) -> DF:
            """
            Hard Join: picks the best matching 'item' per row.
            Uses STE for gradients: forward=one_hot, backward=Identity (approx)
            """
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            other.mk_node(_new_id)
            if isinstance(weights, DF):
                weights.mk_node(_new_id)
            new_cols = [f'hard_{c}' for c in other.cols]
            final_cols = self.cols + new_cols
            final_types = self.types + other.types
            return self.__class__(ctx=self.ctx, cols=final_cols, types=final_types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='hard_merge', func_name='ste_merge', inputs=[self.id, other.id, weights.id if isinstance(weights, DF) else weights]), id=_new_id)

        def embed(self, col: str, dim: int=16) -> DF:
            """Transform a categorical (ordinal) column into an embedding vector."""
            self.resolve_schema()
            if col not in self.columns_dict:
                raise ValueError(f'Column {col} not found')
            col_idx = self.columns_dict[col]
            num_embeddings = 0
            search_df = self
            for _solidthon_iter in range(100000):
                if not search_df:
                    break
                if col in search_df.metadata.get('string_mappings', {}):
                    num_embeddings = len(search_df.metadata['string_mappings'][col])
                    break
                if search_df.prev_ops and isinstance(search_df.prev_ops.inputs[0], str):
                    search_df = self.ctx.hash_table.get(search_df.prev_ops.inputs[0])
                else:
                    break
            else:
                raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
            if num_embeddings == 0:
                num_embeddings = 1000
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_cols = [f'{col}_e{i}' for i in range(dim)]
            new_types = [torch.float32] * dim
            return self.__class__(ctx=self.ctx, cols=new_cols, types=new_types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='embedding', func_name='embedding_lookup', inputs=[self.id], params={'col': col, 'idx': col_idx, 'dim': dim, 'num_embeddings': num_embeddings}), id=_new_id)

        def relu(self):
            return self.unary_op('relu')

        def sigmoid(self):
            return self.unary_op('sigmoid')

        def tanh(self):
            return self.unary_op('tanh')

        def softmax(self, dim=1):
            return self.unary_op('softmax', dim=dim)

        def entmax15(self, dim=-1):
            return self.unary_op('entmax15', dim=dim)

        def entmax(self, dim=-1):
            return self.unary_op('entmax15', dim=dim)


        def agg(self, fx: str, dim: int=0) -> DF:
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            return self.__class__(ctx=self.ctx, cols=[f'{_new_id}_agg'], types=[self.types[0] if self.types else torch.float32], db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='agg', func_name=fx, inputs=[self.id], params={'dim': dim}), id=_new_id)

        def variadic_op(self, fx: str, *args: Union[int, float, str, DF], **kwargs) -> DF:
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            inputs = [self.id]
            for arg in args:
                if isinstance(arg, DF):
                    arg.mk_node(_new_id)
                    inputs.append(arg.id)
                else:
                    inputs.append(arg)
            num_new_cols = 1
            if fx == 'matmul':
                if args and isinstance(args[0], DF):
                    num_new_cols = len(args[0].cols)
            elif fx in ['add', 'sub', 'mul', 'div']:
                if args and isinstance(args[0], DF):
                    num_new_cols = max(len(self.cols), len(args[0].cols))
                else:
                    num_new_cols = len(self.cols)
            if num_new_cols == len(self.cols):
                cols = [f'{_new_id}_{c}' if not c.startswith(_new_id) else c for c in self.cols]
            elif num_new_cols > 1:
                cols = [f'{_new_id}_c{i}' for i in range(num_new_cols)]
            else:
                cols = [f'{_new_id}_c0']
            if num_new_cols == len(self.types):
                types = self.types
            else:
                types = [self.types[0] if self.types else torch.float32] * num_new_cols
            return self.__class__(ctx=self.ctx, cols=cols, types=types, db_name=self.db_name, prev_ops=IRNode(target_id=_new_id, op_type='variadic_op', func_name=fx, inputs=inputs, params=kwargs), id=_new_id)

        def transpose(self) -> DF:
            """Transpose the DataFrame (2D Tensor Swap)."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_shape = (self.shape[1], self.shape[0]) if self.shape else None
            new_cols = [f'r{i}' for i in range(self.shape[0] if self.shape else 1)]
            return self.__class__(ctx=self.ctx, cols=new_cols, types=[torch.float32] * (len(new_cols) if new_cols else 1), db_name=f'{self.db_name}.T', shape=new_shape, prev_ops=IRNode(target_id=_new_id, op_type='transpose', func_name='torch.transpose', inputs=[self.id], params={'dim0': 0, 'dim1': 1}), id=_new_id)

        @property
        def T(self) -> DF:
            return self.transpose()

    def __getattr__(name):
        if name in ('TrainingSpec', 'BaseEstimator', 'BaseClassifier', 'BaseRegressor', 'BaseTransformer', 'BaseClusterer', 'BaseMetaEstimator'):
            import ursina_torch
            return getattr(ursina_torch, name)
        raise AttributeError(f'module {__name__} has no attribute {name}')
finally:
    system.watchdog.stop()
    system.exit_sandbox()