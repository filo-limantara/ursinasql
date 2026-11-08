from __future__ import annotations
import os
# HMAC-SHA256: a261493f1621ffd223065668a31ab2e1e9451b0e120044736d7c1d34746d7ac1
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
    import uuid
    __version__ = '0.7.0-beta'
    if TYPE_CHECKING:
        import torch
        import torch.nn as nn
        import pandas as pd
        import numpy as np
        import xxhash
        import ursina_torch.ssa as ps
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
        pd = LazyProxy('pandas')
        np = LazyProxy('numpy')
        xxhash = LazyProxy('xxhash')
        ps = LazyProxy('ursina_torch.ssa')
    from typing import Union, List, Optional, Any
    from dataclasses import dataclass, field
    from .training import *

    @dataclass
    class LazyInitializer:
        init_type: Any
        shape: tuple
        
        def resolve(self, batch_size: int) -> torch.Tensor:
            if callable(self.init_type):
                return self.init_type(batch_size)
                
            shape_tuple = self.shape if isinstance(self.shape, tuple) else (self.shape,)
            full_shape = (batch_size,) + shape_tuple
            
            if self.init_type == 'xavier':
                tensor = torch.empty(full_shape)
                nn.init.xavier_uniform_(tensor)
                return tensor
            elif self.init_type == 'kaiming':
                tensor = torch.empty(full_shape)
                nn.init.kaiming_uniform_(tensor)
                return tensor
            elif self.init_type == 'zeros':
                return torch.zeros(full_shape)
            elif self.init_type == 'ones':
                return torch.ones(full_shape)
            elif self.init_type in ['randn', 'normal']:
                return torch.randn(full_shape)
            else:
                raise ValueError(f"Unknown lazy initializer: {self.init_type}")

        def __add__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: s.resolve(bs) + (o.resolve(bs) if isinstance(o, LazyInitializer) else o),
                shape=self.shape
            )
            
        def __sub__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: s.resolve(bs) - (o.resolve(bs) if isinstance(o, LazyInitializer) else o),
                shape=self.shape
            )
            
        def __mul__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: s.resolve(bs) * (o.resolve(bs) if isinstance(o, LazyInitializer) else o),
                shape=self.shape
            )
            
        def __truediv__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: s.resolve(bs) / (o.resolve(bs) if isinstance(o, LazyInitializer) else o),
                shape=self.shape
            )
            
        def __radd__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: (o.resolve(bs) if isinstance(o, LazyInitializer) else o) + s.resolve(bs),
                shape=self.shape
            )
            
        def __rsub__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: (o.resolve(bs) if isinstance(o, LazyInitializer) else o) - s.resolve(bs),
                shape=self.shape
            )

        def __rmul__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: (o.resolve(bs) if isinstance(o, LazyInitializer) else o) * s.resolve(bs),
                shape=self.shape
            )
            
        def __rtruediv__(self, other):
            return LazyInitializer(
                init_type=lambda bs, s=self, o=other: (o.resolve(bs) if isinstance(o, LazyInitializer) else o) / s.resolve(bs),
                shape=self.shape
            )

    def xavier(*shape): return LazyInitializer('xavier', shape)
    def kaiming(*shape): return LazyInitializer('kaiming', shape)
    def zeros(*shape): return LazyInitializer('zeros', shape)
    def ones(*shape): return LazyInitializer('ones', shape)
    def randn(*shape): return LazyInitializer('randn', shape)
    
    @dataclass
    class OptimizedWrapper:
        inner: Any
        inplace: bool = False
        
        @property
        def id(self):
            return getattr(self.inner, 'id', None)
            
    def optimized(inner, inplace=False):
        if hasattr(inner, 'metadata'):
            inner.metadata['optimized'] = True
            return inner
        return OptimizedWrapper(inner, inplace=inplace)

    from .dataframe import DataFrame



    def get_column(obj, name):
        """
        Fast Accessor for Transpiled Code.
        If obj is a Tensor, assumes it is the only column and returns it (ignoring name).
        If obj is Dict/DataFrame, uses getitem.
        """
        if hasattr(obj, 'ur_alias') and obj.ur_alias == name:
            return obj
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, dict):
            return obj[name]
        return obj[name]

    def read_csv(filepath, ctx=None):
        """
        Reads a CSV and automatically hashes string columns to int64, 
        preserving the dictionary mapping for reconstruction.
        """
        df_pd = pd.read_csv(filepath)
        data_arrays = []
        col_names = []
        col_types = []
        dictionaries = {}
        for col in df_pd.columns:
            col_names.append(col)
            series = df_pd[col]
            if pd.api.types.is_numeric_dtype(series):
                series = series.fillna(0)
                data_arrays.append(torch.tensor(series.values, dtype=torch.float32).unsqueeze(1))
                col_types.append(torch.float32)
            else:
                series = series.astype(str)
                hashes = []
                col_dict = {}
                for val in series:
                    h = xxhash.xxh3_64_intdigest(val)
                    if h >= 2 ** 63:
                        h -= 2 ** 64
                    col_dict[h] = val
                    hashes.append(h)
                dictionaries[col] = col_dict
                data_arrays.append(torch.tensor(hashes, dtype=torch.int64).unsqueeze(1))
                col_types.append(torch.int64)
        result = {}
        if ctx is None:
            raw_result = {}
            for i, col in enumerate(col_names):
                raw_result[col] = {'data': data_arrays[i], 'type': col_types[i], 'dictionary': dictionaries.get(col)}
            return raw_result
        for i, col in enumerate(col_names):
            t = data_arrays[i]
            df_node = DataFrame(ctx, cols=[col], types=[col_types[i]], shape=t.shape, init='from_data', source_id=f'data_{col}', db_name=col)
            df_node._data_tensor = t
            if col in dictionaries:
                df_node._dictionary = dictionaries[col]
            result[col] = df_node
        return result

    def from_pandas(df_pd, ctx=None):
        """
        Converts a Pandas DataFrame to a dictionary of pp.DataFrame nodes (one per column).
        """
        data_arrays = []
        col_names = []
        col_types = []
        dictionaries = {}
        for col in df_pd.columns:
            col_names.append(col)
            series = df_pd[col]
            if pd.api.types.is_numeric_dtype(series):
                series = series.fillna(0)
                data_arrays.append(torch.tensor(series.values, dtype=torch.float32).unsqueeze(1))
                col_types.append(torch.float32)
            else:
                series = series.astype(str)
                hashes = []
                col_dict = {}
                for val in series:
                    h = xxhash.xxh3_64_intdigest(val)
                    if h >= 2 ** 63:
                        h -= 2 ** 64
                    col_dict[h] = val
                    hashes.append(h)
                dictionaries[col] = col_dict
                data_arrays.append(torch.tensor(hashes, dtype=torch.int64).unsqueeze(1))
                col_types.append(torch.int64)
        result = {}
        if ctx is None:
            raw_result = {}
            for i, col in enumerate(col_names):
                raw_result[col] = {'data': data_arrays[i], 'type': col_types[i], 'dictionary': dictionaries.get(col)}
            return raw_result
        for i, col in enumerate(col_names):
            t = data_arrays[i]
            df_node = DataFrame(ctx, cols=[col], types=[col_types[i]], shape=t.shape, init='from_data', source_id=f'data_{col}', db_name=col)
            df_node._data_tensor = t
            if col in dictionaries:
                df_node._dictionary = dictionaries[col]
            result[col] = df_node
        return DataFrame(ctx=ctx, data=result, shape=df_pd.shape)

    def parameter(ctx, name: str, shape: tuple, dtype: str='float', init: str=None, init_df: Any=None, optimized: bool=True, inplace: bool=False, target: str=None) -> 'DataFrame':
        """
        Creates a learnable parameter node in the graph.
        """
        param_id = name
        if init_df is not None:
            param_id = ctx.new_uuid()
        pt_dtype = torch.float32
        if dtype == 'int' or dtype == 'long':
            pt_dtype = torch.int64
        if init is None:
            init = 'zeros' if len(shape) <= 1 else 'xavier'
        params = {'shape': shape, 'init': init, 'dtype': str(pt_dtype), 'optimized': optimized, 'inplace': inplace}
        if target is not None:
            params['target'] = target
        if init_df is not None:
            params['init'] = 'from_data'
            params['source_id'] = init_df if isinstance(init_df, str) else getattr(init_df, 'id', str(init_df))
        ctx.ops_log[param_id] = ps.IRNode(target_id=param_id, op_type='parameter', func_name='parameter', inputs=[], params=params)
        cols = [f'{name}_{i}' for i in range(shape[-1])] if len(shape) > 0 else [name]
        types = [pt_dtype] * len(cols)
        df = DataFrame(ctx=ctx, cols=cols, types=types, id=param_id, db_name=None, prev_ops=ctx.ops_log[param_id], shape=shape)
        if hasattr(ctx, 'exec_locals'):
            ctx.exec_locals[param_id] = df
        return df

    def concat(objs: list[Union[DataFrame, ps.DF]], axis: int=0) -> DataFrame:
        if not objs:
            raise ValueError('Need at least one object to concat')
        ctx = objs[0].ctx
        _new_id = ctx.get_next_id()
        inputs = []
        for obj in objs:
            obj.mk_node(_new_id)
            inputs.append(obj.id)
        if axis == 1:
            new_cols = []
            new_types = []
            for obj in objs:
                new_cols.extend(obj.cols)
                new_types.extend(obj.types)
        else:
            new_cols = objs[0].cols
            new_types = objs[0].types
        return DataFrame(ctx=ctx, cols=new_cols, types=new_types, db_name=objs[0].db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='concat', func_name='torch.cat', inputs=inputs, params={'axis': axis}), id=_new_id)

    def from_pandas(df: pd.DataFrame, ctx: ps.CTX=None, string_strategy: str='ordinals', db_name: str=None, source_ids: dict=None, optimized: bool=False) -> DataFrame:
        """
        Convert a Pandas DataFrame to a Pytorch-Pandas (SSA) DataFrame.
        Encodes string columns based on the chosen strategy.
        """
        if isinstance(df, DataFrame):
            return df
        if ctx is None:
            ctx = ps.CTX()
        if source_ids is None:
            source_ids = {}
        new_cols = []
        new_types = []
        metadata = {'string_mappings': {}, 'one_hot_groups': {}, 'embeddings_needed': [], 'source_ids': {}, 'original_dtypes': {}}
        tensor_cols = []
        for col in df.columns:
            s = df[col]
            if s.dtype == 'object' or pd.api.types.is_string_dtype(s.dtype) or isinstance(s.dtype, pd.CategoricalDtype):
                if string_strategy in ['ordinals', 'embeddings']:
                    if isinstance(s.dtype, pd.CategoricalDtype):
                        cat = s
                    else:
                        sorted_cats = sorted(s.dropna().unique().tolist())
                        cat = pd.Series(pd.Categorical(s, categories=sorted_cats, ordered=True))
                    
                    cat_accessor = cat.cat if hasattr(cat, 'cat') else cat
                    metadata['string_mappings'][col] = list(cat_accessor.categories)
                    metadata['original_dtypes'][col] = 'string'
                    metadata['source_ids'][col] = source_ids.get(col, str(uuid.uuid4()))
                    if string_strategy == 'embeddings':
                        metadata['embeddings_needed'].append(col)
                    new_cols.append(col)
                    new_types.append(torch.int64 if string_strategy == 'embeddings' else torch.float32)
                    # Shift categorical codes by +1 so NaN (-1) becomes 0 (NULL) and valid strings start at 1
                    tensor_cols.append(torch.tensor(cat_accessor.codes.values + 1, dtype=torch.int64 if string_strategy == 'embeddings' else torch.float32).unsqueeze(1))
                elif string_strategy == 'one_hot':
                    dummies = pd.get_dummies(s, prefix=col)
                    metadata['one_hot_groups'][col] = list(dummies.columns)
                    for d_col in dummies.columns:
                        new_cols.append(d_col)
                        new_types.append(torch.float32)
                        tensor_cols.append(torch.tensor(dummies[d_col].values, dtype=torch.float32).unsqueeze(1))
            elif pd.api.types.is_datetime64_any_dtype(s.dtype):
                vals = s.astype('int64') // 10 ** 9
                new_cols.append(col)
                new_types.append(torch.float32)
                tensor_cols.append(torch.tensor(vals.values, dtype=torch.float32).unsqueeze(1))
            elif pd.api.types.is_integer_dtype(s.dtype):
                new_cols.append(col)
                new_types.append(torch.int64)
                tensor_cols.append(torch.tensor(s.values, dtype=torch.int64).unsqueeze(1))
            else:
                new_cols.append(col)
                new_types.append(torch.float32)
                tensor_cols.append(torch.tensor(s.values, dtype=torch.float32).unsqueeze(1))
        if tensor_cols:
            full_tensor = torch.cat(tensor_cols, dim=1)
        else:
            full_tensor = torch.empty((0, 0))

        # Scaling Statistics Pass: compute mu and sigma for continuous float features
        float_indices = []
        col_means = []
        col_stds = []
        for idx, (c_name, c_type) in enumerate(zip(new_cols, new_types)):
            if c_type == torch.float32 and c_name not in metadata.get('string_mappings', {}) and c_name not in metadata.get('one_hot_groups', {}):
                t_col = tensor_cols[idx]
                if t_col.numel() > 1:
                    m = float(t_col.mean().item())
                    s = float(t_col.std().item())
                    if s < 1e-7:
                        s = 1.0
                else:
                    m = 0.0
                    s = 1.0
                float_indices.append(idx)
                col_means.append(m)
                col_stds.append(s)

        if float_indices:
            metadata['scaling_stats'] = {
                'float_indices': float_indices,
                'col_means': col_means,
                'col_stds': col_stds,
                'num_cols': len(new_cols)
            }

        ret = DataFrame(ctx=ctx, cols=new_cols, types=new_types, metadata=metadata, db_name=db_name, shape=full_tensor.shape)
        ret._data_tensor = full_tensor
        node = ps.IRNode(target_id=ret.id, op_type='external_tensor', func_name='external', inputs=[], params={'source_obj': ret.id, 'optimized': optimized, 'inplace': True, 'db_name': db_name if db_name else None, 'scaling_stats': metadata.get('scaling_stats')})
        ctx.ops_log[ret.id] = node
        ret.prev_ops = node
        if db_name:
            if hasattr(ctx, 'core'):
                ctx.core.add_input(ret.id, name=db_name, shape=full_tensor.shape, dtype=full_tensor.dtype)
            else:
                ctx.add_input(ret.id, name=db_name, shape=full_tensor.shape, dtype=full_tensor.dtype)
        ctx.exec_locals[ret.id] = full_tensor
        return ret

    def read_csv(path: str, ctx: ps.CTX=None, string_strategy: str='ordinals', **kwargs) -> DataFrame:
        df = pd.read_csv(path, **kwargs)
        return from_pandas(df, ctx=ctx, string_strategy=string_strategy)

    def concat(objs, axis=0, **kwargs):
        """
        Concatenate DataFrames or Tensors along an axis.
        Manually constructs IRNode to preserve order and handle mix of DFs/Tensors.
        """
        dfs = [x for x in objs if isinstance(x, ps.DF)]
        if not dfs:
            return torch.cat(objs, dim=axis if axis is not None else 0)
        ctx = dfs[0].ctx
        _new_id = ctx.get_next_id()
        inputs_ids = []
        for x in objs:
            if isinstance(x, ps.DF):
                x.mk_node(_new_id)
                inputs_ids.append(x.id)
            else:
                inputs_ids.append(x)
        params = {'axis': axis}
        params.update(kwargs)
        new_cols = []
        new_types = []
        if axis == 1:
            for i, x in enumerate(objs):
                if isinstance(x, ps.DF) and x.cols:
                    new_cols.extend(x.cols)
                    if x.types:
                        new_types.extend(x.types)
                    else:
                        new_types.extend([torch.float32] * len(x.cols))
                else:
                    new_cols.append(f'col_{i}')
                    new_types.append(torch.float32)
        elif dfs and dfs[0].cols:
            new_cols = dfs[0].cols
            new_types = dfs[0].types
        else:
            new_cols = [f'{_new_id}_c0']
            new_types = [torch.float32]
        return DataFrame(ctx=ctx, cols=new_cols, types=new_types, db_name='concat', prev_ops=ps.IRNode(target_id=_new_id, op_type='concat', func_name='cat', inputs=inputs_ids, params=params), id=_new_id)

    def merge_tensors(left, right, l_key, r_key, how='inner'):
        """
        Differentiable Merge for Tensors.
        Assumes keys are 1D (or can be flattened). Values (left/right) are broadcastable.
        Indices are computed using sort/searchsorted (non-differentiable step).
        Values are gathered using index_select (differentiable step).
        
        Args:
            left: (N, D1) tensor
            right: (M, D2) tensor
            l_key: (N, 1) or (N,) tensor of keys
            r_key: (M, 1) or (M,) tensor of keys
            how: 'inner' or 'left'
        """
        if l_key.ndim == 1:
            l_key = l_key.unsqueeze(1)
        if r_key.ndim == 1:
            r_key = r_key.unsqueeze(1)
            
        if how == 'cross' or l_key.shape[1] == 0 or r_key.shape[1] == 0:
            N = left.shape[0] if left.ndim > 0 else 1
            M = right.shape[0] if right.ndim > 0 else 1
            D1 = left.shape[1] if left.ndim > 1 else 1
            D2 = right.shape[1] if right.ndim > 1 else 1
            
            # Reshape left and right to be 2D if they aren't already
            l_2d = left if left.ndim == 2 else left.view(N, D1)
            r_2d = right if right.ndim == 2 else right.view(M, D2)
            
            if how == 'cross':
                left_exp = l_2d.unsqueeze(1).expand(N, M, D1).reshape(N*M, D1)
                right_exp = r_2d.unsqueeze(0).expand(N, M, D2).reshape(N*M, D2)
                return torch.cat([left_exp, right_exp], dim=1)

            # Positional / row-wise alignment when batch sizes match
            if N == M and N > 1:
                return torch.cat([l_2d, r_2d], dim=1)
            elif M == 1 and N > 1:
                return torch.cat([l_2d, r_2d.expand(N, D2)], dim=1)
            elif N == 1 and M > 1:
                return torch.cat([l_2d.expand(M, D1), r_2d], dim=1)
            else:
                left_exp = l_2d.unsqueeze(1).expand(N, M, D1).reshape(N*M, D1)
                right_exp = r_2d.unsqueeze(0).expand(N, M, D2).reshape(N*M, D2)
                return torch.cat([left_exp, right_exp], dim=1)
            
        if l_key.shape[1] > 1:
            base = 100003.0
            lk = torch.zeros(l_key.shape[0], dtype=torch.float64, device=l_key.device)
            rk = torch.zeros(r_key.shape[0], dtype=torch.float64, device=r_key.device)
            for i in range(l_key.shape[1]):
                lk = lk * base + l_key[:, i].to(torch.float64)
                rk = rk * base + r_key[:, i].to(torch.float64)
        else:
            lk = l_key.view(-1)
            rk = r_key.view(-1)
        sort_idx = torch.argsort(rk)
        rk_sorted = rk[sort_idx]
        idx = torch.searchsorted(rk_sorted, lk)
        idx_clamped = idx.clamp(0, len(rk) - 1)
        matched = rk_sorted[idx_clamped] == lk
        right_indices = sort_idx[idx_clamped]
        if how == 'inner':
            mask = matched
            l_out = left[mask]
            valid_r_indices = right_indices[mask]
            r_out = right[valid_r_indices]
            return torch.cat([l_out, r_out], dim=1)
        elif how == 'left':
            r_out_proposed = right[right_indices]
            mask = matched.unsqueeze(1).type_as(right)
            r_out = r_out_proposed * mask
            return torch.cat([left, r_out], dim=1)
        elif how == 'right':
            sort_idx_l = torch.argsort(lk)
            lk_sorted = lk[sort_idx_l]
            idx = torch.searchsorted(lk_sorted, rk)
            idx_clamped = idx.clamp(0, len(lk) - 1)
            matched = lk_sorted[idx_clamped] == rk
            left_indices = sort_idx_l[idx_clamped]
            l_out_proposed = left[left_indices]
            mask = matched.unsqueeze(1).type_as(left)
            l_out = l_out_proposed * mask
            return torch.cat([l_out, right], dim=1)
        elif how == 'outer':
            r_out_proposed = right[right_indices]
            mask_l = matched.unsqueeze(1).type_as(right)
            r_out_l = r_out_proposed * mask_l
            part_a = torch.cat([left, r_out_l], dim=1)
            sort_idx_l = torch.argsort(lk)
            lk_sorted = lk[sort_idx_l]
            idx_r_in_l = torch.searchsorted(lk_sorted, rk)
            idx_r_in_l_clamped = idx_r_in_l.clamp(0, len(lk) - 1)
            matched_r = lk_sorted[idx_r_in_l_clamped] == rk
            mask_anti_r = ~matched_r
            if mask_anti_r.sum() == 0:
                return part_a
            r_part_b = right[mask_anti_r]
            l_part_b = torch.zeros((r_part_b.shape[0], left.shape[1]), device=left.device, dtype=left.dtype)
            if left.is_floating_point():
                l_part_b[:] = float('nan')
            part_b = torch.cat([l_part_b, r_part_b], dim=1)
            return torch.cat([part_a, part_b], dim=0)
        elif how == 'left_anti':
            return left[~matched]
        else:
            raise NotImplementedError(f"Merge mode '{how}' not implemented yet.")
            
    class ModuleNode:
        def __init__(self, ctx, name, module_cls, *args, **kwargs):
            self.ctx = ctx
            self.name = name
            self.module_cls = module_cls
            self.args = args
            self.kwargs = kwargs
            self.optimized = kwargs.pop('optimized', False)
            self.inplace = kwargs.pop('inplace', False)
            self.init_df = kwargs.pop('init_df', None)

        def __call__(self, *args, **kwargs):
            if not args:
                raise ValueError(f"Module {self.name} called without arguments")
            
            input_df = args[0]
            if not isinstance(input_df, DataFrame):
                raise ValueError(f"Module {self.name} expected DataFrame input, got {type(input_df)}")
                
            cls_lower = self.module_cls.lower()
            if cls_lower in ['linear', 'embedding']:
                op_type = cls_lower
            elif cls_lower in ['monotonictensor', 'monotonic_tensor', 'monotonic']:
                op_type = 'monotonic_tensor'
            else:
                op_type = 'external_module'
            
            params = self.kwargs.copy()
            params['args'] = self.args
            params['optimized'] = self.optimized
            params['inplace'] = self.inplace
            params['module_cls'] = self.module_cls
            if self.init_df:
                params['source_obj'] = self.init_df
                
            if op_type in ['linear', 'monotonic_tensor']:
                if len(self.args) > 0: params['in_features'] = self.args[0]
                if len(self.args) > 1: params['out_features'] = self.args[1]
                
            out_features = params.get('out_features', 1)
            cols = [f"{self.name}_out_{i}" for i in range(out_features)]
            
            import torch
            res = DataFrame(ctx=self.ctx, cols=cols, types=[torch.float32 for _ in cols])
            from ursina_torch.ssa.ir import IRNode
            res.prev_ops = IRNode(
                target_id=res.id,
                op_type=op_type,
                func_name=self.name,
                inputs=[input_df.id],
                params=params
            )
            self.ctx.ops_log[res.id] = res.prev_ops
            return res

    def module(ctx, name, module_cls, *args, **kwargs):
        return ModuleNode(ctx, name, module_cls, *args, **kwargs)
finally:
    system.watchdog.stop()
    system.exit_sandbox()