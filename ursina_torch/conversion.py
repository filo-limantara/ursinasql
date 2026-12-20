# HMAC-SHA256: 259b794a10ed5d281e91c7560144c7650850bf26b883aab5d09da2dba4bed6ad
from __future__ import annotations
import os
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
    import sys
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

            def __init__(self, name, alias=None):
                self._name = name
                self._alias = alias
                self._mod = None

            def _load(self):
                if not self._mod:
                    self._mod = sys.modules.get(self._name) or importlib.import_module(self._name)
                    if self._alias:
                        globals()[self._alias] = self._mod
                return self._mod

            def __getattr__(self, item):
                return getattr(self._load(), item)
        torch = sys.modules.get('torch') or LazyProxy('torch', 'torch')
        nn = sys.modules.get('torch.nn') or LazyProxy('torch.nn', 'nn')
        pd = LazyProxy('pandas', 'pd')
        np = LazyProxy('numpy', 'np')
        xxhash = LazyProxy('xxhash', 'xxhash')
        ps = LazyProxy('ursina_torch.ssa', 'ps')
    from typing import Union, List, Optional, Any
    from dataclasses import dataclass, field
    from .training import *
    torch = sys.modules.get('torch') or LazyProxy('torch', 'torch')
    nn = sys.modules.get('torch.nn') or LazyProxy('torch.nn', 'nn')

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
                    h = xxhash.xxh3_64_intdigest(val.encode('utf-8'))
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
                    h = xxhash.xxh3_64_intdigest(val.encode('utf-8'))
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
        # Support scaler-agnostic physical initialization:
        #   Optimized Tensor(1, init=SCALE_VAL(customers.x_rev, 10000.0)) rev_c
        #   Optimized Tensor(1, init=SCALE_SPREAD(customers.x_rev, 2500.0)) rev_sigma
        _init_ir = getattr(init, 'prev_ops', None)
        if _init_ir is not None and getattr(_init_ir, 'op_type', None) == 'scale_transform':
            if _init_ir.params.get('has_sym_val', False):
                raise ValueError(
                    f"Parameter '{name}' init={_init_ir.params.get('mode', '').upper()}(...) requires a numeric literal value."
                )
            params['init'] = 'scale_transform'
            params['init_scale_col_id'] = _init_ir.inputs[0] if _init_ir.inputs else None
            params['init_scale_mode'] = _init_ir.params.get('mode')
            params['init_scale_col_name'] = _init_ir.params.get('col_name', '')
            params['init_scale_val'] = _init_ir.params.get('literal_val', 0.0)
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
        new_col_widths = {}
        out_rows = None
        if axis == 1:
            for i, x in enumerate(objs):
                if isinstance(x, ps.DF) and x.cols:
                    x_cw = getattr(x, '_col_widths', None) or {}
                    x_sh = getattr(x, 'shape', None)
                    if len(x.cols) == 1 and x.cols[0] not in x_cw and x_sh and len(x_sh) >= 2 and x_sh[1] is not None:
                        x_cw = {x.cols[0]: int(x_sh[1])}
                    if out_rows is None and x_sh and len(x_sh) >= 1 and isinstance(x_sh[0], int) and x_sh[0] > 1:
                        out_rows = x_sh[0]
                    for c in x.cols:
                        new_cols.append(c)
                        new_types.append(x.types[x.cols.index(c)] if x.types and len(x.types) == len(x.cols) else (x.types[0] if x.types else torch.float32))
                        new_col_widths[c] = int(x_cw.get(c, 1))
                else:
                    c_name = f'col_{i}'
                    new_cols.append(c_name)
                    new_types.append(torch.float32)
                    sh = getattr(x, 'shape', None)
                    new_col_widths[c_name] = int(sh[-1]) if (sh is not None and len(sh) >= 2 and sh[-1] is not None) else 1
        elif dfs and dfs[0].cols:
            new_cols = dfs[0].cols
            new_types = dfs[0].types
            if getattr(dfs[0], '_col_widths', None):
                new_col_widths = dfs[0]._col_widths.copy()
        else:
            new_cols = [f'{_new_id}_c0']
            new_types = [torch.float32]
        out_shape = (out_rows, sum(new_col_widths.get(c, 1) for c in new_cols)) if (axis == 1 and out_rows is not None) else None
        res = DataFrame(ctx=ctx, cols=new_cols, types=new_types, db_name='concat', prev_ops=ps.IRNode(target_id=_new_id, op_type='concat', func_name='cat', inputs=inputs_ids, params=params), id=_new_id, shape=out_shape)
        if new_col_widths:
            res._col_widths = new_col_widths
        return res

    def _encode_merge_keys(l_key, r_key):
        if l_key.ndim == 1:
            l_key = l_key.unsqueeze(1)
        if r_key.ndim == 1:
            r_key = r_key.unsqueeze(1)
        if l_key.shape[1] == 0 or r_key.shape[1] == 0:
            return None, None
        if l_key.shape[1] > 1:
            base = 100003.0
            lk = torch.zeros(l_key.shape[0], dtype=torch.float64, device=l_key.device)
            rk = torch.zeros(r_key.shape[0], dtype=torch.float64, device=r_key.device)
            for i in range(l_key.shape[1]):
                lk = lk * base + l_key[:, i].to(torch.float64)
                rk = rk * base + r_key[:, i].to(torch.float64)
            return lk, rk
        return l_key.reshape(-1), r_key.reshape(-1)

    def _match_sorted_keys(query_1d, ref_1d):
        sort_idx = torch.argsort(ref_1d)
        ref_sorted = ref_1d[sort_idx].contiguous()
        q_contig = query_1d.contiguous()
        idx = torch.searchsorted(ref_sorted, q_contig)
        idx_clamped = idx.clamp(0, len(ref_1d) - 1)
        matched = ref_sorted[idx_clamped] == q_contig
        ref_indices = sort_idx[idx_clamped]
        return matched, ref_indices

    def compute_static_merge_indices(l_key, r_key, how='inner'):
        """Precomputes static gather indices/masks for relational joins to eliminate TorchDynamo nonzero/unique graph breaks."""
        if how in ('cross', 'outer', 'anti_outer'):
            return None, None
        with torch.no_grad():
            lk, rk = _encode_merge_keys(l_key, r_key)
            if lk is None or rk is None or lk.numel() == 0 or rk.numel() == 0:
                return None, None
            if how == 'inner':
                matched, right_indices = _match_sorted_keys(lk, rk)
                l_idx = torch.nonzero(matched, as_tuple=True)[0].long()
                r_idx = right_indices[l_idx].long()
                return l_idx, r_idx
            if how == 'left':
                matched, right_indices = _match_sorted_keys(lk, rk)
                return right_indices.long(), matched
            if how == 'right':
                matched, left_indices = _match_sorted_keys(rk, lk)
                return left_indices.long(), matched
            if how == 'left_anti':
                matched, _ = _match_sorted_keys(lk, rk)
                return torch.nonzero(~matched, as_tuple=True)[0].long(), None
            return None, None

    def apply_static_merge(left, right, idx_a, idx_b=None, how='inner'):
        """Applies precomputed join gather indices with fixed static shapes (TorchDynamo/Inductor safe)."""
        if how == 'inner':
            l_out = torch.index_select(left, 0, idx_a)
            r_out = torch.index_select(right, 0, idx_b)
            return torch.cat([l_out, r_out], dim=1)
        if how == 'left':
            r_out_proposed = torch.index_select(right, 0, idx_a)
            if not (left.requires_grad or right.requires_grad) and right.is_floating_point():
                r_out = torch.where(idx_b.unsqueeze(1).bool(), r_out_proposed, torch.full_like(r_out_proposed, float('nan')))
            else:
                r_out = r_out_proposed * idx_b.unsqueeze(1).type_as(right)
            return torch.cat([left, r_out], dim=1)
        if how == 'right':
            l_out_proposed = torch.index_select(left, 0, idx_a)
            if not (left.requires_grad or right.requires_grad) and left.is_floating_point():
                l_out = torch.where(idx_b.unsqueeze(1).bool(), l_out_proposed, torch.full_like(l_out_proposed, float('nan')))
            else:
                l_out = l_out_proposed * idx_b.unsqueeze(1).type_as(left)
            return torch.cat([l_out, right], dim=1)
        if how == 'left_anti':
            return torch.index_select(left, 0, idx_a)
        raise NotImplementedError(f"Static merge mode '{how}' not supported.")

    def _encode_single_groupby_key(k: torch.Tensor):
        """Encode a 1D grouping key into sorted compact group IDs (0..G-1) and group count G."""
        k_1d = k.detach().reshape(-1)
        n = int(k_1d.numel())
        if n == 0:
            return torch.empty(0, dtype=torch.long, device=k_1d.device), 0

        is_int_like = k_1d.dtype in (
            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool
        )
        if not is_int_like and k_1d.is_floating_point():
            with torch.no_grad():
                if torch.isfinite(k_1d).all() and torch.equal(k_1d, torch.trunc(k_1d)):
                    max_exact = 16777216.0 if k_1d.dtype in (torch.float32, torch.float16, torch.bfloat16) else 9007199254740992.0
                    if float(k_1d.abs().max().item()) < max_exact:
                        is_int_like = True

        if is_int_like:
            k_int = k_1d.long()
            k_min = int(k_int.min().item())
            k_max = int(k_int.max().item())
            span = k_max - k_min + 1
            if span <= max(262144, 4 * n):
                shifted = k_int - k_min
                present = torch.zeros(span, dtype=torch.bool, device=k_int.device)
                present.index_fill_(0, shifted, True)
                if bool(present.all().item()):
                    return shifted, span
                lookup = torch.cumsum(present.long(), dim=0) - 1
                inv = lookup[shifted]
                return inv, int(lookup[-1].item()) + 1

        if k_1d.dtype == torch.int64 and k_1d.device.type == 'cpu':
            codes, uniques = pd.factorize(k_1d.contiguous().numpy(), sort=True)
            inv = torch.from_numpy(np.asarray(codes, dtype=np.int64))
            return inv, int(len(uniques))

        u, inv = torch.unique(k_1d, return_inverse=True)
        return inv.long(), int(u.numel())

    def compute_static_groupby_topology(keys):
        """Precomputes static GROUP BY inverse indices and group count using fast integer/dictionary paths."""
        if not keys:
            return None, 0
        with torch.no_grad():
            flat_keys = [k.reshape(-1) if k.ndim > 1 else k for k in keys]
            if len(flat_keys) == 1:
                return _encode_single_groupby_key(flat_keys[0])
            encoded = [_encode_single_groupby_key(k) for k in flat_keys]
            if encoded[0][0].numel() == 0:
                return encoded[0][0], 0
            prod = 1
            can_pack = True
            for _, n_g in encoded:
                stride = max(1, int(n_g))
                if prod > (1 << 62) // stride:
                    can_pack = False
                    break
                prod *= stride
            if can_pack:
                combined = encoded[0][0].clone()
                for inv_i, n_i in encoded[1:]:
                    combined = combined * max(1, int(n_i)) + inv_i
                return _encode_single_groupby_key(combined)
            stacked_keys = torch.stack([inv_i for inv_i, _ in encoded], dim=1)
            u_groups, inverse_indices = torch.unique(stacked_keys, dim=0, return_inverse=True)
            return inverse_indices.long(), int(u_groups.shape[0])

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
        lk, rk = _encode_merge_keys(l_key, r_key)
        if how == 'cross' or lk is None or rk is None:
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

        if how == 'inner':
            matched, right_indices = _match_sorted_keys(lk, rk)
            mask = matched
            l_out = left[mask]
            valid_r_indices = right_indices[mask]
            r_out = right[valid_r_indices]
            return torch.cat([l_out, r_out], dim=1)
        elif how == 'left':
            matched, right_indices = _match_sorted_keys(lk, rk)
            r_out_proposed = right[right_indices]
            if not (left.requires_grad or right.requires_grad) and right.is_floating_point():
                r_out = torch.where(matched.unsqueeze(1).bool(), r_out_proposed, torch.full_like(r_out_proposed, float('nan')))
            else:
                mask = matched.unsqueeze(1).type_as(right)
                r_out = r_out_proposed * mask
            return torch.cat([left, r_out], dim=1)
        elif how == 'right':
            matched, left_indices = _match_sorted_keys(rk, lk)
            l_out_proposed = left[left_indices]
            if not (left.requires_grad or right.requires_grad) and left.is_floating_point():
                l_out = torch.where(matched.unsqueeze(1).bool(), l_out_proposed, torch.full_like(l_out_proposed, float('nan')))
            else:
                mask = matched.unsqueeze(1).type_as(left)
                l_out = l_out_proposed * mask
            return torch.cat([l_out, right], dim=1)
        elif how == 'outer':
            matched, right_indices = _match_sorted_keys(lk, rk)
            r_out_proposed = right[right_indices]
            if not (left.requires_grad or right.requires_grad) and right.is_floating_point():
                r_out_l = torch.where(matched.unsqueeze(1).bool(), r_out_proposed, torch.full_like(r_out_proposed, float('nan')))
            else:
                mask_l = matched.unsqueeze(1).type_as(right)
                r_out_l = r_out_proposed * mask_l
            part_a = torch.cat([left, r_out_l], dim=1)
            matched_r, _ = _match_sorted_keys(rk, lk)
            mask_anti_r = ~matched_r
            if mask_anti_r.sum() == 0:
                return part_a
            r_part_b = right[mask_anti_r]
            l_part_b = torch.zeros((r_part_b.shape[0], left.shape[1]), device=left.device, dtype=left.dtype)
            if left.is_floating_point():
                l_part_b[:] = float('nan')
            part_b = torch.cat([l_part_b, r_part_b], dim=1)
            return torch.cat([part_a, part_b], dim=0)
        elif how == 'anti_outer':
            matched_l, _ = _match_sorted_keys(lk, rk)
            matched_r, _ = _match_sorted_keys(rk, lk)
            l_unmatched = left[~matched_l]
            r_fill = torch.zeros((l_unmatched.shape[0], right.shape[1]), device=left.device, dtype=right.dtype)
            if right.is_floating_point():
                r_fill[:] = float('nan')
            part_a = torch.cat([l_unmatched, r_fill], dim=1)

            r_unmatched = right[~matched_r]
            l_fill = torch.zeros((r_unmatched.shape[0], left.shape[1]), device=right.device, dtype=left.dtype)
            if left.is_floating_point():
                l_fill[:] = float('nan')
            part_b = torch.cat([l_fill, r_unmatched], dim=1)
            return torch.cat([part_a, part_b], dim=0)
        elif how == 'left_anti':
            matched, _ = _match_sorted_keys(lk, rk)
            return left[~matched]
        else:
            raise NotImplementedError(f"Merge mode '{how}' not implemented yet.")

    def soft_merge_tensors(
        left,
        right,
        scores_or_lkeys,
        rkeys=None,
        metric: str = 'precomputed',
        norm: str = 'entmax15',
        alpha=None,
        is_theta: bool = True,
        dim: int = -1,
        blend_indices=None,
        n_iter: int = 20,
        scale_by_dk: bool = False,
        expose_score: bool = False,
        blend_right: bool = True,
    ):
        """
        Differentiable Soft-JOIN / Quadratic Attention execution kernel:
        1. Computes pairwise (N, M) affinity scores from `metric` (optionally scaled by 1/sqrt(d_k)).
        2. Normalizes scores along `dim` via sparse simplex (1.5-entmax / ElasticEntmax) or softmax.
        3. Contracts normalized weights (N, M) with selected right features (if blend_right) and/or exposes W as __score__ (if expose_score).
        """
        import torch.nn.functional as F
        from ursina_torch.normalizers import apply_normalizer

        left_2d = left if left.ndim > 1 else left.view(-1, 1)
        right_2d = right if right.ndim > 1 else right.view(-1, 1)
        if blend_indices is not None:
            r_vals = right_2d[:, blend_indices]
        else:
            r_vals = right_2d
        target_dtype = left_2d.dtype if left_2d.is_floating_point() else torch.float32
        r_vals = r_vals.to(dtype=target_dtype)
        left_out = left_2d.to(dtype=target_dtype)

        N = left_2d.shape[0]
        M = right_2d.shape[0]
        if N == 0 or M == 0:
            parts = [left_out]
            if blend_right:
                parts.append(torch.zeros((N, r_vals.shape[1]), device=left_2d.device, dtype=target_dtype))
            if expose_score:
                parts.append(torch.zeros((N, M), device=left_2d.device, dtype=target_dtype))
            return torch.cat(parts, dim=1) if len(parts) > 1 else left_out

        if metric == 'precomputed':
            S = scores_or_lkeys
            if S.ndim == 1:
                S = S.view(N, -1)
        else:
            if rkeys is None:
                raise ValueError(f"soft_merge_tensors with metric='{metric}' requires non-None rkeys.")
            lk = (scores_or_lkeys if scores_or_lkeys.ndim > 1 else scores_or_lkeys.view(-1, 1)).to(dtype=target_dtype)
            rk = (rkeys if rkeys.ndim > 1 else rkeys.view(-1, 1)).to(dtype=target_dtype)
            if lk.shape[1] != rk.shape[1]:
                raise ValueError(f"SOFT JOIN key width mismatch: left has {lk.shape[1]} dims, right has {rk.shape[1]} dims.")
            d_scale = max(1.0, float(lk.shape[1]) ** 0.5) if scale_by_dk else 1.0
            if metric == 'neg_l2_sq':
                l_sq = (lk * lk).sum(dim=-1, keepdim=True)
                r_sq = (rk * rk).sum(dim=-1, keepdim=True).t()
                dist_sq = (l_sq + r_sq - 2.0 * torch.matmul(lk, rk.t())).clamp(min=0.0)
                S = -dist_sq / d_scale
            elif metric == 'neg_l2':
                l_sq = (lk * lk).sum(dim=-1, keepdim=True)
                r_sq = (rk * rk).sum(dim=-1, keepdim=True).t()
                dist_sq = (l_sq + r_sq - 2.0 * torch.matmul(lk, rk.t())).clamp(min=0.0)
                S = -torch.sqrt(dist_sq + 1e-12)
            elif metric == 'dot':
                S = torch.matmul(lk, rk.t()) / d_scale
            elif metric == 'dot_raw':
                S = torch.matmul(lk, rk.t())
            elif metric == 'cosine':
                S = torch.matmul(F.normalize(lk, dim=-1), F.normalize(rk, dim=-1).t())
            else:
                raise ValueError(f"Unknown SOFT JOIN metric '{metric}'.")

        if norm is None:
            W = S
        else:
            W = apply_normalizer(S, norm_type=norm, alpha=alpha, is_theta=is_theta, dim=dim, n_iter=n_iter)

        parts = [left_out]
        if blend_right:
            parts.append(torch.matmul(W, r_vals))
        if expose_score:
            parts.append(W)
        return torch.cat(parts, dim=1) if len(parts) > 1 else left_out

    @staticmethod
    def soft_if_tensors(gate_or_margin, true_val, false_val=0.0, is_margin: bool = False, tau: float = 1.0):
        if not torch.is_tensor(gate_or_margin):
            ref_t = true_val if torch.is_tensor(true_val) else (false_val if torch.is_tensor(false_val) else None)
            ref_dev = ref_t.device if ref_t is not None else torch.device('cpu')
            ref_dt = ref_t.dtype if (ref_t is not None and ref_t.is_floating_point()) else torch.float32
            g = torch.as_tensor(gate_or_margin, dtype=ref_dt, device=ref_dev)
        else:
            g = gate_or_margin if gate_or_margin.is_floating_point() else gate_or_margin.float()
        if is_margin:
            g = torch.sigmoid(g / max(float(tau), 1e-6))

        t = true_val if torch.is_tensor(true_val) else torch.as_tensor(true_val, dtype=g.dtype, device=g.device)
        f = false_val if torch.is_tensor(false_val) else torch.as_tensor(false_val, dtype=g.dtype, device=g.device)
        if not t.is_floating_point():
            t = t.to(g.dtype)
        if not f.is_floating_point():
            f = f.to(g.dtype)

        if max(g.ndim, t.ndim, f.ndim) >= 2:
            max_rows = max(
                (x.shape[0] if x.ndim >= 2 else 1) for x in (g, t, f)
            )
            if g.ndim == 1:
                g = g.unsqueeze(-1)
            if t.ndim == 1 and (t.shape[0] == g.shape[0] or t.shape[0] == max_rows or (max_rows == 1 and g.ndim >= 2)):
                t = t.unsqueeze(-1)
            if f.ndim == 1 and (f.shape[0] == g.shape[0] or f.shape[0] == max_rows or (max_rows == 1 and g.ndim >= 2)):
                f = f.unsqueeze(-1)
        return g * t + (1.0 - g) * f

    @staticmethod
    def soft_case_tensors(cond_scores, branch_values, norm: str = 'entmax15', alpha=None, is_theta: bool = True, n_iter: int = 20):
        if not cond_scores or len(cond_scores) != len(branch_values):
            raise ValueError("soft_case_tensors requires non-empty cond_scores and branch_values of equal length")
        from ursina_torch.normalizers import apply_normalizer

        ref_t = None
        for item in list(cond_scores) + list(branch_values):
            if torch.is_tensor(item):
                ref_t = item
                break
        dev = ref_t.device if ref_t is not None else torch.device('cpu')
        dt = ref_t.dtype if (ref_t is not None and ref_t.is_floating_point()) else torch.float32

        n_rows = 1
        n_cols = 1
        for item in cond_scores:
            if torch.is_tensor(item) and item.ndim >= 1 and item.shape[0] > n_rows:
                n_rows = item.shape[0]
        for item in branch_values:
            if torch.is_tensor(item):
                if item.ndim >= 1 and item.shape[0] > n_rows:
                    n_rows = item.shape[0]
                if item.ndim >= 2 and item.shape[1] > n_cols:
                    n_cols = item.shape[1]

        score_cols = []
        for s in cond_scores:
            st = s if torch.is_tensor(s) else torch.as_tensor(s, dtype=dt, device=dev)
            if not st.is_floating_point():
                st = st.to(dt)
            if st.ndim == 0:
                st = st.unsqueeze(0).expand(n_rows)
            elif st.ndim == 1:
                if st.shape[0] == 1 and n_rows > 1:
                    st = st.expand(n_rows)
            elif st.ndim == 2:
                st = st.squeeze(1) if st.shape[1] == 1 else st.mean(dim=1)
                if st.shape[0] == 1 and n_rows > 1:
                    st = st.expand(n_rows)
            else:
                st = st.reshape(st.shape[0], -1).mean(dim=1)
                if st.shape[0] == 1 and n_rows > 1:
                    st = st.expand(n_rows)
            score_cols.append(st)
        logits = torch.stack(score_cols, dim=-1)

        alpha_t = alpha
        if alpha_t is not None and not torch.is_tensor(alpha_t):
            alpha_t = torch.as_tensor(alpha_t, dtype=dt, device=dev)
        weights = apply_normalizer(
            logits,
            norm_type=norm,
            alpha=alpha_t,
            is_theta=is_theta,
            dim=-1,
            n_iter=n_iter,
        )

        val_cols = []
        for v in branch_values:
            vt = v if torch.is_tensor(v) else torch.as_tensor(v, dtype=dt, device=dev)
            if not vt.is_floating_point():
                vt = vt.to(dt)
            if vt.ndim == 0:
                vt = vt.view(1, 1).expand(n_rows, n_cols)
            elif vt.ndim == 1:
                if vt.shape[0] == 1:
                    vt = vt.view(1, 1).expand(n_rows, n_cols)
                elif vt.shape[0] == n_rows and n_cols == 1:
                    vt = vt.unsqueeze(-1)
                elif vt.shape[0] == n_cols and n_rows == 1:
                    vt = vt.unsqueeze(0)
                elif vt.shape[0] == n_rows:
                    vt = vt.unsqueeze(-1).expand(n_rows, n_cols)
                elif vt.shape[0] == n_cols:
                    vt = vt.unsqueeze(0).expand(n_rows, n_cols)
            elif vt.ndim == 2:
                if vt.shape[0] == 1 and n_rows > 1:
                    vt = vt.expand(n_rows, vt.shape[1])
                if vt.shape[1] == 1 and n_cols > 1:
                    vt = vt.expand(n_rows, n_cols)
            val_cols.append(vt)
        vals = torch.stack(val_cols, dim=1)
        out = torch.sum(weights.unsqueeze(-1) * vals, dim=1)
        has_2d = any(torch.is_tensor(v) and v.ndim >= 2 for v in list(cond_scores) + list(branch_values))
        if not has_2d and n_cols == 1:
            if not any(torch.is_tensor(v) and v.ndim >= 1 for v in list(cond_scores) + list(branch_values)):
                return out.squeeze(0).squeeze(0)
        return out
            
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