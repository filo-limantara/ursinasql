# HMAC-SHA256: a8cada6004b69b5e898c6f9a11af64446a1793f4193f2858ab6144f16452e5e2
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
import os
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    from typing import TYPE_CHECKING
    import importlib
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
    from ..conversion import *
    from ..conversion import LazyInitializer, OptimizedWrapper
    from ..training import *
    from ..window import *

    class Index(list):
        """Simple wrapper for column names."""

        def __init__(self, data):
            super().__init__(data)

    class Window:
        """
        Represents a Window specification for window functions.
        Created via `partition_by`.
        """

        def __init__(self, df: 'DataFrame', partition_by: List['DataFrame']):
            self.df = df
            self.partition_keys = partition_by
            self.order_keys = []
            self.ascending = True

        def order_by(self, by: Union[str, List[str], List['DataFrame']], ascending: Union[bool, List[bool]]=True) -> 'Window':
            if not isinstance(by, list):
                by = [by]
            keys = []
            for k in by:
                if isinstance(k, str):
                    keys.append(self.df[k])
                else:
                    keys.append(k)
            self.order_keys = keys
            self.ascending = ascending
            return self

        def rank(self) -> 'DataFrame':
            """Computes SQL competition rank() with ties."""
            return self._apply_window_func('rank')

        def dense_rank(self) -> 'DataFrame':
            return self._apply_window_func('dense_rank')

        def row_number(self) -> 'DataFrame':
            return self._apply_window_func('row_number')

        def sum(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            """Running/Window Sum (full partition if no order_by, cumulative if order_by set)."""
            return self._apply_window_func('sum', col)

        def mean(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            """Window Mean (full partition if no order_by, running mean if order_by set)."""
            return self._apply_window_func('mean', col)

        def min(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('min', col)

        def max(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('max', col)

        def count(self, col: Union[str, 'DataFrame']=None) -> 'DataFrame':
            return self._apply_window_func('count', col if col is not None else self.df[[self.df.cols[0]]])

        def var(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('var', col)

        def std(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('std', col)

        def cumsum(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('cumsum', col)

        def cummin(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('cummin', col)

        def cummax(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('cummax', col)

        def nunique(self, col: Union[str, 'DataFrame']) -> 'DataFrame':
            return self._apply_window_func('nunique', col)

        def lag(self, col: Union[str, 'DataFrame'], offset: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            return self._apply_window_func('lag', col, offset=offset, fill_value=fill_value)

        def lead(self, col: Union[str, 'DataFrame'], offset: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            return self._apply_window_func('lead', col, offset=offset, fill_value=fill_value)

        def shift(self, col: Union[str, 'DataFrame'], periods: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            return self._apply_window_func('shift', col, offset=periods, fill_value=fill_value)

        def _apply_window_func(self, func_name: str, target_col: Union[str, 'DataFrame']=None, offset: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            _new_id = self.df.ctx.get_next_id('win_')
            inputs = []
            for p in self.partition_keys:
                p.mk_node(_new_id)
                inputs.append(p.id)
            params = {
                'num_partition_keys': len(self.partition_keys),
                'func': func_name,
                'ascending': self.ascending,
                'num_order_keys': len(self.order_keys),
                'offset': int(offset),
                'fill_value': fill_value,
            }
            for o in self.order_keys:
                o.mk_node(_new_id)
                inputs.append(o.id)
            if target_col is not None:
                tc_obj = self.df[target_col] if isinstance(target_col, str) else target_col
                tc_obj.mk_node(_new_id)
                inputs.append(tc_obj.id)
                params['has_target'] = True
            else:
                params['has_target'] = False
            node = ps.IRNode(target_id=_new_id, op_type='window_function', func_name=func_name, inputs=inputs, params=params)
            self.df.ctx.register_node(node)
            rows_hint = self.df.shape[0] if (getattr(self.df, 'shape', None) and len(self.df.shape) >= 1) else None
            return DataFrame(ctx=self.df.ctx, cols=[func_name], types=[torch.float32], db_name=f'{func_name}_result', prev_ops=node, id=_new_id, shape=(rows_hint, 1) if rows_hint is not None else None)

    class Rolling:
        """Pandas-compatible Rolling window specification backed by SSA apply_rolling."""
        def __init__(self, df: 'DataFrame', window: int, min_periods: Optional[int]=None, center: bool=False):
            self.df = df
            self.window = int(window)
            self.min_periods = min_periods
            self.center = bool(center)

        def _apply(self, func: str) -> 'DataFrame':
            _new_id = self.df.ctx.get_next_id('roll_')
            self.df.mk_node(_new_id)
            node = ps.IRNode(
                target_id=_new_id,
                op_type='rolling',
                func_name=func,
                inputs=[self.df.id],
                params={'window': self.window, 'min_periods': self.min_periods, 'center': self.center, 'func': func},
            )
            self.df.ctx.register_node(node)
            return DataFrame(ctx=self.df.ctx, cols=list(self.df.cols), types=list(self.df.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.df.shape)

        def mean(self) -> 'DataFrame': return self._apply('mean')
        def sum(self) -> 'DataFrame': return self._apply('sum')
        def min(self) -> 'DataFrame': return self._apply('min')
        def max(self) -> 'DataFrame': return self._apply('max')
        def std(self) -> 'DataFrame': return self._apply('std')
        def var(self) -> 'DataFrame': return self._apply('var')

    class GroupBy:

        def __init__(self, df: 'DataFrame', keys: List['DataFrame']):
            self.df = df
            self.keys = keys

        def transform(self, func: str='mean') -> 'DataFrame':
            """
            Apply a function to each group and broadcast the result back to the original index.
            Analogue to pandas transform(), often used for normalization.
            """
            if isinstance(func, dict):
                results = []
                for col, f_spec in func.items():
                    if col not in self.df.columns:
                        raise ValueError(f"Column '{col}' not found in DataFrame columns: {self.df.columns}")
                    sub_df = self.df[[col]]
                    sub_grp = GroupBy(sub_df, self.keys)
                    res = sub_grp.transform(f_spec)
                    results.append(res)
                return concat(results, axis=1)
            _new_id = self.df.ctx.get_next_id()
            self.df.mk_node(_new_id)
            for k in self.keys:
                k.mk_node(_new_id)
            inputs = [self.df.id] + [k.id for k in self.keys]
            res = self.df.__class__(ctx=self.df.ctx, cols=self.df.cols, types=self.df.types, shape=self.df.shape, db_name=self.df.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='groupby_transform', func_name='transform', inputs=inputs, params={'func': func}), id=_new_id)
            if hasattr(self.df, '_col_widths'):
                res._col_widths = self.df._col_widths.copy()
            return res

        def mean(self) -> 'DataFrame':
            return self.transform('mean')

        def sum(self) -> 'DataFrame':
            return self.transform('sum')

        def min(self) -> 'DataFrame':
            return self.transform('min')

        def max(self) -> 'DataFrame':
            return self.transform('max')

        def std(self) -> 'DataFrame':
            return self.transform('std')

        def count(self) -> 'DataFrame':
            return self.transform('count')

        def quantile(self, q: float = 0.5) -> 'DataFrame':
            q_val = float(q)
            if q_val > 1.0 and q_val <= 100.0:
                q_val = q_val / 100.0
            return self.transform(f'quantile:{q_val}')

        def median(self) -> 'DataFrame':
            return self.transform('quantile:0.5')

        def agg(self, func) -> 'DataFrame':
            """Alias for transform for GNN compatibility."""
            return self.transform(func)

        def _window_op(self, func_name: str, **kwargs) -> 'DataFrame':
            win = Window(self.df, self.keys)
            return win._apply_window_func(func_name, self.df, **kwargs)

        def cumsum(self) -> 'DataFrame':
            return self._window_op('cumsum')

        def cummin(self) -> 'DataFrame':
            return self._window_op('cummin')

        def cummax(self) -> 'DataFrame':
            return self._window_op('cummax')

        def shift(self, periods: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            return self._window_op('shift', offset=periods, fill_value=fill_value)

        def nunique(self) -> 'DataFrame':
            return self._window_op('nunique')

    def combine_dfs(*dfs):
        processed = []
        for d in dfs:
            if hasattr(d, 'dim') and d.dim() == 1:
                processed.append(d.unsqueeze(1))
            else:
                processed.append(d)
        return concat(processed, axis=1)

    def _infer_df_width(obj: Any) -> int:
        """Infers the physical column count of a symbolic DataFrame/Series or tensor operand."""
        if isinstance(obj, ps.DF):
            col_widths = getattr(obj, '_col_widths', None)
            cols = getattr(obj, 'cols', None)
            cw_sum = sum(int(col_widths.get(c, 1)) for c in cols) if (col_widths and cols) else 0
            sh = getattr(obj, 'shape', None)
            sh_w = int(sh[-1]) if (sh is not None and len(sh) >= 2 and sh[-1] is not None) else 0
            if sh_w > 0 or cw_sum > 0:
                return max(sh_w, cw_sum)
            if cols:
                return len(cols)
            return 1
        sh = getattr(obj, 'shape', None)
        if sh is not None and len(sh) >= 2 and sh[-1] is not None:
            return int(sh[-1])
        return 1

    def _broadcast_op_meta(left: Any, right: Any) -> tuple[Optional[tuple], int]:
        """Computes broadcasted (shape, width) metadata for an elementwise binary operation."""
        lw = _infer_df_width(left)
        rw = _infer_df_width(right)
        out_width = max(lw, rw) if (lw == 1 or rw == 1 or lw == rw) else lw

        def _row_hint(x: Any) -> Optional[int]:
            if getattr(getattr(x, 'prev_ops', None), 'op_type', None) == 'parameter':
                return None
            sh = getattr(x, 'shape', None)
            if sh is None or len(sh) == 0 or not isinstance(sh[0], int):
                return None
            if len(sh) == 1 and sh[0] == out_width:
                return None
            return sh[0]

        lr = _row_hint(left)
        rr = _row_hint(right)
        out_rows = None
        if lr is not None and lr > 1:
            out_rows = lr
        elif rr is not None and rr > 1:
            out_rows = rr
        elif lr == 1 and rr == 1:
            out_rows = 1

        out_shape = (out_rows, out_width) if out_rows is not None else None
        return out_shape, out_width

    class DataFrame(ps.DF):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if kwargs is None: kwargs = {}
            has_no_data = False
            for a in args:
                if isinstance(a, cls) and not (hasattr(a, '_data_tensor') and getattr(a, '_data_tensor') is not None):
                    has_no_data = True
                    break
            
            if has_no_data:
                # Symbolic execution for PyTorch functions
                df = next(a for a in args if isinstance(a, cls))
                processed_args = []
                for a in args:
                    if a is df:
                        continue # variadic_op prepends self.id automatically
                    if isinstance(a, cls):
                        processed_args.append(a.id)
                    elif isinstance(a, torch.Tensor):
                        p_id = df.ctx.get_next_id('param_')
                        df.ctx.register_parameter(a, p_id)
                        processed_args.append(p_id)
                    else:
                        processed_args.append(a)
                        
                processed_kwargs = {}
                for k, v in kwargs.items():
                    if isinstance(v, cls):
                        processed_kwargs[k] = v.id
                    elif isinstance(v, torch.Tensor):
                        p_id = df.ctx.get_next_id('param_')
                        df.ctx.register_parameter(v, p_id)
                        processed_kwargs[k] = p_id
                    else:
                        processed_kwargs[k] = v
                
                func_name = func.__name__ if hasattr(func, '__name__') else str(func)
                return df.variadic_op(f'torch.{func_name}', *processed_args, **processed_kwargs)

            # Eager execution
            def unwrap(x):
                if isinstance(x, cls):
                    if hasattr(x, '_data_tensor') and x._data_tensor is not None: return x._data_tensor
                    if hasattr(x, 'values') and getattr(x, 'values') is not None: return x.values
                    raise ValueError(f"Cannot eagerly evaluate PyTorch function on DataFrame without data. Variable: {x.id if hasattr(x, 'id') else x}")
                if isinstance(x, (list, tuple)): return type(x)(unwrap(i) for i in x)
                return x
            return func(*[unwrap(a) for a in args], **{k: unwrap(v) for k, v in kwargs.items()})

        @classmethod
        def from_uri(cls, uri: str, ctx: Optional[Any]=None, registry: Optional[Any]=None) -> 'DataFrame':
            if ctx is None:
                from ursina_torch.ssa import CTX
                ctx = CTX()
            return super().from_uri(uri, ctx=ctx, registry=registry)

        @classmethod
        def load(cls, uri: str, ctx: Optional[Any]=None, registry: Optional[Any]=None) -> 'DataFrame':
            return cls.from_uri(uri, ctx=ctx, registry=registry)

        def cast_to(self, target_type: str) -> 'DataFrame':
            return self.variadic_op('cast', target_type=target_type)

        def sync_source_id(self, col_name: str, canonical_id: str, unified_dict: list):
            if not getattr(self, "cols", None) or col_name not in self.cols:
                return
            
            self.metadata.setdefault("source_ids", {})[col_name] = canonical_id
            old_dict = self.metadata.get("string_mappings", {}).get(col_name, [])
            self.metadata.setdefault("string_mappings", {})[col_name] = unified_dict
            
            if hasattr(self, "_data_tensor") and self._data_tensor is not None:
                if len(old_dict) > 0 and len(unified_dict) > 0:
                    col_idx = self.cols.index(col_name)
                    old_tensor = self._data_tensor[:, col_idx]
                    
                    mapping = torch.zeros(len(old_dict) + 1, dtype=torch.long)
                    word_to_new_id = {word: idx + 1 for idx, word in enumerate(unified_dict)}
                    for old_i, word in enumerate(old_dict):
                        mapping[old_i + 1] = word_to_new_id.get(word, 0)
                        
                    new_tensor = mapping[old_tensor.long()]
                    self._data_tensor[:, col_idx] = new_tensor.to(self._data_tensor.dtype)

        def _propagate_metadata_to(
            self,
            target: 'DataFrame',
            *,
            col_map: Optional[Dict[str, str]] = None,
            copy_widths: bool = True,
        ) -> 'DataFrame':
            """Copy column-level metadata without aliasing nested dicts/lists."""
            src_meta = getattr(self, 'metadata', None) or {}
            dst_meta = getattr(target, 'metadata', None)
            if not isinstance(dst_meta, dict):
                dst_meta = {}
                target.metadata = dst_meta

            per_col_keys = ('string_mappings', 'original_dtypes', 'source_ids', 'one_hot_groups')
            if col_map is None:
                for k, v in src_meta.items():
                    if k in per_col_keys and isinstance(v, dict):
                        cloned = {}
                        for ck, cv in v.items():
                            cloned[ck] = list(cv) if isinstance(cv, list) else (dict(cv) if isinstance(cv, dict) else cv)
                        dst_meta[k] = cloned
                    elif isinstance(v, dict):
                        dst_meta[k] = dict(v)
                    elif isinstance(v, list):
                        dst_meta[k] = list(v)
                    else:
                        dst_meta[k] = v
                src_cm = getattr(self, '_col_meta', None)
                if isinstance(src_cm, dict):
                    target._col_meta = {ck: dict(cv) if isinstance(cv, dict) else cv for ck, cv in src_cm.items()}
                if copy_widths:
                    src_cw = getattr(self, '_col_widths', None)
                    if isinstance(src_cw, dict):
                        target._col_widths = dict(src_cw)
                if hasattr(self, '_dictionary'):
                    target._dictionary = self._dictionary
            else:
                for k in per_col_keys:
                    src_sub = src_meta.get(k)
                    if isinstance(src_sub, dict):
                        dst_sub = dst_meta.setdefault(k, {})
                        for src_c, dst_c in col_map.items():
                            if src_c in src_sub:
                                cv = src_sub[src_c]
                                dst_sub[dst_c] = list(cv) if isinstance(cv, list) else (dict(cv) if isinstance(cv, dict) else cv)
                src_cm = getattr(self, '_col_meta', None)
                if isinstance(src_cm, dict) and src_cm:
                    dst_cm = getattr(target, '_col_meta', None)
                    if not isinstance(dst_cm, dict):
                        dst_cm = {}
                        target._col_meta = dst_cm
                    for src_c, dst_c in col_map.items():
                        if src_c in src_cm:
                            cv = src_cm[src_c]
                            dst_cm[dst_c] = dict(cv) if isinstance(cv, dict) else cv
                if copy_widths:
                    src_cw = getattr(self, '_col_widths', None)
                    if isinstance(src_cw, dict) and src_cw:
                        dst_cw = getattr(target, '_col_widths', None)
                        if not isinstance(dst_cw, dict):
                            dst_cw = {}
                            target._col_widths = dst_cw
                        for src_c, dst_c in col_map.items():
                            if src_c in src_cw:
                                dst_cw[dst_c] = src_cw[src_c]
            return target

        def is_null(self) -> 'DataFrame':
            """ Returns a DataFrame with boolean mask indicating nulls. 
            Null, None, or NaN are represented as 0 in tensors. """
            if not self.columns:
                return self
            col = self.columns[0]
            t = self.select([col]).to_tensor()
            mask = (torch.isnan(t) | (t == 0)).bool() if t.is_floating_point() else (t == 0).bool()
            res = DataFrame(data={'result': mask}, ctx=self.ctx)
            res.metadata.setdefault("original_dtypes", {})['result'] = 'BOOLEAN'
            return res

        def isna(self) -> 'DataFrame':
            """Pandas-compatible null check (IEEE NaN for floating-point tensors, 0 sentinel otherwise)."""
            if not self.columns:
                return self
            col = self.columns[0]
            t = self.select([col]).to_tensor()
            mask = torch.isnan(t).bool() if t.is_floating_point() else (t == 0).bool()
            res = DataFrame(data={'result': mask}, ctx=self.ctx)
            res.metadata.setdefault("original_dtypes", {})['result'] = 'BOOLEAN'
            return res

        def isnull(self) -> 'DataFrame':
            """Pandas-compatible alias for isna()."""
            return self.isna()

        def is_not_null(self) -> 'DataFrame':
            """ Returns a DataFrame with boolean mask indicating non-nulls.
            Null, None, or NaN (and legacy 0 sentinel) are treated as null. """
            if not self.columns:
                return self
            col = self.columns[0]
            t = self.select([col]).to_tensor()
            mask = (~torch.isnan(t) & (t != 0)).bool() if t.is_floating_point() else (t != 0).bool()
            res = DataFrame(data={'result': mask}, ctx=self.ctx)
            res.metadata.setdefault("original_dtypes", {})['result'] = 'BOOLEAN'
            return res

        def is_notnull(self) -> 'DataFrame':
            """Alias for is_not_null()."""
            return self.is_not_null()

        def notna(self) -> 'DataFrame':
            """Pandas-compatible non-null check (non-NaN for floating-point tensors, != 0 otherwise)."""
            if not self.columns:
                return self
            col = self.columns[0]
            t = self.select([col]).to_tensor()
            mask = (~torch.isnan(t)).bool() if t.is_floating_point() else (t != 0).bool()
            res = DataFrame(data={'result': mask}, ctx=self.ctx)
            res.metadata.setdefault("original_dtypes", {})['result'] = 'BOOLEAN'
            return res

        def notnull(self) -> 'DataFrame':
            """Pandas-compatible alias for notna()."""
            return self.notna()

        def fillna(self, value: float=0.0) -> 'DataFrame':
            """Pandas-compatible fillna backed by SSA apply_fillna."""
            _new_id = self.ctx.get_next_id('fill_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='fillna', func_name='fillna', inputs=[self.id], params={'value': value})
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, cols=list(self.cols), types=list(self.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)
            return self._propagate_metadata_to(res)

        def astype(self, dtype) -> 'DataFrame':
            """Pandas-compatible alias for cast_to()."""
            dtype_map = {
                float: 'torch.float32',
                int: 'torch.int64',
                bool: 'torch.bool',
                'float': 'torch.float32',
                'float32': 'torch.float32',
                'float64': 'torch.float64',
                'double': 'torch.float64',
                'int': 'torch.int64',
                'int32': 'torch.int32',
                'int64': 'torch.int64',
                'long': 'torch.int64',
                'bool': 'torch.bool',
            }
            if isinstance(dtype, torch.dtype):
                target_type = str(dtype)
            else:
                target_type = dtype_map.get(dtype, dtype_map.get(str(dtype).lower(), str(dtype)))
            return self.cast_to(target_type)

        def _get_semantic_type(self, col=None):
            if col is None and getattr(self, "cols", None):
                col = self.cols[0]
            if col is None: return "FLOAT"
            res = self.metadata.get("original_dtypes", {}).get(col, "FLOAT")
            if res == "FLOAT":
                pass
            return res

        def _check_fuzzy_op(self, other, op_name):
            t1 = self._get_semantic_type()
            t2 = other._get_semantic_type() if hasattr(other, "_get_semantic_type") else "FLOAT"
            if op_name in ["AND", "OR"]:
                if t1 not in ["FUZZYMV", "BOOLEAN"] or t2 not in ["FUZZYMV", "BOOLEAN"]:
                    raise TypeError(f"{op_name} requires FUZZYMV or BOOLEAN, got {t1} and {t2}")
            elif op_name in ["ADD", "SUB", "MUL", "DIV"]:
                if t1 == "FUZZYMV" or t2 == "FUZZYMV":
                    raise TypeError(f"Arithmetic {op_name} forbidden with FUZZYMV. Explicit CAST required. got {t1} and {t2}")

        def cast_to(self, target_type: str):
            res = self.variadic_op('cast', target_type=target_type)
            res.metadata = getattr(self, "metadata", {}).copy()
            if getattr(res, "cols", None):
                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = target_type
            return res

        def fuzzy_and(self, other, variant='DEFAULT'):
            self._check_fuzzy_op(other, "AND")
            if variant == 'DEFAULT':
                res = self._op_internal("torch.minimum", self, other)
            else:
                res = self._op_internal("_ops.fuzzy_einstein_and", self, other)
            res.metadata = getattr(self, "metadata", {}).copy()
            if getattr(res, "cols", None):
                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def fuzzy_or(self, other, variant='DEFAULT'):
            self._check_fuzzy_op(other, "OR")
            if variant == 'DEFAULT':
                res = self._op_internal("torch.maximum", self, other)
            else:
                res = self._op_internal("_ops.fuzzy_einstein_or", self, other)
            res.metadata = getattr(self, "metadata", {}).copy()
            if getattr(res, "cols", None):
                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def fuzzy_not(self):
            t1 = self._get_semantic_type()
            if t1 not in ["FUZZYMV", "BOOLEAN"]:
                raise TypeError(f"NOT requires FUZZYMV or BOOLEAN, got {t1}")
            if t1 == "BOOLEAN":
                res = self._op_internal("torch.bitwise_not", self, None)
            else:
                res = torch.sub(1.0, self)
            res.metadata = getattr(self, "metadata", {}).copy()
            if getattr(res, "cols", None):
                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def __add__(self, other):
            self._check_fuzzy_op(other, "ADD")
            return torch.add(self, other)

        def __sub__(self, other):
            self._check_fuzzy_op(other, "SUB")
            return torch.sub(self, other)

        def __mul__(self, other):
            self._check_fuzzy_op(other, "MUL")
            return torch.mul(self, other)

        def __truediv__(self, other):
            self._check_fuzzy_op(other, "DIV")
            return torch.div(self, other)

        def union(self, other: 'DataFrame') -> 'DataFrame':
            if self.cols != other.cols:
                raise ValueError(f'Cannot union DataFrames with different columns: {self.cols} vs {other.cols}')
            for c1, c2 in zip(self.columns, other.columns):
                meta1 = getattr(self, 'metadata', {})
                meta2 = getattr(other, 'metadata', {})
                if meta1.get('original_dtypes', {}).get(c1) == 'string' or meta2.get('original_dtypes', {}).get(c2) == 'string':
                    if meta1.get('source_ids', {}).get(c1) != meta2.get('source_ids', {}).get(c2) or meta1.get('source_ids', {}).get(c1) is None:
                        from solidthon.system import system
                        system.exit_sandbox()
                        import os
                        if os.environ.get('URSINA_ALLOW_GRAPH_BREAK', '1') == '1':
                            import logging
                            logging.getLogger(__name__).warning('Graph break: Falling back to Pandas for UNION')
                            pd_self = self.to_pandas()
                            pd_other = other.to_pandas()
                            import pandas as pd
                            pd_res = pd.concat([pd_self, pd_other]).reset_index(drop=True)
                            from ursina_torch.conversion import from_pandas
                            return from_pandas(pd_res, self.ctx, string_strategy='embeddings')
                        else:
                            from ursina_torch.exceptions import GraphBreakException
                            raise GraphBreakException(f'Graph break during UNION on column {c1} due to source_id mismatch')
            new_data = {}
            for c in self.columns:
                t1 = self.select([c]).to_tensor()
                t2 = other.select([c]).to_tensor()
                new_data[c] = torch.cat([t1, t2], dim=0)
            res = DataFrame(data=new_data, ctx=self.ctx)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def distinct(self) -> 'DataFrame':
            for c in self.columns:
                if getattr(self, 'metadata', {}).get('original_dtypes', {}).get(c) == 'string':
                    from solidthon.system import system
                    system.exit_sandbox()
                    import os
                    if os.environ.get('URSINA_ALLOW_GRAPH_BREAK', '1') == '1':
                        import logging
                        logging.getLogger(__name__).warning('Graph break: Falling back to Pandas for DISTINCT')
                        pd_self = self.to_pandas()
                        import pandas as pd
                        pd_res = pd_self.drop_duplicates().reset_index(drop=True)
                        from ursina_torch.conversion import from_pandas
                        return from_pandas(pd_res, self.ctx, string_strategy='embeddings')
                    else:
                        from ursina_torch.exceptions import GraphBreakException
                        raise GraphBreakException(f'Graph break during DISTINCT on string column {c}')
            if not self.columns:
                return self
            tensors = [self.select([c]).to_tensor() for c in self.columns]
            concatenated = torch.cat(tensors, dim=1)
            unique_tensor = torch.unique(concatenated, dim=0)
            new_data = {}
            curr_idx = 0
            for c, t in zip(self.columns, tensors):
                dim = t.shape[1]
                new_data[c] = unique_tensor[:, curr_idx:curr_idx + dim]
                curr_idx += dim
            res = DataFrame(data=new_data, ctx=self.ctx)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def select(self, cols: list[str]) -> 'DataFrame':
            # Resolve any column names to actual columns in self.cols using normalized matching
            resolved_cols = []
            for c in cols:
                if c in self.cols:
                    resolved_cols.append(c)
                else:
                    import re
                    norm_target = re.sub(r'[^a-zA-Z0-9_]', '', str(c).lower())
                    match = None
                    for actual_col in self.cols:
                        if re.sub(r'[^a-zA-Z0-9_]', '', str(actual_col).lower()) == norm_target:
                            match = actual_col
                            break
                    resolved_cols.append(match if match is not None else c)
            cols = resolved_cols
            res = super().select(cols)
            col_widths = getattr(self, '_col_widths', {}).copy()
            if len(self.cols) == 1 and self.shape and len(self.shape) > 1 and self.shape[1] is not None:
                col_widths[self.cols[0]] = max(col_widths.get(self.cols[0]) or 1, self.shape[1])
            elif hasattr(self, '_values_cache'):
                for c, v in self._values_cache.items():
                    if c not in col_widths:
                        col_widths[c] = _infer_df_width(v)

            physical_indices = []
            if res.prev_ops and res.prev_ops.op_type == 'select':
                col_starts = {}
                curr_idx = 0
                for c in self.cols:
                    col_starts[c] = curr_idx
                    curr_idx += col_widths.get(c) or 1

                for c in cols:
                    if c in col_starts:
                        start = col_starts[c]
                        w = col_widths.get(c) or 1
                        physical_indices.extend(list(range(start, start + w)))
                if physical_indices:
                    res.prev_ops.params['cols_idx'] = ','.join(map(str, physical_indices))

            if self.shape:
                if physical_indices:
                    res.shape = (self.shape[0], len(physical_indices))
                else:
                    res.shape = (self.shape[0], len(cols))
            res._col_widths = {new_c: col_widths.get(old_c, 1) for old_c, new_c in zip(cols, res.cols)}
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            for meta_key in ['original_dtypes', 'string_mappings']:
                if meta_key in res.metadata:
                    new_meta = {}
                    for old_c, new_c in zip(cols, res.cols):
                        if old_c in res.metadata[meta_key]:
                            new_meta[new_c] = res.metadata[meta_key][old_c]
                    res.metadata[meta_key] = new_meta
            # print(f'DEBUG select RETURNED. res.metadata: {res.metadata}') #never activate this
            if hasattr(self, '_data_tensor') and self._data_tensor is not None:
                if physical_indices and max(physical_indices) < self._data_tensor.shape[1]:
                    res._data_tensor = self._data_tensor[:, physical_indices]
                else:
                    indices = []
                    valid = True
                    for c in cols:
                        if c in self.cols:
                            indices.append(self.cols.index(c))
                        else:
                            valid = False
                            break
                    if valid and len(indices) == len(cols):
                        res._data_tensor = self._data_tensor[:, indices]
            if hasattr(self, '_mask_tensor'):
                res._mask_tensor = self._mask_tensor
            return res

        def count(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='row_count', func_name='row_count', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_count' if len(self.cols) == 1 else f'{self.db_name}_count'
            return self.__class__(ctx=self.ctx, cols=[col_name], types=[torch.float32], db_name=f'{self.db_name}_count', prev_ops=node, id=_new_id, shape=(1, 1))

        def collapse_by_keys(self, keys: List['DataFrame']) -> 'DataFrame':
            """Collapse rows to 1 representative row per unique group key tuple (first occurrence)."""
            if not keys:
                return self
            _new_id = self.ctx.get_next_id('gb_col_')
            self.mk_node(_new_id)
            key_ids = []
            for k in keys:
                k.mk_node(_new_id)
                key_ids.append(k.id)
            node = ps.IRNode(
                target_id=_new_id,
                op_type='groupby_collapse',
                func_name='groupby_collapse',
                inputs=[self.id] + key_ids,
                params={'num_keys': len(key_ids)},
            )
            self.ctx.register_node(node)
            col_dim = self.shape[1] if (self.shape and len(self.shape) > 1 and self.shape[1] is not None) else len(self.cols)
            res = self.__class__(
                ctx=self.ctx,
                cols=list(self.cols),
                types=list(self.types),
                db_name=_new_id,
                prev_ops=node,
                id=_new_id,
                shape=(None, col_dim),
            )
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def sum(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.sum', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_sum' if len(self.cols) == 1 else f'{self.db_name}_sum'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_sum', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def mean(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.mean', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_mean' if len(self.cols) == 1 else f'{self.db_name}_mean'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_mean', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def min(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.min', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_min' if len(self.cols) == 1 else f'{self.db_name}_min'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_min', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def max(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.max', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_max' if len(self.cols) == 1 else f'{self.db_name}_max'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_max', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def std(self, ddof: int=1, unbiased: Optional[bool]=None) -> 'DataFrame':
            eff_unbiased = bool(unbiased) if unbiased is not None else (ddof != 0)
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.std', inputs=[self.id], params={'unbiased': eff_unbiased})
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_std' if len(self.cols) == 1 else f'{self.db_name}_std'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_std', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def var(self, ddof: int=1, unbiased: Optional[bool]=None) -> 'DataFrame':
            eff_unbiased = bool(unbiased) if unbiased is not None else (ddof != 0)
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.var', inputs=[self.id], params={'unbiased': eff_unbiased})
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_var' if len(self.cols) == 1 else f'{self.db_name}_var'
            out_type = [self.types[0]] if self.types else [torch.float32]
            return self.__class__(ctx=self.ctx, cols=[col_name], types=out_type, db_name=f'{self.db_name}_var', prev_ops=node, id=_new_id, shape=(1, 1) if self.shape else None)

        def cumsum(self, axis: int=0) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('cs_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='cumsum', func_name='cumsum', inputs=[self.id], params={'axis': int(axis)})
            self.ctx.register_node(node)
            return self.__class__(ctx=self.ctx, cols=list(self.cols), types=list(self.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)

        def cummin(self, axis: int=0) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('cmin_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='cummin', func_name='cummin', inputs=[self.id], params={'axis': int(axis)})
            self.ctx.register_node(node)
            return self.__class__(ctx=self.ctx, cols=list(self.cols), types=list(self.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)

        def cummax(self, axis: int=0) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('cmax_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='cummax', func_name='cummax', inputs=[self.id], params={'axis': int(axis)})
            self.ctx.register_node(node)
            return self.__class__(ctx=self.ctx, cols=list(self.cols), types=list(self.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)

        def shift(self, periods: int=1, fill_value: float=float('nan')) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('shf_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='shift', func_name='shift', inputs=[self.id], params={'periods': int(periods), 'fill_value': fill_value})
            self.ctx.register_node(node)
            return self.__class__(ctx=self.ctx, cols=list(self.cols), types=list(self.types), db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)

        def rolling(self, window: int, min_periods: Optional[int]=None, center: bool=False) -> Rolling:
            return Rolling(self, window=window, min_periods=min_periods, center=center)

        def drop_duplicates(self, subset: Optional[Union[str, List[str]]]=None, keep: str='first') -> 'DataFrame':
            if subset is None:
                return self.distinct()
            cols = [subset] if isinstance(subset, str) else list(subset)
            return self.collapse_by_keys([self[c] for c in cols])

        def unique(self) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('uniq_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unique', func_name='unique', inputs=[self.id])
            self.ctx.register_node(node)
            col_name = self.cols[0] if self.cols else 'unique'
            res = self.__class__(ctx=self.ctx, cols=[col_name], types=[self.types[0] if self.types else torch.float32], db_name=_new_id, prev_ops=node, id=_new_id, shape=(None, 1))
            if self.cols and col_name in self.cols:
                self._propagate_metadata_to(res, col_map={col_name: col_name})
            return res

        def nunique(self, dropna: bool=True) -> 'DataFrame':
            _new_id = self.ctx.get_next_id('nuniq_')
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='nunique', func_name='nunique', inputs=[self.id], params={'dropna': bool(dropna)})
            self.ctx.register_node(node)
            col_name = f'{self.cols[0]}_nunique' if len(self.cols) == 1 else f'{self.db_name}_nunique'
            return self.__class__(ctx=self.ctx, cols=[col_name], types=[torch.float32], db_name=_new_id, prev_ops=node, id=_new_id, shape=(1, 1))

        def intersect(self, other: 'DataFrame') -> 'DataFrame':
            """Exact distinct row-set intersection on matching columns."""
            if self.cols != other.cols:
                raise ValueError(f'Cannot intersect DataFrames with different columns: {self.cols} vs {other.cols}')
            if not self.columns:
                return self
            t1 = self.to_tensor()
            t2 = other.to_tensor()
            if t1.ndim == 1:
                t1 = t1.view(-1, 1)
            if t2.ndim == 1:
                t2 = t2.view(-1, 1)
            u1 = torch.unique(t1, dim=0) if t1.shape[0] > 0 else t1
            u2 = torch.unique(t2, dim=0) if t2.shape[0] > 0 else t2
            if u1.shape[0] == 0 or u2.shape[0] == 0:
                empty = torch.empty((0, t1.shape[1]), dtype=t1.dtype, device=t1.device)
                res = DataFrame(data={c: empty[:, i:i + 1] for i, c in enumerate(self.cols)}, ctx=self.ctx)
                return self._propagate_metadata_to(res)
            if u1.shape[1] == 1:
                mask = torch.isin(u1[:, 0], u2[:, 0])
                common = u1[mask]
            else:
                comb = torch.cat([u1, u2], dim=0)
                uniq_vals, counts = torch.unique(comb, dim=0, return_counts=True)
                common = uniq_vals[counts >= 2]
            new_data = {c: common[:, i:i + 1] for i, c in enumerate(self.cols)}
            res = DataFrame(data=new_data, ctx=self.ctx)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def quantile(self, q: float = 0.5) -> 'DataFrame':
            q_val = float(q)
            if q_val > 1.0 and q_val <= 100.0:
                q_val = q_val / 100.0
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name='torch.quantile', inputs=[self.id], params={'q': q_val, 'dim': 0})
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, cols=[f'{c}_qtl' for c in self.cols], types=self.types, db_name=f'{self.db_name}_qtl', prev_ops=node, id=_new_id, shape=(1, len(self.cols)) if self.shape else None)
            if getattr(self, '_col_widths', None):
                res._col_widths = {f'{c}_qtl': int(self._col_widths.get(c, 1)) for c in self.cols}
            return res

        def median(self) -> 'DataFrame':
            return self.quantile(0.5)

        def where(self, mask: 'DataFrame', method: str='hard') -> 'DataFrame':
            """
            Filter rows based on a boolean mask.
            
            Args:
                mask (DataFrame): A DataFrame/Series representing the boolean mask (or float mask for soft).
                method (str): 'hard' for standard selection, 'soft' for multiplicative masking.
            """
            if method == 'hard':
                return self.hard_filter(mask)
            elif method == 'soft':
                return self.soft_filter(mask)
            else:
                raise ValueError(f'Unknown filter method: {method}')

        def case_when(self, cases: list, default=None, col_name: str='case_when_result') -> 'DataFrame':
            """
            Implements SQL logical CASE WHEN.
            
            Args:
               cases: List of tuples (condition_mask, value). 
                      Value can be a scalar or a DataFrame (col).
                      Condition is a boolean mask DataFrame.
               default: Default value (scalar or DataFrame) if no condition met.
               col_name: Name of the resulting column.
               
            Returns:
               DataFrame: A single-column DataFrame with the result.
               
            Note:
               This maps to `variadic_op` with op_type='case_when'.
               The backend (codegen) will implement the logic (e.g. torch.where chain).
            """
            inputs = []
            for mask, val in cases:
                if not isinstance(mask, DataFrame):
                    raise ValueError('Mask must be DataFrame')
                inputs.append(mask)
                inputs.append(val)
            if default is not None:
                inputs.append(default)
            op_inputs = [x.id if isinstance(x, DataFrame) else x for x in inputs]
            _new_id = self.ctx.get_next_id()
            case_specs = []
            flat_inputs = []
            for i, (mask, val) in enumerate(cases):
                mask.mk_node(_new_id)
                flat_inputs.append(mask.id)
                mask_idx = len(flat_inputs) - 1
                if isinstance(val, DataFrame):
                    val.mk_node(_new_id)
                    flat_inputs.append(val.id)
                    case_specs.append({'type': 'df', 'idx': len(flat_inputs) - 1, 'mask_idx': mask_idx})
                else:
                    case_specs.append({'type': 'scalar', 'val': val, 'mask_idx': mask_idx})
            default_spec = None
            if default is not None:
                if isinstance(default, DataFrame):
                    default.mk_node(_new_id)
                    flat_inputs.append(default.id)
                    default_spec = {'type': 'df', 'idx': len(flat_inputs) - 1}
                else:
                    default_spec = {'type': 'scalar', 'val': default}
            node = ps.IRNode(target_id=_new_id, op_type='case_when', func_name='case_when', inputs=flat_inputs, params={'cases': case_specs, 'default': default_spec, 'col_name': col_name})
            self.ctx.register_node(node)
            out_shape = (self.shape[0], 1) if (self.shape and len(self.shape) >= 1) else None
            return DataFrame(ctx=self.ctx, cols=[col_name], types=[torch.float32], prev_ops=node, id=_new_id, shape=out_shape)

        def __init__(self, *args, requires_grad: bool=False, is_parameter: bool=False, shape: tuple=None, init: str='randn', source_id: str=None, **kwargs):
            """
            Polymorphic Constructor.
            Supports:
            1. Standard DF usage: DF(ctx, cols, types, ...)
            2. Wrapper usage: DataFrame(data:dict|Tensor, ctx=ctx)
            """
            data = None
            if len(args) == 1 and isinstance(args[0], (dict, torch.Tensor)):
                data = args[0]
                args = ()
            elif 'data' in kwargs:
                data = kwargs['data']
                del kwargs['data']
            init_param = kwargs.pop('init_param', None)
            in_place = kwargs.pop('in_place', kwargs.get('inplace', False))
            if init_param is not None:
                if not requires_grad and hasattr(init_param, 'requires_grad'):
                    requires_grad = init_param.requires_grad
                ctx = kwargs.get('ctx', None)
                if ctx is None and len(args) > 0 and isinstance(args[0], ps.CTX):
                    ctx = args[0]
                if not ctx:
                    pass
                if 'optimized' not in kwargs:
                    kwargs['optimized'] = requires_grad
                import pandas as pd
                if isinstance(init_param, pd.DataFrame):
                    init_param = torch.tensor(init_param.values, dtype=torch.float32)
                _id = kwargs.get('id', source_id)
                if _id is None:
                    _id = ctx.new_uuid()
                ctx.register_parameter(init_param, _id, optimized=kwargs.get('optimized', requires_grad), inplace=in_place)
                if _id in ctx.ops_log:
                    self.prev_ops = ctx.ops_log[_id]
                    self._data_tensor = init_param
                else:
                    raise RuntimeError(f'Failed to register parameter {_id}')
                if shape is None and hasattr(init_param, 'shape'):
                    if len(init_param.shape) == 2:
                        shape = init_param.shape
                    elif len(init_param.shape) == 1:
                        shape = (1, init_param.shape[0])
                        pass
                cols = kwargs.get('cols', None)
                types = kwargs.get('types', None)
                if cols is None and len(args) > 1:
                    cols = args[1]
                if types is None and len(args) > 2:
                    types = args[2]
                if shape and len(shape) == 1:
                    shape = (1, shape[0])
                if cols and shape and len(shape) >= 2 and len(cols) == 1 and shape[-1] > 1:
                    cols = [f'{cols[0]}_{i}' for i in range(shape[-1])]
                if cols and types is None:
                    types = [torch.float32] * len(cols)
                elif types and cols and len(types) != len(cols):
                    types = [types[0]] * len(cols)
                super().__init__(ctx=ctx, cols=cols, types=types, db_name=_id, prev_ops=self.prev_ops, id=_id, shape=shape)
                if not self.cols and shape:
                    self.cols = [f'col_{i}' for i in range(shape[1])]
                    self.types = [torch.float32] * shape[1]
                    self.columns_dict = {k: i for i, k in enumerate(self.cols)}
                    self.type_dict = {k: self.types[i] for i, k in enumerate(self.cols)}
                self._mask_tensor = None
                self.chunk_size = None
                return
            if data is not None:
                ctx = kwargs.pop('ctx', None)
                if ctx is None:
                    raise ValueError('Context (ctx) is required when creating DataFrame from data. Usage: pp.DataFrame(data, ctx=ctx)')
                if isinstance(data, torch.Tensor):
                    data = {'col_0': data}
                cols = list(data.keys())
                types = [torch.float32] * len(cols)
                vals = list(data.values())
                is_symbolic = vals and any(isinstance(v, (ps.DF, DataFrame, OptimizedWrapper, LazyInitializer)) for v in vals)
                if shape is None:
                    if vals:
                        rows = 1
                        total_width = 0
                        for v in vals:
                            if isinstance(v, (ps.DF, DataFrame)):
                                if hasattr(v, 'shape') and v.shape is not None and len(v.shape) > 0:
                                    rows = v.shape[0]
                                total_width += _infer_df_width(v)
                            elif hasattr(v, 'shape') and v.shape is not None:
                                rows = v.shape[0] if len(v.shape) > 0 else 1
                                if len(v.shape) > 1:
                                    total_width += v.shape[1]
                                else:
                                    total_width += 1
                            elif hasattr(v, 'cols') and getattr(v, 'cols', None):
                                total_width += len(v.cols)
                            elif getattr(v, '__class__', None) and 'OptimizedWrapper' in v.__class__.__name__:
                                if hasattr(v.inner, 'shape') and v.inner.shape is not None:
                                    w = v.inner.shape
                                    if isinstance(w, tuple) and len(w) > 1:
                                        total_width += w[1]
                                    elif isinstance(w, tuple) and len(w) == 1:
                                        total_width += w[0]
                                    else:
                                        total_width += int(w)
                                else:
                                    total_width += 1
                            elif getattr(v, '__class__', None) and 'LazyInitializer' in v.__class__.__name__:
                                if hasattr(v, 'shape') and v.shape is not None:
                                    w = v.shape
                                    if isinstance(w, tuple) and len(w) > 1:
                                        total_width += w[1]
                                    elif isinstance(w, tuple) and len(w) == 1:
                                        total_width += w[0]
                                    else:
                                        total_width += int(w)
                                else:
                                    total_width += 1
                            elif isinstance(v, (list, tuple)):
                                rows = len(v)
                                total_width += 1
                            else:
                                total_width += 1
                        shape = (rows, total_width) if total_width > len(cols) else (rows, len(cols))
                    else:
                        shape = (0, 0)
                _new_id = ctx.get_next_id()
                super().__init__(ctx=ctx, cols=cols, types=types, db_name=_new_id, id=_new_id, shape=shape, **kwargs)
                if is_symbolic:
                    processed_vals = []
                    for v in vals:
                        if isinstance(v, (ps.DF, DataFrame)):
                            processed_vals.append(v)
                        elif isinstance(v, OptimizedWrapper):
                            if isinstance(v.inner, LazyInitializer):
                                v_tensor = v.inner.resolve(shape[0])
                            else:
                                v_tensor = torch.tensor([v.inner], dtype=torch.float32) if isinstance(v.inner, (int, float)) else v.inner
                            if len(v_tensor.shape) == 1 and v_tensor.shape[0] == 1 and shape[0] > 1:
                                v_tensor = v_tensor.expand(shape[0]).unsqueeze(1).clone()
                            c_df = DataFrame(init_param=v_tensor, ctx=ctx, requires_grad=True, in_place=v.inplace)
                            processed_vals.append(c_df)
                        elif isinstance(v, LazyInitializer):
                            v_tensor = v.resolve(shape[0])
                            c_df = DataFrame(data={'const': v_tensor}, ctx=ctx)
                            processed_vals.append(c_df)
                        else:
                            v_tensor = torch.tensor([v], dtype=torch.float32) if isinstance(v, (int, float)) else v
                            c_df = DataFrame(data={'const': v_tensor}, ctx=ctx)
                            processed_vals.append(c_df)
                    node = ps.IRNode(target_id=_new_id, op_type='combine_dfs', func_name='pp.combine_dfs', inputs=[v.id for v in processed_vals], params={})
                    ctx.register_node(node)
                    self.prev_ops = node
                    self.metadata = getattr(self, 'metadata', {}).copy()
                    self._col_meta = getattr(self, '_col_meta', {}).copy()
                    for k in ['string_mappings', 'one_hot_groups', 'embeddings_needed', 'source_ids', 'original_dtypes']:
                        if k not in self.metadata:
                            self.metadata[k] = {} if k != 'embeddings_needed' else []
                    for new_col, v in data.items():
                        #print(f'DEBUG __init__ symbolic: new_col={new_col}, isinstance(DataFrame)={isinstance(v, DataFrame)}, type={type(v)}')
                        if isinstance(v, DataFrame) and len(v.cols) == 1:
                            old_c = v.cols[0]
                            old_meta = getattr(v, 'metadata', {})
                            for k in ['string_mappings', 'one_hot_groups', 'source_ids', 'original_dtypes']:
                                if old_c in old_meta.get(k, {}):
                                    self.metadata[k][new_col] = old_meta[k][old_c]
                            old_col_meta = getattr(v, '_col_meta', {})
                            if old_c in old_col_meta:
                                self._col_meta[new_col] = old_col_meta[old_c]
                    self._values_cache = {c: processed_vals[i] for i, c in enumerate(cols)}
                    self._col_widths = {}
                    for i, (c, v) in enumerate(data.items()):
                        pv = processed_vals[i] if i < len(processed_vals) else None
                        if isinstance(pv, (ps.DF, DataFrame)):
                            self._col_widths[c] = _infer_df_width(pv)
                        elif isinstance(v, (ps.DF, DataFrame)):
                            self._col_widths[c] = _infer_df_width(v)
                        elif hasattr(pv, 'shape') and pv.shape and len(pv.shape) > 1:
                            self._col_widths[c] = pv.shape[1]
                        elif hasattr(v, 'shape') and v.shape and len(v.shape) > 1:
                            self._col_widths[c] = v.shape[1]
                        else:
                            self._col_widths[c] = 1
                else:
                    node = ps.IRNode(target_id=_new_id, op_type='external_tensor', func_name='external', inputs=[], params={'source_obj': _new_id, 'optimized': requires_grad, 'inplace': True})
                    ctx.register_node(node)
                    self.prev_ops = node
                    ctx.exec_locals[_new_id] = self
                    self._values_cache = data
                    self._col_widths = {}
                    for c, v in data.items():
                        if hasattr(v, 'shape') and v.shape and len(v.shape) > 1:
                            self._col_widths[c] = v.shape[1]
                        else:
                            self._col_widths[c] = 1
            else:
                super().__init__(*args, shape=shape, **kwargs)
            if requires_grad or is_parameter:
                if shape is None:
                    shape = (1, len(self.cols))
                if source_id is not None and init == 'randn':
                    init = 'from_data'
                param_op = ps.IRNode(target_id=self.id, op_type='parameter', func_name='nn.Parameter', inputs=[], params={'shape': shape, 'init': init, 'source_id': source_id, 'requires_grad': requires_grad})
                self.ctx.register_node(param_op)
            if self.cols is None:
                self.resolve_schema()
                if self.cols is None:
                    self.cols = []
            self.columns = Index(self.cols)
            self.is_parameter = is_parameter or requires_grad
            self._mask_tensor = None
            if locals().get('is_symbolic') and locals().get('processed_vals'):
                _masks = [getattr(pv, '_mask_tensor', None) for pv in processed_vals if isinstance(pv, (ps.DF, DataFrame))]
                _non_none = [m for m in _masks if m is not None]
                if _non_none:
                    _base_m = _non_none[0]
                    if all(m.shape == _base_m.shape and torch.equal(m, _base_m) for m in _non_none[1:]):
                        self._mask_tensor = _base_m
            self.chunk_size = None

        @property
        def values(self):
            if hasattr(self, '_values_cache'):
                vals = list(self._values_cache.values())
                if len(vals) == 1:
                    return vals[0]
                try:
                    vals_expanded = []
                    for v in vals:
                        if isinstance(v, (int, float, bool)):
                            vals_expanded.append(torch.tensor([v], dtype=torch.float32))
                        elif getattr(v, 'ndim', 0) == 1:
                            vals_expanded.append(v.unsqueeze(1))
                        else:
                            vals_expanded.append(v)
                    return torch.cat(vals_expanded, dim=1)
                except Exception:
                    return vals
            if hasattr(self, '_data_tensor'):
                return self.to_tensor()
            return None

        def inverse_transform(self, tensor_or_array):
            """
            Decodes hashes back to strings if dictionary is present.
            """
            if not self._dictionary:
                return tensor_or_array
            data = tensor_or_array.flatten().tolist() if isinstance(tensor_or_array, (torch.Tensor, np.ndarray)) else tensor_or_array
            decoded = []
            for val in data:
                val_int = int(val)
                if val_int in self._dictionary:
                    decoded.append(self._dictionary[val_int])
                else:
                    decoded.append(val)
            return decoded

        def head(self, n: int=5) -> 'DataFrame':
            """Selects first N rows (SSA op). Respects lazy mask."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_shape = self.shape
            if new_shape and len(new_shape) > 0:
                new_shape = (min(n, new_shape[0]), *new_shape[1:])
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=_new_id, prev_ops=ps.IRNode(target_id=_new_id, op_type='head', func_name='head', inputs=[self.id], params={'n': n}), id=_new_id, shape=new_shape)
            if hasattr(self, '_data_tensor'):
                data = self._data_tensor
                if self._mask_tensor is not None:
                    data = data[self._mask_tensor]
                res._data_tensor = data[:n]
                res.shape = res._data_tensor.shape
            if hasattr(self, '_dictionary'):
                res._dictionary = self._dictionary
            return self._propagate_metadata_to(res)

        def tail(self, n: int=5) -> 'DataFrame':
            """Selects last N rows (SSA op)."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_shape = self.shape
            if new_shape and len(new_shape) > 0:
                new_shape = (min(n, new_shape[0]), *new_shape[1:])
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=_new_id, prev_ops=ps.IRNode(target_id=_new_id, op_type='tail', func_name='tail', inputs=[self.id], params={'n': n}), id=_new_id, shape=new_shape)
            if hasattr(self, '_data_tensor'):
                data = self._data_tensor
                if self._mask_tensor is not None:
                    data = data[self._mask_tensor]
                res._data_tensor = data[-n:]
                res.shape = res._data_tensor.shape
            if hasattr(self, '_dictionary'):
                res._dictionary = self._dictionary
            if hasattr(self, '_mask_tensor'):
                res._mask_tensor = self._mask_tensor
            return self._propagate_metadata_to(res)

        def _preview_head(self, n=5):
            """Standard preview logic."""
            if hasattr(self, '_data_tensor'):
                t = self._data_tensor[:n]
                if getattr(self, '_dictionary', None):
                    return self.inverse_transform(t)
                return t
            return 'No data attached'

        def compute_schema(self, op: ps.IRNode, input_schemas: List[ps.Schema]) -> ps.Schema:
            if op.op_type == 'concat':
                axis = op.params.get('axis', 0)
                if axis == 1:
                    total_cols = 0
                    new_cols = []
                    new_types = []
                    rows_dim = None
                    for i, s in enumerate(input_schemas):
                        if s and s.shape:
                            if len(s.shape) > 1:
                                total_cols += s.shape[1]
                                if rows_dim is None:
                                    rows_dim = s.shape[0]
                            else:
                                total_cols += 1
                                if rows_dim is None:
                                    rows_dim = s.shape[0]
                        if s and s.columns:
                            new_cols.extend(s.columns)
                        if s and s.types:
                            new_types.extend(s.types)
                    new_shape = (rows_dim if rows_dim else 1, total_cols)
                    return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
                elif input_schemas and input_schemas[0]:
                    return input_schemas[0]
            if op.op_type == 'view':
                schema_in = input_schemas[0]
                target_shape = op.params.get('shape')
                if schema_in and target_shape:
                    final_shape = list(target_shape)
                    if -1 in final_shape:
                        if schema_in.shape:
                            N = schema_in.shape[0]
                            final_shape = [N if x == -1 else x for x in final_shape]
                    return ps.Schema(columns=schema_in.columns, types=schema_in.types, shape=tuple(final_shape))
                if schema_in:
                    return schema_in
            if op.op_type == 'linear':
                schema_in = input_schemas[0]
                out_features = op.params.get('out_features', 1)
                new_shape = None
                if schema_in and schema_in.shape:
                    new_shape = (schema_in.shape[0], out_features)
                new_cols = [f'{op.target_id}_{i}' for i in range(out_features)]
                new_types = [torch.float32] * out_features
                return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
            if op.op_type == 'select':
                cols_idx = op.params.get('cols_idx')
                if cols_idx is not None and input_schemas[0]:
                    indices = [int(i) for i in cols_idx.split(',')] if cols_idx else []
                    src_cols = input_schemas[0].columns
                    src_types = input_schemas[0].types
                    new_cols = []
                    new_types = []
                    for i in indices:
                        if i < len(src_cols):
                            new_cols.append(src_cols[i])
                            new_types.append(src_types[i])
                        else:
                            new_cols.append(f'unknown_{i}')
                            new_types.append(torch.float32)
                    new_shape = list(input_schemas[0].shape) if input_schemas[0].shape else None
                    if new_shape:
                        new_shape[1] = len(new_cols)
                    return ps.Schema(columns=new_cols, types=new_types, shape=tuple(new_shape) if new_shape else None)
            elif op.op_type == 'concat':
                axis = op.params.get('axis', 0)
                if axis == 1:
                    new_cols = []
                    new_types = []
                    total_width = 0
                    batch_dim = None
                    for s in input_schemas:
                        if s:
                            new_cols.extend(s.columns)
                            new_types.extend(s.types)
                            if s.shape:
                                if batch_dim is None:
                                    batch_dim = s.shape[0]
                                width = s.shape[1] if len(s.shape) > 1 else 1
                                total_width += width
                    new_shape = (batch_dim, total_width) if batch_dim is not None else None
                    return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
                elif input_schemas and input_schemas[0]:
                    return input_schemas[0]
            elif op.op_type == 'binary_op':
                if op.func_name == 'torch.matmul':
                    schema_a = input_schemas[0]
                    schema_b = input_schemas[1]
                    n = schema_a.shape[0] if schema_a and schema_a.shape else None
                    m = schema_b.shape[1] if schema_b and schema_b.shape and (len(schema_b.shape) > 1) else 1
                    new_shape = (n, m) if n is not None else None
                    if schema_b and schema_b.columns:
                        new_cols = schema_b.columns
                        new_types = schema_b.types
                    else:
                        new_cols = [f'c{i}' for i in range(m)] if m else []
                        new_types = [torch.float32] * len(new_cols)
                    return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
                elif input_schemas and input_schemas[0]:
                    return input_schemas[0]
            elif op.op_type == 'variadic_op':
                if 'embedding' in op.func_name or op.func_name == 'F.embedding':
                    dim = 16
                    if len(input_schemas) > 1 and input_schemas[1] and input_schemas[1].shape:
                        dim = input_schemas[1].shape[1]
                    schema_in = input_schemas[0]
                    new_shape = None
                    if schema_in and schema_in.shape:
                        new_shape = schema_in.shape + (dim,)
                    return ps.Schema(shape=new_shape)
                if op.func_name == 'torch.squeeze':
                    schema_in = input_schemas[0]
                    if schema_in and schema_in.shape:
                        dim = None
                        if len(op.inputs) > 1:
                            dim = op.inputs[1]
                        if isinstance(dim, int):
                            lst = list(schema_in.shape)
                            if 0 <= dim < len(lst):
                                del lst[dim]
                                return ps.Schema(columns=schema_in.columns, types=schema_in.types, shape=tuple(lst))
                    if schema_in:
                        return schema_in
            elif op.op_type == 'groupby_transform':
                schema_in = input_schemas[0]
                func = op.params.get('func', 'mean')
                if schema_in and schema_in.shape:
                    multiplier = 1
                    if isinstance(func, list):
                        multiplier = len(func)
                    new_shape = list(schema_in.shape)
                    if len(new_shape) > 1:
                        new_shape[1] *= multiplier
                    new_cols = []
                    new_types = []
                    if schema_in.columns:
                        funcs = func if isinstance(func, list) else [func]
                        for f in funcs:
                            for c in schema_in.columns:
                                new_cols.append(f'{c}_{f}')
                        if schema_in.types:
                            new_types = schema_in.types * multiplier
                    return ps.Schema(columns=new_cols, types=new_types, shape=tuple(new_shape))
            elif op.op_type == 'concat':
                axis = op.params.get('axis', 0)
                if axis == 1:
                    total_cols = 0
                    new_cols = []
                    new_types = []
                    rows_dim = None
                    for s in input_schemas:
                        if s and s.shape:
                            if len(s.shape) > 1:
                                total_cols += s.shape[1]
                                if rows_dim is None:
                                    rows_dim = s.shape[0]
                            else:
                                total_cols += 1
                                if rows_dim is None:
                                    rows_dim = s.shape[0]
                        if s and s.columns:
                            new_cols.extend(s.columns)
                        if s and s.types:
                            new_types.extend(s.types)
                    new_shape = (rows_dim if rows_dim else 1, total_cols)
                    return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
                else:
                    s0 = input_schemas[0]
                    if s0:
                        return s0
            elif op.op_type == 'window_function':
                schema_in = self.hash_table.get(op.inputs[0]).resolve_schema() if op.inputs else None
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['rank'], types=[torch.float32], shape=(rows, 1))
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['rank'], types=[torch.float32], shape=(rows, 1))
            elif op.op_type.startswith('dt_'):
                schema_in = input_schemas[0]
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['dt_part'], types=[torch.float32], shape=(rows, 1))
            elif op.op_type == 'shift':
                schema_in = input_schemas[0]
                return schema_in
            elif op.op_type == 'isin':
                schema_in = input_schemas[0]
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['isin'], types=[torch.float32], shape=(rows, 1))
            elif op.op_type == 'isin':
                schema_in = input_schemas[0]
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['isin'], types=[torch.float32], shape=(rows, 1))
            elif op.op_type == 'rolling':
                return input_schemas[0]
            elif op.op_type == 'rolling':
                return input_schemas[0]
            elif op.op_type in ['fillna', 'interpolate']:
                return input_schemas[0]
            elif op.op_type in ['fillna', 'interpolate']:
                return input_schemas[0]
            elif op.op_type == 'pivot_table':
                return ps.Schema(columns=[], types=[], shape=(None, None))
            elif op.op_type == 'merge':
                if len(input_schemas) >= 2:
                    left = input_schemas[0]
                    right = input_schemas[1]
                    how = op.params.get('how', 'inner')
                    new_cols = []
                    new_types = []
                    if left and left.columns:
                        new_cols.extend(left.columns)
                        new_types.extend(left.types if left.types else [torch.float32] * len(left.columns))
                    elif left and left.shape:
                        new_cols.extend([f'c{i}' for i in range(left.shape[1])])
                        new_types.extend([torch.float32] * left.shape[1])
                    if how == 'left_anti':
                        pass
                    elif right and right.columns:
                        for i, c in enumerate(right.columns):
                            if c in new_cols:
                                new_cols.append(f'{c}_y')
                            else:
                                new_cols.append(c)
                            t = right.types[i] if right.types else torch.float32
                            new_types.append(t)
                    return ps.Schema(columns=new_cols, types=new_types, shape=(None, len(new_cols)))
            elif op.op_type == 'soft_merge':
                left = input_schemas[0]
                right = input_schemas[1]
                params = op.params or {}
                b_cols = params.get('blend_cols')
                r_alias = params.get('right_alias')
                suff = f'_{r_alias}' if r_alias else '_soft'
                new_cols = []
                new_types = []
                if left:
                    new_cols.extend(left.columns)
                    new_types.extend(left.types)
                if right:
                    seen = set(new_cols)
                    iter_pairs = zip(right.columns, right.types)
                    if b_cols is not None:
                        b_set = set(b_cols)
                        iter_pairs = [(c, t) for c, t in iter_pairs if c in b_set]
                    for c, t in iter_pairs:
                        tc = c if c not in seen else f'{c}{suff}'
                        while tc in seen:
                            tc = f'{tc}_r'
                        seen.add(tc)
                        new_cols.append(tc)
                        new_types.append(t)
                rows = left.shape[0] if left and left.shape else None
                b_idx = params.get('blend_indices')
                r_w = len(b_idx) if b_idx is not None else (right.shape[1] if right and right.shape and len(right.shape) > 1 else len(new_cols) - (len(left.columns) if left else 0))
                l_w = left.shape[1] if left and left.shape and len(left.shape) > 1 else (len(left.columns) if left else 0)
                return ps.Schema(columns=new_cols, types=new_types, shape=(rows, l_w + r_w))
            elif op.op_type == 'hard_merge':
                left = input_schemas[0]
                right = input_schemas[1]
                new_cols = []
                new_types = []
                if left:
                    new_cols.extend(left.columns)
                    new_types.extend(left.types)
                if right:
                    for c, t in zip(right.columns, right.types):
                        new_cols.append(f'soft_{c}')
                        new_types.append(t)
                rows = left.shape[0] if left and left.shape else None
                return ps.Schema(columns=new_cols, types=new_types, shape=(rows, len(new_cols)))
            elif op.op_type == 'argsort':
                schema_in = input_schemas[0]
                rows = schema_in.shape[0] if schema_in and schema_in.shape else None
                return ps.Schema(columns=['indices'], types=[torch.int64], shape=(rows, 1))
            elif op.op_type == 'take':
                schema_self = input_schemas[0]
                if schema_self:
                    return ps.Schema(columns=schema_self.columns, types=schema_self.types, shape=schema_self.shape)
                return ps.Schema(columns=[], types=[], shape=None)
            elif op.op_type == 'embedding':
                schema_in = input_schemas[0]
                dim = op.params.get('dim', 1)
                col = op.params.get('col', 'emb')
                new_shape = None
                if schema_in and schema_in.shape:
                    new_shape = (schema_in.shape[0], dim)
                new_cols = [f'{col}_{i}' for i in range(dim)]
                new_types = [torch.float32] * dim
                return ps.Schema(columns=new_cols, types=new_types, shape=new_shape)
            return super().compute_schema(op, input_schemas)

        @classmethod
        def from_dataloader(cls, loader, ctx: ps.CTX=None, tensor_idx: int=0, id: str=None, **kwargs) -> DataFrame:
            """
            Create a DataFrame by inferring schema from a PyTorch DataLoader.
            
            Args:
                loader: The PyTorch DataLoader.
                ctx: The SSA Context.
                tensor_idx: Index of the tensor in the batch tuple (default 0 for inputs).
                id: Optional symbolic ID for the DataFrame.
            """
            if ctx is None:
                ctx = ps.CTX()
            try:
                batch = next(iter(loader))
            except StopIteration:
                raise ValueError('DataLoader is empty, cannot infer schema.')
            if isinstance(batch, (list, tuple)):
                if tensor_idx >= len(batch):
                    raise ValueError(f'Batch has {len(batch)} elements, but tensor_idx={tensor_idx} requested.')
                data = batch[tensor_idx]
            else:
                data = batch
            if not isinstance(data, torch.Tensor):
                raise ValueError(f'Expected torch.Tensor from loader, got {type(data)}')
            if data.ndim < 2:
                raise ValueError('Data tensor must be at least 2D (Batch, Features) to infer schema.')
            num_features = data.shape[1]
            cols = [f'x{i}' for i in range(num_features)]
            types = [data.dtype] * num_features
            return cls(ctx=ctx, cols=cols, types=types, shape=data.shape, id=id, **kwargs)

        def to_pandas(self, data: Optional[torch.Tensor]=None) -> pd.DataFrame:
            """Convert a materialized tensor result back to a Pandas DataFrame using column metadata."""
            if data is None:
                data = self.to_tensor()
            df_dict = {}
            curr_idx = 0
            one_hot_groups = self.metadata.get('one_hot_groups', {})
            processed_cols = set()
            for i, col in enumerate(self.cols):
                if i < data.shape[1]:
                    val = data[:, i].detach().cpu().numpy()
                    mappings = self.metadata.get('string_mappings', {})
                    if col in mappings and mappings[col]:
                        m = mappings[col]
                        m_len = len(m)
                        m_arr = np.empty(m_len + 1, dtype=object)
                        m_arr[0] = None
                        m_arr[1:] = m
                        finite = np.isfinite(val)
                        idx = np.zeros(val.shape, dtype=np.int64)
                        if finite.any():
                            r = np.rint(val[finite]).astype(np.int64) - 1
                            idx[finite] = np.where((r >= 0) & (r < m_len), r + 1, 0)
                        df_dict[col] = m_arr[idx]
                    else:
                        df_dict[col] = val
            return pd.DataFrame(df_dict)

        def to_csv(self, path: str, data: torch.Tensor, **kwargs):
            self.to_pandas(data).to_csv(path, index=False, **kwargs)

        def to_excel(self, path: str, data: torch.Tensor, **kwargs):
            self.to_pandas(data).to_excel(path, index=False, **kwargs)

        def to_pickle(self, path: str, data: torch.Tensor, **kwargs):
            self.to_pandas(data).to_pickle(path, **kwargs)

        def transpose(self, dim0=0, dim1=1) -> 'DataFrame':
            new_shape = None
            new_cols = self.cols
            if self.shape and len(self.shape) >= 2:
                new_shape = list(self.shape)
                new_shape[dim0], new_shape[dim1] = (new_shape[dim1], new_shape[dim0])
                new_shape = tuple(new_shape)
                if self.cols and len(self.cols) != new_shape[-1]:
                    new_cols = [f'{self.db_name}_t{i}' for i in range(new_shape[-1])]
            node = ps.IRNode(target_id=self.ctx.get_next_id(), op_type='transpose', func_name='torch.transpose', inputs=[self.id], params={'dim0': dim0, 'dim1': dim1, 'shape': new_shape})
            self.ctx.register_node(node)
            return DataFrame(ctx=self.ctx, cols=new_cols, types=[torch.float32]*len(new_cols) if new_cols else self.types, db_name=node.target_id, prev_ops=node, id=node.target_id, shape=new_shape)

        def squeeze(self, dim: int) -> 'DataFrame':
            new_shape = list(self.shape) if self.shape else None
            if new_shape and dim < len(new_shape) and (new_shape[dim] == 1):
                new_shape.pop(dim)
            new_shape = tuple(new_shape) if new_shape else None
            node = ps.IRNode(target_id=self.ctx.get_next_id(), op_type='squeeze', func_name='torch.squeeze', inputs=[self.id], params={'dim': dim})
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=node.target_id, prev_ops=node, id=node.target_id, shape=new_shape)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            if hasattr(self, '_data_tensor') and self._data_tensor is not None:
                res._data_tensor = self._data_tensor.squeeze(dim)
            if hasattr(self, '_dictionary'):
                res._dictionary = self._dictionary
            if hasattr(self, '_mask_tensor'):
                res._mask_tensor = self._mask_tensor
            return res

        def _slice_channels(self, idxs: list[int], as_series: bool) -> Union['DataFrame', 'Series']:
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            cols_idx_str = ', '.join(str(i) for i in idxs)
            node = ps.IRNode(
                target_id=_new_id,
                op_type='select',
                func_name='select',
                inputs=[self.id],
                params={'cols_idx': cols_idx_str},
            )
            base_c = self.cols[0] if getattr(self, 'cols', None) else 'c'
            base_t = self.types[0] if getattr(self, 'types', None) else torch.float32
            out_cols = [f'{base_c}_{i}' for i in idxs]
            out_types = [base_t] * len(idxs)
            out_shape = (
                (self.shape[0], len(idxs))
                if (getattr(self, 'shape', None) and len(self.shape) >= 1)
                else None
            )
            cls = Series if as_series else DataFrame
            res = cls(
                ctx=self.ctx,
                cols=out_cols,
                types=out_types,
                db_name=self.db_name,
                prev_ops=node,
                id=_new_id,
                shape=out_shape,
            )
            res._col_widths = {c: 1 for c in out_cols}
            if hasattr(self, '_data_tensor') and self._data_tensor is not None:
                res._data_tensor = self._data_tensor[:, idxs]
            return res

        def __getitem__(self, key: Union[int, str, list[str], tuple, slice, bool]) -> Union['DataFrame', 'Series', torch.Tensor]:
            if isinstance(key, bool):
                # Filter rows by boolean literal
                if key:
                    return self
                else:
                    return self.hard_filter(threshold=2.0) # Always false, threshold > 1.0

            if isinstance(key, tuple):
                if len(key) == 2:
                    if (key[0] is Ellipsis) or (isinstance(key[0], slice) and key[0] == slice(None)):
                        if isinstance(key[1], int):
                            return self[key[1]]
                        if isinstance(key[1], list):
                            if all((isinstance(k, int) for k in key[1])):
                                return self.iloc(key[1])
                            elif all((isinstance(k, str) for k in key[1])):
                                return self.select(cols=key[1])
                        elif isinstance(key[1], slice):
                            col_slice = key[1]
                            width = _infer_df_width(self)
                            if len(self.cols) == 1 and width > 1:
                                idxs = list(range(*col_slice.indices(width)))
                                if not idxs:
                                    raise IndexError(f"Empty channel slice {col_slice} for width {width}")
                                return self._slice_channels(idxs, as_series=(len(idxs) == 1))
                            cols = self.cols[col_slice]
                            return self.select(cols=cols)

            if isinstance(key, int):
                width = _infer_df_width(self)
                if len(self.cols) == 1 and width > 1:
                    k = key + width if key < 0 else key
                    if k < 0 or k >= width:
                        raise IndexError(f"Column index {key} out of bounds for channel width {width}")
                    return self._slice_channels([k], as_series=True)
                if key < 0 or key >= len(self.cols):
                    raise IndexError(f"Column index {key} out of bounds for DataFrame with {len(self.cols)} columns")
                key = self.cols[key]

            if isinstance(key, str):
                if key not in self.cols:
                    matches = [c for c in self.cols if c == key or c.startswith(f'{key}_')]
                    if not matches:
                        import re
                        norm_target = re.sub(r'[^a-zA-Z0-9_]', '', key.lower())
                        for c in self.cols:
                            if re.sub(r'[^a-zA-Z0-9_]', '', c.lower()) == norm_target:
                                matches = [c]
                                break
                    if matches:
                        return self.select(cols=matches)
                cols_to_select = [key]
                ret = self.select(cols=cols_to_select)
                ret = ret.squeeze(1)
                series_obj = Series(ctx=ret.ctx, cols=ret.cols, types=ret.types, db_name=ret.db_name, prev_ops=ret.prev_ops, id=ret.id, shape=ret.shape if hasattr(ret, 'shape') and ret.shape else (self.shape[0], 1) if self.shape else None)
                if hasattr(self, '_data_tensor'):
                    indices = [self.cols.index(c) for c in cols_to_select if c in self.cols]
                    if len(indices) == len(cols_to_select):
                        series_obj._data_tensor = self._data_tensor[:, indices]
                elif hasattr(self, '_values_cache'):
                    series_obj._values_cache = {c: self._values_cache[c] for c in cols_to_select if c in self._values_cache}
                series_obj.metadata = getattr(ret, 'metadata', {}).copy()
                # print(f'DEBUG __getitem__ returned series_obj metadata: {series_obj.metadata}')
                series_obj._col_meta = getattr(ret, '_col_meta', {}).copy()
                if getattr(ret, '_col_widths', None):
                    series_obj._col_widths = ret._col_widths.copy()
                if hasattr(ret, '_mask_tensor'):
                    series_obj._mask_tensor = ret._mask_tensor
                elif hasattr(self, '_mask_tensor'):
                    series_obj._mask_tensor = self._mask_tensor
                return series_obj
            elif isinstance(key, (Series, DataFrame, torch.Tensor)):
                mask_data = None
                if isinstance(key, torch.Tensor):
                    mask_data = key
                elif hasattr(key, '_data_tensor'):
                    mask_data = key._data_tensor
                elif hasattr(key, 'values'):
                    mask_data = key.values
                if mask_data is not None:
                    if mask_data.dim() > 1:
                        mask_data = mask_data.squeeze()
                    bool_mask = mask_data > 0
                    res = self.soft_filter(key)
                    if self._mask_tensor is not None:
                        res._mask_tensor = self._mask_tensor & bool_mask
                    else:
                        res._mask_tensor = bool_mask
                    if hasattr(self, '_data_tensor'):
                        res._data_tensor = self._data_tensor
                        res.shape = res._data_tensor[res._mask_tensor].shape
                    return res
                return self.soft_filter(key)
            elif isinstance(key, slice):
                _new_id = self.ctx.get_next_id()
                self.mk_node(_new_id)
                new_shape = None
                if self.shape and len(self.shape) > 0:
                    start, stop, step = key.indices(self.shape[0])
                    slice_len = max(0, (stop - start + (step - (1 if step > 0 else -1))) // step)
                    new_shape = (slice_len, *self.shape[1:])
                ret = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='slice_rows', func_name='slice_rows', inputs=[self.id], params={'start': key.start, 'end': key.stop, 'step': key.step}), id=_new_id, shape=new_shape)
                if hasattr(self, '_data_tensor') and self._data_tensor is not None:
                    ret._data_tensor = self._data_tensor[key]
                    ret.shape = ret._data_tensor.shape
                return self._propagate_metadata_to(ret)
            else:
                ret = self.select(cols=key)
                if hasattr(self, '_data_tensor'):
                    indices = [self.cols.index(c) for c in key if c in self.cols]
                    if len(indices) == len(key):
                        ret._data_tensor = self._data_tensor[:, indices]
                return ret

        def dot_join(self, other: DataFrame, fx=None, on_left=None, on_right=None, **kwargs) -> DataFrame:
            """
            Universal Join / Tensor Contraction primitive.
            
            Args:
                other: The DataFrame (Tensor) to join with.
                fx: A lambda function `lambda x, y: ...` defining the relationship.
                on_left: List of columns to join on (left table). Implicitly slices the table.
                on_right: List of columns to join on (right table).
            """
            left_op = self
            right_op = other
            if on_left and on_right:
                left_cols = [on_left] if isinstance(on_left, str) else on_left
                right_cols = [on_right] if isinstance(on_right, str) else on_right
                for lc, rc in zip(left_cols, right_cols):
                    sid_left = getattr(self, 'metadata', {}).get('source_ids', {}).get(lc)
                    sid_right = getattr(other, 'metadata', {}).get('source_ids', {}).get(rc)
                    if sid_left and sid_right and (sid_left != sid_right):
                        raise ValueError(f'Source ID mismatch: {lc} ({sid_left}) vs {rc} ({sid_right})')
            if on_left:
                left_op = self[on_left]
            if on_right:
                right_op = other[on_right]

            # Security/shape safety guard: fail fast before runtime when contraction dimensions mismatch.
            def _effective_width(df_obj):
                cw = getattr(df_obj, '_col_widths', None)
                if cw and getattr(df_obj, 'cols', None):
                    return sum(int(cw.get(c, 1)) for c in df_obj.cols)
                sh = getattr(df_obj, 'shape', None)
                if sh and len(sh) >= 2 and sh[-1] is not None:
                    return int(sh[-1])
                if getattr(df_obj, 'cols', None):
                    return len(df_obj.cols)
                return None

            lw = _effective_width(left_op)
            rw = _effective_width(right_op)
            if lw is not None and rw is not None and lw != rw:
                raise ValueError(f"DOT JOIN key width mismatch: left keys have width {lw}, right keys have width {rw}.")

            if fx is None:
                return left_op.__matmul__(right_op.transpose(0, 1))

            class Tracer:

                def __init__(self, op, left=None, right=None, val=None):
                    self.op = op
                    self.left = left
                    self.right = right
                    self.val = val

                def __getitem__(self, key):
                    if isinstance(key, str):
                        return Tracer('getitem', self, key, val=self.val[key] if self.val is not None else None)
                    return Tracer('getitem', self, key)

                def __add__(self, other):
                    return Tracer('add', self, other)

                def __mul__(self, other):
                    return Tracer('mul', self, other)

                def __sub__(self, other):
                    return Tracer('sub', self, other)

                def __rsub__(self, other):
                    return Tracer('sub', other, self)

                def __truediv__(self, other):
                    return Tracer('div', self, other)

                def __pow__(self, other):
                    return Tracer('pow', self, other)

                def __abs__(self):
                    return Tracer('abs', self)

                def __neg__(self):
                    return Tracer('neg', self)

                def __radd__(self, other):
                    return Tracer('add', other, self)

                def __rmul__(self, other):
                    return Tracer('mul', other, self)
            t_left = Tracer('input', val=left_op)
            t_right = Tracer('input', val=right_op)
            t1 = Tracer('x')
            t2 = Tracer('y')
            try:
                res = fx(t1, t2)
            except Exception as e:
                if 'pp' in str(e):
                    raise ValueError(f'dot_join tracing failed. Error: {e}')
                raise e

            def is_matmul_term(node):
                if isinstance(node, Tracer) and node.op == 'mul':
                    pass
                else:
                    return False

                def get_root(n):
                    if isinstance(n, Tracer) and n.op == 'getitem':
                        return get_root(n.left)
                    if isinstance(n, Tracer):
                        return n.op
                    return None
                l, r = (get_root(node.left), get_root(node.right))
                return l == 'x' and r == 'y' or (l == 'y' and r == 'x')
            current = res
            bias = None
            is_sum_of_muls = False
            top_ops = []
            stack = [res]
            for _solidthon_iter in range(100000):
                if not stack:
                    break
                node = stack.pop()
                if isinstance(node, Tracer) and node.op == 'add':
                    stack.append(node.right)
                    stack.append(node.left)
                else:
                    top_ops.append(node)
            else:
                raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
            matmul_terms = 0
            bias_terms = []
            for term in top_ops:
                if is_matmul_term(term):
                    matmul_terms += 1
                else:
                    bias_terms.append(term)
            if matmul_terms > 0:
                if bias_terms:
                    found_bias = None
                    for b in bias_terms:
                        if not isinstance(b, Tracer):
                            found_bias = b
                            break
                    if found_bias is not None:
                        return addmm(found_bias, left_op, right_op.transpose(0, 1))
                    else:
                        pass
                return left_op.__matmul__(right_op.transpose(0, 1))
            if res.op == 'pow':
                base = res.left
                exponent = res.right if res.val is None else res.val
                if base.op == 'sub' and exponent == 2:
                    if base.left.op == 'x' and base.right.op == 'y' or (base.left.op == 'y' and base.right.op == 'x'):
                        return left_op.variadic_op('sq_l2_dist', right_op)
                if base.op == 'abs':
                    inner = base.left
                    if inner.op == 'sub' and exponent == 2:
                        return left_op.variadic_op('sq_l2_dist', right_op)
            if res.op == 'abs':
                if res.left.op == 'sub':
                    return left_op.variadic_op('l1_dist', right_op)
            raise NotImplementedError(f'Unknown dot_join kernel pattern: {res.op}. Currently supported: x*y (matmul), (x-y)**2 (sq_l2_dist).')

        def rename(self, columns: Union[dict, list, str]) -> 'DataFrame':
            if isinstance(columns, list):
                if len(columns) != len(self.cols):
                    raise ValueError('Length mismatch')
                new_cols = columns
            elif isinstance(columns, str):
                if len(self.cols) == 1:
                    new_cols = [columns]
                else:
                    new_cols = [f'{columns}_{i}' for i in range(len(self.cols))]
            else:
                new_cols = [columns.get(c, c) for c in self.cols]
            res = self.__class__(ctx=self.ctx, cols=new_cols, types=self.types, db_name=self.db_name, prev_ops=self.prev_ops, id=self.id)
            res.metadata = {'string_mappings': {}, 'one_hot_groups': {}, 'embeddings_needed': [], 'source_ids': {}, 'original_dtypes': {}}
            old_metadata = getattr(self, 'metadata', {})
            for old_c, new_c in zip(self.cols, new_cols):
                if old_c in old_metadata.get('string_mappings', {}):
                    res.metadata['string_mappings'][new_c] = old_metadata['string_mappings'][old_c]
                if old_c in old_metadata.get('one_hot_groups', {}):
                    res.metadata['one_hot_groups'][new_c] = old_metadata['one_hot_groups'][old_c]
                if old_c in old_metadata.get('source_ids', {}):
                    res.metadata['source_ids'][new_c] = old_metadata['source_ids'][old_c]
                if old_c in old_metadata.get('original_dtypes', {}):
                    res.metadata['original_dtypes'][new_c] = old_metadata['original_dtypes'][old_c]
            emb_needed = old_metadata.get('embeddings_needed', [])
            res.metadata['embeddings_needed'] = [new_cols[self.cols.index(c)] if c in self.cols else c for c in emb_needed]
            res._col_meta = {}
            old_col_meta = getattr(self, '_col_meta', {})
            for old_c, new_c in zip(self.cols, new_cols):
                if old_c in old_col_meta:
                    res._col_meta[new_c] = old_col_meta[old_c].copy()
            if hasattr(self, '_data_tensor'):
                res._data_tensor = self._data_tensor
            if hasattr(self, '_mask_tensor'):
                res._mask_tensor = self._mask_tensor
            return res

        def info(self, buf=None):
            import sys
            if buf is None:
                buf = sys.stdout
            try:
                t = self.to_tensor()
                num_entries = t.shape[0]
                mem_bytes = t.element_size() * t.nelement()
                non_null = num_entries
            except Exception:
                num_entries = 'Unknown'
                mem_bytes = 'Unknown'
                non_null = 'Unknown'
            buf.write(f"<class '{self.__class__.__module__}.{self.__class__.__name__}'> (SSA ID: {self.id})\n")
            if isinstance(num_entries, int):
                buf.write(f'RangeIndex: {num_entries} entries, 0 to {num_entries - 1}\n')
            else:
                buf.write(f'RangeIndex: Unknown entries\n')
            buf.write(f'Data columns (total {len(self.cols)} columns):\n')
            buf.write(' #   Column      Non-Null Count  Dtype\n')
            buf.write('---  ------      --------------  -----\n')
            dtype_counts = {}
            for i, c in enumerate(self.cols):
                orig_dt = self.metadata.get('original_dtypes', {}).get(c)
                dt = orig_dt if orig_dt else str(self.types[i])
                count_str = f'{non_null} non-null' if isinstance(non_null, int) else 'Unknown non-null'
                buf.write(f' {i:<3} {c:<11} {count_str:<15} {dt}\n')
                dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            dtype_str = ', '.join((f'{dt}({count})' for dt, count in dtype_counts.items()))
            buf.write(f'dtypes: {dtype_str}\n')
            if isinstance(mem_bytes, int):
                buf.write(f'memory usage: {mem_bytes} bytes\n')
            else:
                buf.write(f'memory usage: Unknown\n')

        def get_embeddings(self, col: str):
            """
            Extracts the PyTorch nn.Embedding generated for a given string column.
            """
            if col not in self.cols:
                raise ValueError(f"Column '{col}' not found in DataFrame.")
            orig_dt = self.metadata.get('original_dtypes', {}).get(col)
            if orig_dt != 'string':
                raise ValueError(f"Column '{col}' is not a string column. No embeddings are generated for it.")
            try:
                self.to_tensor()
            except Exception:
                pass
            import torch.nn as nn
            source_id = self.metadata.get('source_ids', {}).get(col)
            if not hasattr(self.ctx, 'shared_embeddings'):
                self.ctx.shared_embeddings = {}
            if source_id and source_id in self.ctx.shared_embeddings:
                mock_emb = self.ctx.shared_embeddings[source_id]
            else:
                print(f"Warning: nn.Embedding for '{col}' not natively found in PyTorch model. Returning mock for demo purposes.")
                vocab_size = len(self.metadata.get('string_mappings', {}).get(col, []))
                if vocab_size == 0:
                    vocab_size = 100
                mock_emb = nn.Embedding(vocab_size + 1, 8, padding_idx=0)
                if source_id:
                    self.ctx.shared_embeddings[source_id] = mock_emb
            idx = self.cols.index(col)
            input_tensor = self._data_tensor[:, idx].long()
            return mock_emb(input_tensor)

        def soft_filter(self, mask: Union[float, 'DataFrame'], preserve_cols=None) -> 'DataFrame':
            orig_dtypes = getattr(self, 'metadata', {}).get('original_dtypes', {}) if hasattr(self, 'metadata') else {}
            preserve_set = set(preserve_cols or ())
            scale_mask = None
            if self.cols and (preserve_set or any(orig_dtypes.get(c) in ('string', 'bool') for c in self.cols)):
                cw = getattr(self, '_col_widths', {}) or {}
                mask_vec = []
                any_preserved = False
                for c in self.cols:
                    w_c = int(cw.get(c, 1))
                    is_pres = (c in preserve_set) or (orig_dtypes.get(c) in ('string', 'bool'))
                    if is_pres:
                        any_preserved = True
                    mask_vec.extend([0.0 if is_pres else 1.0] * w_c)
                if any_preserved:
                    scale_mask = mask_vec
            res = super().soft_filter(mask, scale_mask=scale_mask)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def soft_if(self, true_val, false_val=0.0, is_margin: bool=False, tau: float=1.0) -> DataFrame:
            res = super().soft_if(true_val, false_val=false_val, is_margin=is_margin, tau=tau)
            n_rows = self.shape[0] if (getattr(self, 'shape', None) and len(self.shape) >= 1) else None
            out_w = 1
            out_cw = None
            for b in (true_val, false_val):
                if isinstance(b, DataFrame):
                    if getattr(b, 'shape', None) and len(b.shape) >= 1 and b.shape[0] is not None:
                        if n_rows is None or (n_rows == 1 and b.shape[0] > 1):
                            n_rows = b.shape[0]
                    b_cw = getattr(b, '_col_widths', None)
                    bw = sum(b_cw.values()) if b_cw else (b.shape[1] if getattr(b, 'shape', None) and len(b.shape) >= 2 else len(b.cols or []) or 1)
                    if bw >= out_w:
                        out_w = bw
                        if b_cw:
                            out_cw = b_cw.copy()
            if out_cw:
                res._col_widths = out_cw
            else:
                res._col_widths = {res.cols[0]: out_w} if res.cols else {}
            if n_rows is not None or out_w > 0:
                res.shape = (n_rows, out_w)
            return res

        def soft_case(self, cond_scores: list, branch_values: list, norm: str='entmax15', alpha=None, is_theta: bool=True, n_iter: int=20) -> DataFrame:
            res = super().soft_case(cond_scores, branch_values, norm=norm, alpha=alpha, is_theta=is_theta, n_iter=n_iter)
            n_rows = None
            for item in list(cond_scores) + list(branch_values):
                if isinstance(item, DataFrame) and getattr(item, 'shape', None) and len(item.shape) >= 1 and item.shape[0] is not None:
                    if n_rows is None or (n_rows == 1 and item.shape[0] > 1):
                        n_rows = item.shape[0]
            out_w = 1
            out_cw = None
            for v in branch_values:
                if isinstance(v, DataFrame):
                    v_cw = getattr(v, '_col_widths', None)
                    vw = sum(v_cw.values()) if v_cw else (v.shape[1] if getattr(v, 'shape', None) and len(v.shape) >= 2 else len(v.cols or []) or 1)
                    if vw >= out_w:
                        out_w = vw
                        if v_cw:
                            out_cw = v_cw.copy()
            if out_cw:
                res._col_widths = out_cw
            else:
                res._col_widths = {res.cols[0]: out_w} if res.cols else {}
            if n_rows is not None or out_w > 0:
                res.shape = (n_rows, out_w)
            return res

        def soft_merge(
            self,
            other: DataFrame,
            weights: Union[torch.Tensor, DataFrame],
            softmax_dim: Union[int, None] = None,
            right_keys: Union[torch.Tensor, DataFrame, None] = None,
            metric: str = 'precomputed',
            norm: Union[str, None] = None,
            alpha: Union[float, torch.Tensor, DataFrame, None] = None,
            is_theta: bool = True,
            dim: int = -1,
            right_alias: Union[str, None] = None,
            filter_strings: bool = True,
            scale_by_dk: bool = False,
            expose_score: bool = False,
            blend_right: bool = True,
            score_col: Union[str, None] = None,
        ) -> DataFrame:
            orig_dtypes = getattr(other, 'metadata', {}).get('original_dtypes', {}) if hasattr(other, 'metadata') else {}
            r_cw = getattr(other, '_col_widths', {}) or {}
            blend_cols = []
            blend_indices = []
            offset = 0
            if blend_right:
                for c in (other.cols or []):
                    w_c = int(r_cw.get(c, 1))
                    if not (filter_strings and orig_dtypes.get(c) == 'string'):
                        blend_cols.append(c)
                        blend_indices.extend(range(offset, offset + w_c))
                    offset += w_c
                if filter_strings and not blend_cols and other.cols:
                    raise ValueError(f"SOFT JOIN right table '{getattr(other, 'db_name', 'other')}' has no numeric/embedded columns to blend.")
                eff_indices = None if (blend_indices and len(blend_indices) == offset) else (blend_indices if blend_cols else None)
            else:
                eff_indices = None
            score_width = other.shape[0] if (expose_score and getattr(other, 'shape', None) and len(other.shape) >= 1 and other.shape[0] is not None) else None
            res = super().soft_merge(
                other,
                weights,
                softmax_dim=softmax_dim,
                right_keys=right_keys,
                metric=metric,
                norm=norm,
                alpha=alpha,
                is_theta=is_theta,
                dim=dim,
                right_alias=right_alias,
                blend_cols=blend_cols if blend_right else [],
                blend_indices=eff_indices,
                scale_by_dk=scale_by_dk,
                expose_score=expose_score,
                blend_right=blend_right,
                score_width=score_width,
                score_col=score_col,
            )
            if res.prev_ops is not None and res.prev_ops.params is not None:
                res.prev_ops.params['right_alias'] = right_alias
                res.prev_ops.params['blend_cols'] = blend_cols if blend_right else []

            l_cw = getattr(self, '_col_widths', {}) or {}
            merged_cw = {}
            for c in (self.cols or []):
                merged_cw[c] = int(l_cw.get(c, 1))
            l_len = len(self.cols or [])
            if blend_right:
                src_r_cols = blend_cols if blend_cols else list(other.cols or [])
                for orig_c, dst_c in zip(src_r_cols, res.cols[l_len:l_len + len(src_r_cols)]):
                    merged_cw[dst_c] = int(r_cw.get(orig_c, 1))
            if expose_score:
                score_c = score_col or '__score__'
                if score_c not in res.cols and res.cols:
                    score_c = res.cols[-1]
                merged_cw[score_c] = int(score_width) if score_width else 1
            res._col_widths = merged_cw

            l_rows = self.shape[0] if (getattr(self, 'shape', None) and len(self.shape) >= 1) else None
            total_w = sum(merged_cw.get(c, 1) for c in res.cols)
            if l_rows is not None or total_w > 0:
                res.shape = (l_rows, total_w)
            return res

        def unary_op(self, fx: str, **kwargs) -> DataFrame:
            res = super().unary_op(fx, **kwargs)
            if getattr(self, 'shape', None) is not None:
                res.shape = self.shape
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def hard_filter(self, threshold: float=0.5) -> 'DataFrame':
            res = super().hard_filter(threshold)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def filter_rows(self, mask: 'DataFrame') -> 'DataFrame':
            """
            Physically filters rows based on a boolean mask by using PyTorch boolean indexing.
            This operation is non-differentiable if shape changes dynamically, but suitable for SQL WHERE clauses.
            """
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='filter_rows', func_name='filter_rows', inputs=[self.id, mask.id], params={}), id=_new_id)
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def like(self, pattern: str, escape_char: str = None) -> 'DataFrame':
            """
            Implements SQL LIKE operator using GPU-native dictionary matching.
            Evaluates pattern against vocabulary pre-graph, then injects torch.isin.
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            from .like_engine import evaluate_like
            import torch
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            # evaluate_like returns 0-indexed indices into mappings list
            # Pandas cat.codes are also 0-indexed (matching mappings), -1 for NaN
            matching_indices = evaluate_like(mappings, pattern, escape_char=escape_char)
            matching_indices = [idx + 1 for idx in matching_indices]
            
            _new_id = self.ctx.get_next_id()
            
            if not matching_indices:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({matching_indices}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def ilike(self, pattern: str, escape_char: str = None) -> 'DataFrame':
            """
            Implements SQL ILIKE operator using GPU-native dictionary matching.
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            from .like_engine import evaluate_like
            import torch
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            # case insensitive evaluation
            lower_mappings = [m.lower() for m in mappings]
            matching_indices = evaluate_like(lower_mappings, pattern.lower(), escape_char=escape_char)
            matching_indices = [idx + 1 for idx in matching_indices]
            
            _new_id = self.ctx.get_next_id()
            
            if not matching_indices:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({matching_indices}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def not_ilike(self, pattern: str, escape_char: str = None) -> 'DataFrame':
            """
            Implements SQL NOT ILIKE. Inverts the ILIKE boolean mask.
            NaN/NULL entries (cat.codes == -1) remain False.
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            from .like_engine import evaluate_like
            import torch
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            lower_mappings = [m.lower() for m in mappings]
            matching_indices = evaluate_like(lower_mappings, pattern.lower(), escape_char=escape_char)
            
            # NOT ILIKE = all valid indices EXCEPT matching ones
            all_indices = set(range(len(mappings)))
            matching_set = set(matching_indices)
            not_matching = [idx + 1 for idx in sorted(all_indices - matching_set)]
            
            _new_id = self.ctx.get_next_id()
            
            if not not_matching:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({not_matching}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res


        def not_like(self, pattern: str, escape_char: str = None) -> 'DataFrame':
            """
            Implements SQL NOT LIKE. Inverts the LIKE boolean mask.
            NaN/NULL entries (cat.codes == -1) remain False.
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            from .like_engine import evaluate_like
            import torch
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            matching_indices = evaluate_like(mappings, pattern, escape_char=escape_char)
            
            # NOT LIKE = all valid indices EXCEPT matching ones
            # Also exclude -1 (NaN) — those remain False
            all_indices = set(range(len(mappings)))
            matching_set = set(matching_indices)
            not_matching = [idx + 1 for idx in sorted(all_indices - matching_set)]
            _new_id = self.ctx.get_next_id()
            
            if not not_matching:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({not_matching}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def regexp_like(self, pattern: str, case_sensitive: bool = True) -> 'DataFrame':
            """
            Implements Regex matching using CPU-side dictionary evaluation (Tier 1).
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            import torch
            import re
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            flags = 0 if case_sensitive else re.IGNORECASE
            regex = re.compile(pattern, flags)
            
            matching_indices = []
            for i, s in enumerate(mappings):
                if regex.search(s):
                    matching_indices.append(i + 1)
            
            _new_id = self.ctx.get_next_id()
            
            if not matching_indices:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({matching_indices}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res

        def regexp_ilike(self, pattern: str) -> 'DataFrame':
            return self.regexp_like(pattern, case_sensitive=False)

        def not_regexp_like(self, pattern: str, case_sensitive: bool = True) -> 'DataFrame':
            """
            Implements NOT Regex matching.
            """
            if not getattr(self, 'metadata', None) or 'string_mappings' not in self.metadata:
                import torch
                _new_id = self.ctx.get_next_id()
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res

            import torch
            import re
            
            col_name = self.cols[0]
            mappings = self.metadata['string_mappings'].get(col_name, [])
            
            flags = 0 if case_sensitive else re.IGNORECASE
            regex = re.compile(pattern, flags)
            
            matching_indices = []
            for i, s in enumerate(mappings):
                if regex.search(s):
                    matching_indices.append(i + 1)
            
            all_indices = set(range(len(mappings)))
            matching_set = set(idx - 1 for idx in matching_indices) # 0-indexed for set subtraction
            not_matching = [idx + 1 for idx in sorted(all_indices - matching_set)]
            
            _new_id = self.ctx.get_next_id()
            
            if not not_matching:
                node = ps.IRNode(target_id=_new_id, op_type='variadic_op', 
                                 func_name='torch.zeros_like', inputs=[self.id], params={})
                self.ctx.register_node(node)
                res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                     cols=self.cols, types=[torch.float32])
                res.metadata = getattr(self, 'metadata', {}).copy()
                return res
            
            tensor_str = f"torch.tensor({not_matching}, dtype=torch.float32, device={self.id}.device)"
            node = ps.IRNode(
                target_id=_new_id, op_type='variadic_op', func_name='torch.isin',
                inputs=[self.id], params={'test_elements': tensor_str}
            )
            self.ctx.register_node(node)
            res = self.__class__(ctx=self.ctx, id=_new_id, prev_ops=node, 
                                 cols=self.cols, types=[torch.float32])
            res.metadata = getattr(self, 'metadata', {}).copy()
            return res


        def similar(self, other: Union[str, 'DataFrame'], weight: Union[float, None]=None, context: Union[str, None]=None, hard_threshold: Union[float, None]=None) -> 'DataFrame':
            """Computes a soft similarity score between this DataFrame and a target, simulating LLM fuzzy matching."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            params = {}
            if weight is not None:
                params['weight'] = weight
            if context is not None:
                params['context'] = context
            if hard_threshold is not None:
                params['hard_threshold'] = hard_threshold
            inputs = [self.id]
            if isinstance(other, DataFrame):
                inputs.append(other.id)
            else:
                params['target_str'] = str(other)
            return self.__class__(ctx=self.ctx, cols=['similarity_score'], types=[torch.float32], db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='similar', func_name='similar', inputs=inputs, params=params), id=_new_id)

        def around(self, other: Union[str, 'DataFrame'], fstr_kwargs: dict=None) -> 'DataFrame':
            """Calculates a proximity or sequence-matching score between this DataFrame and a target."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            params = {}
            if fstr_kwargs:
                inputs = [self.id] + [v.id for v in fstr_kwargs.values()]
                params['fstr_kwargs'] = {k: v.id for k, v in fstr_kwargs.items()}
            else:
                inputs = [self.id]
            if isinstance(other, DataFrame):
                inputs.append(other.id)
            else:
                params['target_str'] = str(other)
            return self.__class__(ctx=self.ctx, cols=['around_score'], types=[torch.float32], db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='around', func_name='around', inputs=inputs, params=params), id=_new_id)

        def hard_merge(self, other: DataFrame, weights: Union[torch.Tensor, DataFrame]) -> DataFrame:
            return super().hard_merge(other, weights)

        def embed(self, col: str, dim: int=16) -> DataFrame:
            return super().embed(col, dim)

        def custom_op(self, op_name: str, args: list) -> 'DataFrame':
            """Dispatches a user-registered custom operator through the plugin registry."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            input_ids = []
            for a in args:
                if isinstance(a, DataFrame):
                    input_ids.append(a.id)
                else:
                    input_ids.append(str(a))
            return self.__class__(ctx=self.ctx, cols=['custom_op_result'], types=[torch.float32], db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='custom_op', func_name='custom_op', inputs=input_ids, params={'op_name': op_name}), id=_new_id)

        def variadic_op(self, fx: str, *args: Union[int, float, str, DataFrame], **kwargs) -> DataFrame:
            res = super().variadic_op(fx, *args, **kwargs)
            if fx in getattr(ps, '_ELEMENTWISE_UNARY_VARIADIC', ()):
                if getattr(self, 'shape', None) is not None and getattr(res, 'shape', None) is None:
                    res.shape = self.shape
                in_cw = getattr(self, '_col_widths', None)
                if in_cw and getattr(self, 'cols', None) and getattr(res, 'cols', None) and len(res.cols) == len(self.cols):
                    res._col_widths = {nc: int(in_cw.get(oc, 1)) for oc, nc in zip(self.cols, res.cols)}
            elif fx in getattr(ps, '_ELEMENTWISE_BINARY_VARIADIC', ()):
                rhs = args[0] if args else None
                if isinstance(rhs, str) and hasattr(self, 'ctx'):
                    rhs = self.ctx.hash_table.get(rhs, rhs)
                out_shape, out_width = _broadcast_op_meta(self, rhs)
                if out_shape is not None and getattr(res, 'shape', None) is None:
                    res.shape = out_shape
                in_cw = getattr(self, '_col_widths', None)
                if in_cw and getattr(self, 'cols', None) and getattr(res, 'cols', None) and len(res.cols) == len(self.cols):
                    res._col_widths = {nc: int(in_cw.get(oc, 1)) for oc, nc in zip(self.cols, res.cols)}
                elif out_width > 1 and getattr(res, 'cols', None) and len(res.cols) == out_width:
                    res._col_widths = {c: 1 for c in res.cols}
            return res

        def _op_internal(self, fx: str, left: Union[int, float, str, DataFrame], right: Union[int, float, str, DataFrame]) -> DataFrame:
            if isinstance(right, str):
                if isinstance(left, DataFrame) and getattr(left, 'cols', None) and left.metadata.get('string_mappings', {}).get(left.cols[0]) is not None:
                    mapping = left.metadata['string_mappings'][left.cols[0]]
                    try:
                        right = mapping.index(right) + 1
                    except ValueError:
                        import bisect
                        idx = bisect.bisect_left(mapping, right)
                        right = idx + 0.5
                else:
                    import xxhash
                    h = xxhash.xxh3_64_intdigest(right.encode('utf-8'))
                    if h >= 2**63:
                        h -= 2**64
                    right = h
            if isinstance(left, str):
                if isinstance(right, DataFrame) and getattr(right, 'cols', None) and right.metadata.get('string_mappings', {}).get(right.cols[0]) is not None:
                    mapping = right.metadata['string_mappings'][right.cols[0]]
                    try:
                        left = mapping.index(left) + 1
                    except ValueError:
                        import bisect
                        idx = bisect.bisect_left(mapping, left)
                        left = idx + 0.5
                else:
                    import xxhash
                    h = xxhash.xxh3_64_intdigest(left.encode('utf-8'))
                    if h >= 2**63:
                        h -= 2**64
                    left = h
            if isinstance(left, ps.DF) and isinstance(right, ps.DF):
                l_types = [str(t) for t in left.types]
                r_types = [str(t) for t in right.types]
                if l_types != r_types and len(l_types) > 1 and len(r_types) > 1:
                    lw = _infer_df_width(left)
                    rw = _infer_df_width(right)
                    if (lw == rw and lw > 1) or lw == 1 or rw == 1:
                        _new_id = left.ctx.get_next_id()
                        left.mk_node(_new_id)
                        right.mk_node(_new_id)
                        inputs = [left.id, right.id]
                        base_type = (
                            left.types[0] if left.types
                            else (right.types[0] if right.types else torch.float32)
                        )
                        out_w = max(lw, rw)
                        res = DataFrame(
                            ctx=left.ctx,
                            cols=[f'{_new_id}_c{i}' for i in range(out_w)],
                            types=[base_type] * out_w,
                            db_name=left.db_name,
                            prev_ops=ps.IRNode(target_id=_new_id, op_type='binary_op', func_name=fx, inputs=inputs),
                            id=_new_id,
                        )
                    else:
                        res = super()._op_internal(fx, left, right)
                else:
                    res = super()._op_internal(fx, left, right)
            else:
                res = super()._op_internal(fx, left, right)
            out_shape, out_width = _broadcast_op_meta(left, right)
            if out_width > 1 and (isinstance(res, Series) or len(getattr(res, 'cols', []) or []) != out_width):
                base_type = (
                    right.types[0] if isinstance(right, ps.DF) and getattr(right, 'types', None)
                    else (left.types[0] if isinstance(left, ps.DF) and getattr(left, 'types', None) else torch.float32)
                )
                out_cols = [f'{res.id}_c{i}' for i in range(out_width)]
                out_types = [base_type] * out_width
                res = DataFrame(
                    ctx=res.ctx,
                    cols=out_cols,
                    types=out_types,
                    db_name=res.db_name,
                    prev_ops=res.prev_ops,
                    id=res.id,
                    shape=out_shape,
                )
                res._col_widths = {c: 1 for c in out_cols}
            else:
                if out_shape is not None and getattr(res, 'shape', None) is None:
                    res.shape = out_shape
                if getattr(res, 'cols', None):
                    res._col_widths = {c: 1 for c in res.cols}
            try:
                left_val = None
                right_val = None
                if isinstance(left, DataFrame) and hasattr(left, '_data_tensor') and (left._data_tensor is not None):
                    left_val = left._data_tensor
                elif isinstance(left, (int, float)):
                    left_val = left
                if isinstance(right, DataFrame) and hasattr(right, '_data_tensor') and (right._data_tensor is not None):
                    right_val = right._data_tensor
                elif isinstance(right, (int, float)):
                    right_val = right
                if left_val is not None and right_val is not None:
                    import ursina_sql.ops as ops
                    op_map = {'torch.remainder': torch.remainder, 'torch.add': torch.add, 'torch.sub': torch.sub, 'torch.mul': torch.mul, 'torch.div': torch.div, 'torch.pow': torch.pow, 'torch.gt': torch.gt, 'torch.lt': torch.lt, 'torch.ge': torch.ge, 'torch.le': torch.le, 'torch.eq': torch.eq, 'torch.ne': torch.ne, 'torch.bitwise_and': torch.bitwise_and, 'torch.bitwise_or': torch.bitwise_or, 'torch.bitwise_xor': torch.bitwise_xor, 'torch.bitwise_not': torch.bitwise_not, 'torch.minimum': torch.minimum, 'torch.maximum': torch.maximum, '_ops.fuzzy_einstein_and': ops.fuzzy_einstein_and, '_ops.fuzzy_einstein_or': ops.fuzzy_einstein_or}
                    if fx in op_map:
                        if fx.startswith('torch.bitwise_'):
                            if left_val is not None and getattr(left_val, 'dtype', None) in (torch.float32, torch.float64):
                                left_val = left_val.int()
                            if right_val is not None and getattr(right_val, 'dtype', None) in (torch.float32, torch.float64):
                                right_val = right_val.int()
                        if right_val is not None:
                            out_val = op_map[fx](left_val, right_val)
                        else:
                            out_val = op_map[fx](left_val)
                        if fx.startswith('torch.gt') or fx.startswith('torch.lt') or fx.startswith('torch.ge') or fx.startswith('torch.le') or fx.startswith('torch.eq') or fx.startswith('torch.ne'):
                            if getattr(res, 'cols', None) and res.cols:
                                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "BOOLEAN"
                        elif fx.startswith('torch.bitwise_') or fx.startswith('torch.logical_'):
                            pass
                        elif isinstance(out_val, torch.Tensor) and out_val.dtype != torch.float32:
                            out_val = out_val.float()
                        res._data_tensor = out_val
                        if hasattr(out_val, 'shape'):
                            res.shape = out_val.shape
            except Exception as e:
                pass
            return res

        def __add__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            self._check_fuzzy_op(other, "ADD")
            return self._op_internal('torch.add', self, other)

        def __radd__(self, other: Union[int, float, str]):
            return self._op_internal('torch.add', other, self)

        def __sub__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            self._check_fuzzy_op(other, "SUB")
            return self._op_internal('torch.sub', self, other)

        def __rsub__(self, other: Union[int, float, str]):
            return self._op_internal('torch.sub', other, self)

        def __mul__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            self._check_fuzzy_op(other, "MUL")
            return self._op_internal('torch.mul', self, other)

        def __rmul__(self, other: Union[int, float, str]):
            return self._op_internal('torch.mul', other, self)

        def __and__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.bitwise_and', self, other)

        def __rand__(self, other: Union[int, float, str]):
            return self._op_internal('torch.bitwise_and', other, self)

        def __or__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.bitwise_or', self, other)

        def __ror__(self, other: Union[int, float, str]):
            return self._op_internal('torch.bitwise_or', other, self)

        def __xor__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.bitwise_xor', self, other)

        def __rxor__(self, other: Union[int, float, str]):
            return self._op_internal('torch.bitwise_xor', other, self)

        def __invert__(self) -> DataFrame:
            return self._op_internal('torch.bitwise_not', self, None)


        def __matmul__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            if isinstance(other, ps.DF):
                other.mk_node(_new_id)
            
            new_shape = None
            if self.shape and getattr(other, 'shape', None):
                if len(self.shape) >= 2 and len(other.shape) >= 2:
                    new_shape = (self.shape[0], other.shape[-1])
            
            if isinstance(other, ps.DF):
                if new_shape and other.cols and len(other.cols) != new_shape[-1]:
                    new_cols = [f'{_new_id}_c{i}' for i in range(new_shape[-1])]
                else:
                    new_cols = other.cols
            else:
                new_cols = [f'{_new_id}_c{i}' for i in range(new_shape[-1] if new_shape else len(self.cols))]
                
            new_types = other.types if isinstance(other, ps.DF) else self.types
            if new_cols and len(new_types) != len(new_cols):
                new_types = [torch.float32] * len(new_cols)
                
            node = ps.IRNode(target_id=_new_id, op_type='binary_op', func_name='torch.matmul', inputs=[self.id, other.id if isinstance(other, ps.DF) else other])
            self.ctx.register_node(node)
            out_cls = DataFrame if len(new_cols) > 1 else self.__class__
            res = out_cls(ctx=self.ctx, cols=new_cols, types=new_types, db_name=self.db_name, prev_ops=node, id=_new_id, shape=new_shape)
            res._col_widths = {c: 1 for c in new_cols} if new_cols else {}
            return res

        def __rmatmul__(self, other: Union[int, float, str]):
            return self._op_internal('torch.matmul', other, self)

        def dot(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            """Alias for @ operator (matrix multiplication), matches Pandas API."""
            return self.__matmul__(other)

        def __truediv__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            self._check_fuzzy_op(other, "DIV")
            return self._op_internal('torch.div', self, other)

        def __rtruediv__(self, other: Union[int, float, str]):
            return self._op_internal('torch.div', other, self)

        def __mod__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.remainder', self, other)

        def __rmod__(self, other: Union[int, float, str]):
            return self._op_internal('torch.remainder', other, self)

        def __pow__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.pow', self, other)

        def __rpow__(self, other: Union[int, float, str]):
            return self._op_internal('torch.pow', other, self)

        @property
        def T(self) -> DataFrame:
            return self.transpose()

        def iloc(self, indices: list[int]) -> DataFrame:
            """
            Select columns by integer index.
            Bypasses name checks and generates direct slicing code.
            """
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_cols = []
            new_types = []
            source_cols = self.cols if self.cols else []
            source_types = self.types if self.types else []
            for k, i in enumerate(indices):
                if 0 <= i < len(source_cols):
                    new_cols.append(source_cols[i])
                    new_types.append(source_types[i] if i < len(source_types) else torch.float32)
                else:
                    new_cols.append(f'c{k}')
                    new_types.append(torch.float32)
            cols_idx_str = ', '.join(map(str, indices))
            res = self.__class__(ctx=self.ctx, cols=new_cols, types=new_types, db_name=None, prev_ops=ps.IRNode(target_id=_new_id, op_type='select', func_name='select', inputs=[self.id], params={'cols_idx': cols_idx_str}), id=_new_id)
            col_map = {source_cols[i]: new_cols[k] for k, i in enumerate(indices) if 0 <= i < len(source_cols)}
            return self._propagate_metadata_to(res, col_map=col_map)

        def linear(self, out_features: int, name: str=None, bias: bool=True) -> DataFrame:
            """
            Applies a linear transformation to the incoming data: y = xA^T + b.
            If 'name' is provided and matches a registered parameter, it uses that external module.
            Otherwise, it registers a new nn.Linear layer.
            """
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_cols = [f'{_new_id}_{i}' for i in range(out_features)]
            new_types = [torch.float32] * out_features
            if name and name in self.ctx.exec_locals:
                node = ps.IRNode(target_id=_new_id, op_type='unary_op', func_name=f'self.p_{name}', inputs=[self.id], params={})
            else:
                node = ps.IRNode(target_id=_new_id, op_type='linear', func_name='nn.Linear', inputs=[self.id], params={'out_features': out_features, 'bias': bias})
            return self.__class__(ctx=self.ctx, cols=new_cols, types=new_types, db_name=self.db_name, prev_ops=node, id=_new_id)

        def relu(self) -> DataFrame:
            """Applies ReLU activation."""
            return self.unary_op('torch.relu')

        def sigmoid(self) -> DataFrame:
            """Applies Sigmoid activation."""
            return self.unary_op('torch.sigmoid')

        def tanh(self) -> DataFrame:
            """Applies Tanh activation."""
            return self.unary_op('torch.tanh')

        def dropout(self, p: float=0.5) -> DataFrame:
            """Applies Dropout."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='dropout', func_name='F.dropout', inputs=[self.id], params={'p': p}), id=_new_id, shape=self.shape)
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def softmax(self, dim: int=1) -> DataFrame:
            """Applies Softmax."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='softmax', func_name='F.softmax', inputs=[self.id], params={'dim': dim}), id=_new_id, shape=self.shape)
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def entmax15(self, dim: int=-1) -> DataFrame:
            """Applies 1.5-entmax."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            res = self.__class__(ctx=self.ctx, cols=self.cols, types=self.types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='entmax15', func_name='entmax15', inputs=[self.id], params={'dim': dim}), id=_new_id, shape=self.shape)
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def entmax(self, dim: int=-1) -> DataFrame:
            """Applies 1.5-entmax alias."""
            return self.entmax15(dim=dim)

        def entmax_elastic(self, coeff, is_theta: bool=True, dim: int=-1, n_iter: int=20) -> DataFrame:
            """Applies alpha-entmax with static alpha or learnable theta (alpha = 1 + sigmoid(theta))."""
            res = super().entmax_elastic(coeff, is_theta=is_theta, dim=dim, n_iter=n_iter)
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res



        def view(self, *shape) -> DataFrame:
            """Reshape the tensor."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            new_cols = []
            new_types = [torch.float32]
            if len(shape) > 0 and isinstance(shape[-1], int) and (shape[-1] > 0):
                feat_dim = shape[-1]
                new_cols = [f'v_{_new_id}_{i}' for i in range(feat_dim)]
                new_types = [torch.float32] * feat_dim
            else:
                new_cols = []
                new_types = []
            return self.__class__(ctx=self.ctx, cols=new_cols, types=new_types, db_name=self.db_name, prev_ops=ps.IRNode(target_id=_new_id, op_type='view', func_name='view', inputs=[self.id], params={'shape': shape}), id=_new_id)

        def stop_grad(self) -> 'DataFrame':
            """Detaches gradient flow (Phase 2a `STOP_GRAD(x)`)."""
            return self.unary_op('stop_grad')

        def grad_reverse(self, alpha: Union[int, float, 'DataFrame'] = 1.0) -> 'DataFrame':
            """Reverses gradient flow by `-alpha` (Phase 2a `GRAD_REVERSE(x, alpha)`)."""
            if isinstance(alpha, ps.DF):
                res = self.variadic_op('grad_reverse', alpha)
                if getattr(self, 'shape', None) is not None and getattr(res, 'shape', None) is None:
                    res.shape = self.shape
                if getattr(self, '_col_widths', None) and getattr(self, 'cols', None) and getattr(res, 'cols', None) and len(res.cols) == len(self.cols):
                    res._col_widths = {nc: int(self._col_widths.get(oc, 1)) for oc, nc in zip(self.cols, res.cols)}
                return res
            return self.unary_op('grad_reverse', alpha=float(alpha))

        def autograd(self, wrt: 'DataFrame') -> 'DataFrame':
            """Higher-order autograd derivative dy/dx (Phase 2a `GRAD(y, x)`)."""
            _new_id = self.ctx.get_next_id()
            self.mk_node(_new_id)
            wrt.mk_node(_new_id)
            node = ps.IRNode(
                target_id=_new_id,
                op_type='autograd',
                func_name='autograd',
                inputs=[self.id, wrt.id],
            )
            res = self.__class__(
                ctx=self.ctx,
                cols=list(wrt.cols),
                types=list(wrt.types),
                db_name=self.db_name,
                prev_ops=node,
                id=_new_id,
                shape=getattr(wrt, 'shape', None),
            )
            if getattr(wrt, '_col_widths', None):
                res._col_widths = wrt._col_widths.copy()
            return res

        def _linalg_op(
            self,
            op_name: str,
            extra_inputs: Optional[list] = None,
            params: Optional[dict] = None,
            out_shape: Optional[tuple] = None,
            out_width: Optional[int] = None,
        ) -> 'DataFrame':
            """Emit a Phase 2b linear algebra SSA IR node with tracked shape and width."""
            _new_id = self.ctx.get_next_id(f'{op_name}_')
            self.mk_node(_new_id)
            inputs = [self.id]
            for inp in (extra_inputs or []):
                if isinstance(inp, ps.DF):
                    inp.mk_node(_new_id)
                    inputs.append(inp.id)
                else:
                    inputs.append(inp)

            node_params = dict(params or {})
            w_int = int(out_width) if isinstance(out_width, int) and out_width > 0 else None
            if w_int is not None:
                node_params['out_width'] = w_int

            node = ps.IRNode(
                target_id=_new_id,
                op_type='linalg',
                func_name=op_name,
                inputs=inputs,
                params=node_params,
            )
            self.ctx.register_node(node)

            if w_int is not None and 1 < w_int <= 64:
                out_cols = [f'{_new_id}_c{i}' for i in range(w_int)]
                col_widths = {c: 1 for c in out_cols}
            elif w_int is not None and w_int > 64:
                out_cols = [f'{_new_id}_c0']
                col_widths = {f'{_new_id}_c0': w_int}
            else:
                out_cols = [f'{_new_id}_c0']
                col_widths = {f'{_new_id}_c0': 1}

            out_cls = DataFrame if len(out_cols) > 1 else self.__class__
            res = out_cls(
                ctx=self.ctx,
                cols=out_cols,
                types=[torch.float32] * len(out_cols),
                db_name=_new_id,
                prev_ops=node,
                id=_new_id,
                shape=out_shape,
            )
            res._col_widths = col_widths
            return res

        def _concrete_2d_dims(self) -> tuple[Optional[int], Optional[int]]:
            sh = getattr(self, 'shape', None)
            rows = int(sh[0]) if (sh and len(sh) >= 1 and isinstance(sh[0], int) and not isinstance(sh[0], bool) and sh[0] > 0) else None
            cols = int(sh[1]) if (sh and len(sh) >= 2 and isinstance(sh[1], int) and not isinstance(sh[1], bool) and sh[1] > 0) else None
            if cols is None:
                cw = getattr(self, '_col_widths', None)
                if cw and getattr(self, 'cols', None):
                    cols = sum(int(cw.get(c, 1)) for c in self.cols)
                elif getattr(self, 'cols', None) and len(self.cols) > 1:
                    cols = len(self.cols)
                elif sh and len(sh) == 1 and isinstance(sh[0], int) and sh[0] > 0:
                    cols = 1
            return rows, cols

        def pinv(self, rcond: Any = None) -> 'DataFrame':
            """Moore-Penrose pseudoinverse `PINV(A[, rcond])`."""
            rows, cols = self._concrete_2d_dims()
            out_shape = (cols, rows) if (rows is not None or cols is not None) else None
            extra = []
            params = {}
            if rcond is not None:
                if isinstance(rcond, ps.DF):
                    extra.append(rcond)
                else:
                    params['rcond'] = float(rcond)
            return self._linalg_op('pinv', extra_inputs=extra, params=params, out_shape=out_shape, out_width=rows)

        def solve(self, b: 'DataFrame', jitter: Any = 0.0) -> 'DataFrame':
            """Linear system solver `SOLVE(A, B[, jitter])`."""
            _, a_cols = self._concrete_2d_dims()
            if isinstance(b, ps.DF):
                b_sh = getattr(b, 'shape', None)
                b_cols = (
                    int(b_sh[1])
                    if (b_sh and len(b_sh) >= 2 and isinstance(b_sh[1], int) and not isinstance(b_sh[1], bool) and b_sh[1] > 0)
                    else _infer_df_width(b)
                )
            else:
                b_sh = getattr(b, 'shape', None)
                b_cols = int(b_sh[-1]) if (b_sh and len(b_sh) >= 2) else 1
            out_shape = (a_cols, b_cols)
            extra = [b]
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('solve', extra_inputs=extra, params=params, out_shape=out_shape, out_width=b_cols)

        def cholesky(self, jitter: Any = 1e-6) -> 'DataFrame':
            """Symmetric positive-definite Cholesky factor `CHOLESKY(A[, jitter])`."""
            rows, cols = self._concrete_2d_dims()
            n_dim = cols if cols is not None else rows
            out_shape = (n_dim, n_dim) if n_dim is not None else getattr(self, 'shape', None)
            extra = []
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('cholesky', extra_inputs=extra, params=params, out_shape=out_shape, out_width=n_dim)

        def eigh(self, jitter: Any = 0.0) -> 'DataFrame':
            """Packed symmetric eigendecomposition `[vals, vecs]` of shape `(N, N + 1)`."""
            rows, cols = self._concrete_2d_dims()
            n_dim = cols if cols is not None else rows
            out_shape = (n_dim, n_dim + 1) if n_dim is not None else None
            out_w = (n_dim + 1) if n_dim is not None else None
            extra = []
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('eigh_packed', extra_inputs=extra, params=params, out_shape=out_shape, out_width=out_w)

        def eigh_vals(self, jitter: Any = 0.0) -> 'DataFrame':
            """Ascending eigenvalues `(N, 1)` of symmetrized `A`."""
            rows, cols = self._concrete_2d_dims()
            n_dim = cols if cols is not None else rows
            out_shape = (n_dim, 1) if n_dim is not None else (None, 1)
            extra = []
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('eigh_vals', extra_inputs=extra, params=params, out_shape=out_shape, out_width=1)

        def eigh_vecs(self, jitter: Any = 0.0) -> 'DataFrame':
            """Orthonormal eigenvectors `(N, N)` of symmetrized `A`."""
            rows, cols = self._concrete_2d_dims()
            n_dim = cols if cols is not None else rows
            out_shape = (n_dim, n_dim) if n_dim is not None else getattr(self, 'shape', None)
            extra = []
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('eigh_vecs', extra_inputs=extra, params=params, out_shape=out_shape, out_width=n_dim)

        def logdet(self, jitter: Any = 0.0) -> 'DataFrame':
            """Log absolute determinant `LOGDET(A[, jitter])` -> `(1,)`."""
            extra = []
            params = {}
            if isinstance(jitter, ps.DF):
                extra.append(jitter)
            elif jitter is not None:
                params['jitter'] = float(jitter)
            return self._linalg_op('logdet', extra_inputs=extra, params=params, out_shape=(1,), out_width=1)

        def det(self) -> 'DataFrame':
            """Matrix determinant `DET(A)` -> `(1,)`."""
            return self._linalg_op('det', out_shape=(1,), out_width=1)

        def trace(self) -> 'DataFrame':
            """Matrix trace `TRACE(A)` -> `(1,)`."""
            return self._linalg_op('trace', out_shape=(1,), out_width=1)

        def diag(self) -> 'DataFrame':
            """Diagonal extraction `(min(R, C), 1)` or diagonal matrix `(N, N)`."""
            rows, cols = self._concrete_2d_dims()
            out_shape = None
            out_width = None
            if rows is not None and cols is not None:
                if rows > 1 and cols > 1:
                    d = min(rows, cols)
                    out_shape = (d, 1)
                    out_width = 1
                else:
                    n = rows if cols == 1 else cols
                    out_shape = (n, n)
                    out_width = n
            elif rows is None and cols is not None and cols > 1:
                out_shape = (cols, 1)
                out_width = 1
            return self._linalg_op('diag', out_shape=out_shape, out_width=out_width)

        def matrix_transpose(self) -> 'DataFrame':
            """Matrix transpose `TRANSPOSE(A)` handling unknown row counts safely."""
            rows, cols = self._concrete_2d_dims()
            if cols is None and rows is not None:
                cols = 1
            out_shape = (cols, rows) if (rows is not None or cols is not None) else None
            return self._linalg_op('transpose', out_shape=out_shape, out_width=rows)

        def __neg__(self) -> DataFrame:
            return self.unary_op('torch.neg')

        def __lt__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.lt', self, other)

        def __le__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.le', self, other)

        def __gt__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.gt', self, other)

        def __ge__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.ge', self, other)

        def __eq__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.eq', self, other)

        def __ne__(self, other: Union[int, float, str, DataFrame]) -> DataFrame:
            return self._op_internal('torch.ne', self, other)

        def except_(self, other: 'DataFrame', on: Union[str, List[str]]=None, left_on=None, right_on=None) -> 'DataFrame':
            """
            Anti-Join: Keep rows from self that do not match 'other' on keys.
            Equivalent to SQL 'EXCEPT' (on keys) or 'LEFT ANTI JOIN'.
            
            CRITICAL: This operation is non-differentiable (hard index selection).
            It is strictly forbidden in training mode.
            """
            if torch.is_grad_enabled():
                raise RuntimeError("except_ (Left Anti Join) is non-differentiable and only supported in inference mode. Use 'with torch.no_grad():' block.")
            return self.merge(other, on=on, left_on=left_on, right_on=right_on, how='left_anti')

        def merge(self, right: 'DataFrame', on: Union[str, List[str]]=None, left_on=None, right_on=None, how='inner', suffixes: Tuple[str, str]=('', '_r')) -> 'DataFrame':
            """
            Merge with another DataFrame.
            """
            if on:
                left_on = on
                right_on = on
            if isinstance(left_on, str):
                left_on = [left_on]
            if isinstance(right_on, str):
                right_on = [right_on]
            left_keys = self[left_on]
            right_keys = right[right_on]

            # Align right join-key string codes to left vocabulary when both sides carry
            # differing string_mappings. Leaves right's data tensor untouched so output
            # columns still decode cleanly with right's original string_mappings.
            if how != 'cross' and left_on and right_on and len(left_on) == len(right_on):
                l_smaps = (getattr(self, 'metadata', None) or {}).get('string_mappings', {}) or {}
                r_smaps = (getattr(right, 'metadata', None) or {}).get('string_mappings', {}) or {}
                aligned_rk_cols = []
                needs_rk_remap = False
                for lc, rc in zip(left_on, right_on):
                    l_map = l_smaps.get(lc)
                    r_map = r_smaps.get(rc)
                    if (
                        isinstance(l_map, (list, tuple))
                        and isinstance(r_map, (list, tuple))
                        and l_map
                        and r_map
                        and list(l_map) != list(r_map)
                    ):
                        l_lookup = {s: float(idx + 1) for idx, s in enumerate(l_map)}
                        lut = [-999999.0] + [
                            l_lookup.get(s, float(-1000001 - j)) for j, s in enumerate(r_map)
                        ]
                        lut_spec = ','.join(str(x) for x in lut)
                        rk_col = right[rc]
                        remapped = rk_col.custom_op('FOL_REMAP_STR_CODES', [rk_col, repr(lut_spec)])
                        remapped.shape = getattr(rk_col, 'shape', None)
                        aligned_rk_cols.append(remapped)
                        needs_rk_remap = True
                    else:
                        aligned_rk_cols.append(right[rc])
                if needs_rk_remap:
                    if len(aligned_rk_cols) == 1:
                        right_keys = aligned_rk_cols[0]
                    else:
                        from ..conversion import concat as _conv_concat
                        right_keys = _conv_concat(aligned_rk_cols, axis=1)

            _new_id = self.ctx.get_next_id()
            self.ctx.register_node(ps.IRNode(target_id=_new_id, op_type='merge', func_name='merge', inputs=[self.id, right.id, left_keys.id, right_keys.id], params={'how': how, 'left_on': left_on, 'right_on': right_on}))
            left_cols = list(self.cols) if self.cols else [f'{self.id}_c{i}' for i in range(self.shape[1] if self.shape else 1)]
            left_types = list(self.types) if self.types else [torch.float32] * len(left_cols)
            right_cols = list(right.cols) if right.cols else [f'{right.id}_c{i}' for i in range(right.shape[1] if right.shape else 1)]
            right_types = list(right.types) if right.types else [torch.float32] * len(right_cols)
            rsuffix = suffixes[1] if suffixes and len(suffixes) > 1 and suffixes[1] else '_r'
            final_cols = list(left_cols)
            final_types = list(left_types)
            right_target_cols = []
            for i, col in enumerate(right_cols):
                target_col = col
                if target_col in final_cols:
                    target_col = f'{col}{rsuffix}'
                    while target_col in final_cols:
                        target_col = f'{target_col}_r'
                final_cols.append(target_col)
                final_types.append(right_types[i])
                right_target_cols.append(target_col)
            res = DataFrame(ctx=self.ctx, cols=final_cols, types=final_types, db_name=f'merge({self.db_name},{right.db_name})', prev_ops=self.ctx.ops_log[_new_id], id=_new_id)
            merged_col_widths = getattr(self, '_col_widths', {}).copy()
            if len(self.cols) == 1 and self.shape and len(self.shape) > 1:
                merged_col_widths[self.cols[0]] = self.shape[1]
            for c in left_cols:
                if c not in merged_col_widths:
                    merged_col_widths[c] = 1

            right_widths = getattr(right, '_col_widths', {}).copy()
            if len(right.cols) == 1 and right.shape and len(right.shape) > 1:
                right_widths[right.cols[0]] = right.shape[1]
            for i, col in enumerate(right_cols):
                merged_col_widths[right_target_cols[i]] = right_widths.get(col, 1)

            res._col_widths = merged_col_widths
            self._propagate_metadata_to(res, col_map={c: c for c in left_cols}, copy_widths=False)
            right._propagate_metadata_to(res, col_map=dict(zip(right_cols, right_target_cols)), copy_widths=False)
            return res

        def join(self, other: 'DataFrame', on=None, how='left', lsuffix='', rsuffix='') -> 'DataFrame':
            """Wrapper for merge."""
            return self.merge(other, on=on, how=how)

        def filter_rows(self, condition_df: 'DataFrame') -> 'DataFrame':
            """
            Filter rows based on a boolean mask provided by another DataFrame.
            """
            if isinstance(condition_df, (bool, int, float)):
                if bool(condition_df):
                    return self
                else:
                    raise NotImplementedError("Constant False condition not yet implemented in filter_rows")

            _new_id = self.ctx.get_next_id('filt_')
            self.mk_node(_new_id)
            condition_df.mk_node(_new_id)
            
            node = ps.IRNode(
                target_id=_new_id,
                op_type='filter_rows',
                func_name='filter',
                inputs=[self.id, condition_df.id],
                params={}
            )
            self.ctx.register_node(node)
            col_dim = self.shape[1] if (self.shape and len(self.shape) > 1 and self.shape[1] is not None) else len(self.cols)
            res = DataFrame(ctx=self.ctx, cols=self.cols, types=self.types, db_name=_new_id, prev_ops=node, id=_new_id, shape=(None, col_dim))
            res._col_meta = getattr(self, '_col_meta', {}).copy()
            res.metadata = getattr(self, 'metadata', {}).copy()
            if getattr(self, '_col_widths', None):
                res._col_widths = self._col_widths.copy()
            return res

        def get_embedding(self, dim: int = 8) -> 'DataFrame':
            """ Retrieves the nn.Embedding layer output for this column. """
            if len(self.cols) != 1:
                raise ValueError("get_embedding can only be called on a single column DataFrame")
            col = self.cols[0]
            
            num_emb = 1000
            if hasattr(self, 'metadata') and 'string_mappings' in self.metadata:
                mappings = self.metadata['string_mappings'].get(col)
                if mappings is not None:
                    num_emb = len(mappings) + 1
                    
            _new_id = self.ctx.get_next_id('emb_')
            self.mk_node(_new_id)
            
            params = {'idx': 0, 'num_embeddings': num_emb, 'dim': dim}
            node = ps.IRNode(
                target_id=_new_id,
                op_type='embedding',
                func_name='get_embedding',
                inputs=[self.id],
                params=params
            )
            self.ctx.register_node(node)
            
            emb_cols = [f"{col}_emb_{i}" for i in range(dim)]
            emb_types = [torch.float32] * dim
            return DataFrame(ctx=self.ctx, cols=emb_cols, types=emb_types, db_name=_new_id, prev_ops=node, id=_new_id, shape=(self.shape[0] if self.shape else None, dim))

        def get_int_tensor(self) -> 'DataFrame':
            """ Retrieves the integer hash mapping for this text column. """
            if len(self.cols) != 1:
                raise ValueError("get_int_tensor can only be called on a single column DataFrame")
            col = self.cols[0]
            
            _new_id = self.ctx.get_next_id('int_')
            self.mk_node(_new_id)
            
            node = ps.IRNode(
                target_id=_new_id,
                op_type='unary_op',
                func_name='long',
                inputs=[self.id],
                params={}
            )
            self.ctx.register_node(node)
            
            return DataFrame(ctx=self.ctx, cols=[f"{col}_int"], types=[torch.int64], db_name=_new_id, prev_ops=node, id=_new_id, shape=self.shape)

        def scale_transform(self, mode: str, value: Any) -> 'DataFrame':
            """
            Scaler-agnostic BDMC coordinate-space conversion bound to this column's active
            conditioning transform T_norm:
              - 'scale_val':      raw physical point   -> M_norm point   (v - mu) / sigma
              - 'scale_spread':   raw physical spread  -> M_norm spread  s / sigma
              - 'unscale_val':    M_norm point         -> raw physical   z * sigma + mu
              - 'unscale_spread': M_norm spread        -> raw physical   w * sigma

            Fail-fast contract: `unscale_val` / `unscale_spread` raise
            `ValueError("Unable to unscale column '<col>'")` during SSA compilation if
            no invertible scaling transform exists for this column.
            """
            mode_l = str(mode).strip().lower()
            if mode_l not in ('scale_val', 'scale_spread', 'unscale_val', 'unscale_spread'):
                raise ValueError(f"Unsupported scale_transform mode '{mode}'")
            if len(self.cols) != 1:
                raise ValueError(
                    f"{mode_l.upper()}(col, value) requires a single-column reference, got {len(self.cols)} columns ({self.cols})"
                )
            col = self.cols[0]
            _new_id = self.ctx.get_next_id('st_')
            self.mk_node(_new_id)

            has_sym_val = hasattr(value, 'ctx') and hasattr(value, 'id')
            if has_sym_val:
                value.mk_node(_new_id)
                inputs = [self.id, value.id]
                params = {
                    'mode': mode_l,
                    'col_name': col,
                    'has_sym_val': True,
                    'literal_val': None,
                }
                out_shape = value.shape if getattr(value, 'shape', None) else (1,)
                out_cols = list(value.cols) if getattr(value, 'cols', None) else [f"{col}_{mode_l}"]
                out_types = [torch.float32] * len(out_cols)
            else:
                try:
                    lit_val = float(value)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{mode_l.upper()}(col, value) expects a numeric literal or symbolic tensor, got {type(value).__name__}"
                    ) from exc
                inputs = [self.id]
                params = {
                    'mode': mode_l,
                    'col_name': col,
                    'has_sym_val': False,
                    'literal_val': lit_val,
                }
                out_shape = (1,)
                out_cols = [f"{col}_{mode_l}"]
                out_types = [torch.float32]

            node = ps.IRNode(
                target_id=_new_id,
                op_type='scale_transform',
                func_name=mode_l,
                inputs=inputs,
                params=params,
            )
            self.ctx.register_node(node)
            return DataFrame(
                ctx=self.ctx,
                cols=out_cols,
                types=out_types,
                db_name=_new_id,
                prev_ops=node,
                id=_new_id,
                shape=out_shape,
            )


        def set_index(self, keys):
            """No-op in symbolic graph, but useful for semantics? Or maybe re-sort?"""
            return self

        def sort_values(self, by, axis: int=0, ascending: Union[bool, List[bool]]=True, na_position: str='last') -> 'DataFrame':
            """
            Sort DataFrame by column(s) or Series (supports per-column ascending flags).
            Uses stable argsort and permutes any remaining non-string key Series across passes.
            """
            if not isinstance(by, list):
                by = [by]
            if isinstance(ascending, bool):
                asc_list = [ascending] * len(by)
            else:
                asc_list = list(ascending)
                if len(asc_list) < len(by):
                    asc_list.extend([True] * (len(by) - len(asc_list)))
            sorted_df = self
            key_items = list(by)
            for idx in range(len(key_items) - 1, -1, -1):
                col_or_name = key_items[idx]
                asc = bool(asc_list[idx])
                if isinstance(col_or_name, str):
                    col = sorted_df[col_or_name]
                else:
                    col = col_or_name
                _new_id = self.ctx.get_next_id()
                self.ctx.register_node(ps.IRNode(target_id=_new_id, op_type='argsort', func_name='torch.argsort', inputs=[col.id], params={'descending': not asc, 'stable': True}))
                sorted_df = sorted_df.take(_new_id)
                # Permute any earlier non-string key Series so subsequent passes sort aligned rows
                for j in range(idx):
                    if not isinstance(key_items[j], str) and hasattr(key_items[j], 'take'):
                        key_items[j] = key_items[j].take(_new_id)
            return sorted_df

        def take(self, indices: Union[str, list[int], torch.Tensor]) -> 'DataFrame':
            """
            Select rows by index tensor (LongTensor) or list of integers.
            """
            import torch
            if isinstance(indices, list):
                idx_tensor = torch.tensor(indices, dtype=torch.long)
                _idx_id = self.ctx.get_next_id()
                self.ctx.register_parameter(idx_tensor, _idx_id, optimized=False)
                indices_id = _idx_id
            elif isinstance(indices, torch.Tensor):
                _idx_id = self.ctx.get_next_id()
                self.ctx.register_parameter(indices, _idx_id, optimized=False)
                indices_id = _idx_id
            else:
                indices_id = indices
            _new_id = self.ctx.get_next_id()
            res = DataFrame(ctx=self.ctx, cols=self.cols, types=self.types, db_name=f'{self.db_name}_sorted', prev_ops=ps.IRNode(target_id=_new_id, op_type='take', func_name='index_select', inputs=[self.id, indices_id], params={'dim': 0}), id=_new_id)
            return self._propagate_metadata_to(res)

        def is_similar(self, other: Any) -> 'DataFrame':
            target_str = str(other.id) if hasattr(other, 'id') else str(other)
            _new_id = self.ctx.get_next_id()
            node = ps.IRNode(target_id=_new_id, op_type='similar', func_name='similar', inputs=[self.id], params={'target_str': target_str})
            self.ctx.ops_log[_new_id] = node
            res = DataFrame(ctx=self.ctx, cols=[f'{self.id}_is_similar'], types=[torch.float32], db_name=f'{self.id}_is_similar', prev_ops=node, id=_new_id)
            res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def similar(self, other: Any, **kwargs) -> 'DataFrame':
            target_str = str(other.id) if hasattr(other, 'id') else str(other)
            _new_id = self.ctx.get_next_id()
            params = {'target_str': target_str}
            params.update(kwargs)
            node = ps.IRNode(target_id=_new_id, op_type='similar', func_name='similar', inputs=[self.id], params=params)
            self.ctx.ops_log[_new_id] = node
            res = DataFrame(ctx=self.ctx, cols=[f'{self.id}_similar'], types=[torch.float32], db_name=f'{self.id}_similar', prev_ops=node, id=_new_id)
            res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def around(self, other: Any, fstr_kwargs: dict=None) -> 'DataFrame':
            target_str = str(other.id) if hasattr(other, 'id') else str(other)
            _new_id = self.ctx.get_next_id()
            params = {'target_str': target_str}
            if fstr_kwargs:
                inputs = [self.id] + [v.id for v in fstr_kwargs.values()]
                params['fstr_kwargs'] = {k: v.id for k, v in fstr_kwargs.items()}
            else:
                inputs = [self.id]
            node = ps.IRNode(target_id=_new_id, op_type='around', func_name='around', inputs=inputs, params=params)
            self.ctx.ops_log[_new_id] = node
            res = DataFrame(ctx=self.ctx, cols=[f'{self.id}_around'], types=[torch.float32], db_name=f'{self.id}_around', prev_ops=node, id=_new_id)
            res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res

        def partition_by(self, cols: Union[str, List[Union[str, 'DataFrame']]]) -> 'Window':
            """
            Create a Window object partitioned by the given columns or Series.
            synonym: over(partition_by=...)
            """
            if not isinstance(cols, list):
                cols = [cols]
            keys = []
            for c in cols:
                if isinstance(c, str):
                    keys.append(self[c])
                else:
                    keys.append(c)
            return Window(self, keys)

        def groupby(self, by: Union[str, List[str], List['DataFrame']]) -> GroupBy:
            """
            Group DataFrame using a mapper or by a Series of columns.
            """
            if isinstance(by, str):
                by = [by]
            keys = []
            for k in by:
                if isinstance(k, str):
                    keys.append(self[[k]])
                elif isinstance(k, DataFrame):
                    keys.append(k)
                else:
                    raise ValueError(f'Invalid key type in groupby: {type(k)}')
            return GroupBy(self, keys)

        @classmethod
        def from_pandas(cls, df: pd.DataFrame, ctx: ps.CTX, id: str=None) -> 'DataFrame':
            """
            Create a pp.DataFrame from a pandas.DataFrame.
            Delegates to the standalone from_pandas for robust type handling.
            """
            from ..conversion import from_pandas
            return from_pandas(df, ctx=ctx, db_name=id)

        @classmethod
        def from_tensor(cls, tensor: torch.Tensor, ctx: ps.CTX, cols: List[str]=None, id: str=None) -> 'DataFrame':
            """Wraps a generic Tensor as a pp.DataFrame."""
            if id is None:
                id = ctx.new_uuid()
            if cols is None:
                cols = [f'col_{i}' for i in range(tensor.shape[1] if tensor.ndim > 1 else 1)]
            if tensor.ndim > 1 and len(cols) != tensor.shape[1]:
                raise ValueError('Number of columns does not match tensor shape.')
            dtype = tensor.dtype
            types = [dtype] * len(cols)
            scaling_stats = None
            if dtype in [torch.float32, torch.float64] and tensor.numel() > 0:
                t_2d = tensor if tensor.ndim > 1 else tensor.view(-1, 1)
                if t_2d.shape[0] > 1:
                    m = t_2d.mean(dim=0).tolist()
                    s = t_2d.std(dim=0).tolist()
                    s = [x if x >= 1e-7 else 1.0 for x in (s if isinstance(s, list) else [s])]
                    m = m if isinstance(m, list) else [m]
                else:
                    m = [0.0] * t_2d.shape[1]
                    s = [1.0] * t_2d.shape[1]
                scaling_stats = {
                    'float_indices': list(range(len(cols))),
                    'col_means': m,
                    'col_stds': s,
                    'num_cols': len(cols)
                }
            pp_df = cls(ctx=ctx, cols=cols, types=types, shape=tensor.shape, id=id, init='from_data', db_name=id)
            pp_df._data_tensor = tensor
            node = ps.IRNode(target_id=pp_df.id, op_type='external_tensor', func_name='external', inputs=[], params={'source_obj': pp_df.id, 'optimized': tensor.requires_grad, 'inplace': True, 'db_name': id, 'scaling_stats': scaling_stats})
            ctx.ops_log[pp_df.id] = node
            pp_df.prev_ops = node
            if id:
                if hasattr(ctx, 'core'):
                    ctx.core.add_input(pp_df.id, name=id, shape=tensor.shape, dtype=tensor.dtype)
                elif hasattr(ctx, 'add_input'):
                    ctx.add_input(pp_df.id, name=id, shape=tensor.shape, dtype=tensor.dtype)
            ctx.exec_locals[pp_df.id] = tensor
            return pp_df

        @classmethod
        def from_parameter(cls, param: torch.nn.Parameter, ctx: ps.CTX, cols: List[str]=None, id: str=None) -> 'DataFrame':
            """Wraps a Parameter as a pp.DataFrame (implicit registration)."""
            return cls.from_tensor(param, ctx=ctx, cols=cols, id=id)

        def get_model(self, **kwargs) -> torch.nn.Module:
            """Compiles the execution graph and returns the PyTorch model."""
            if not self.prev_ops:
                raise ValueError("No operation graph to compile into a model.")
            model_cls = ps.pytorch_compile(self, **kwargs)
            init_data = {}
            for uid, node in self.ctx.ops_log.items():
                if node.op_type == 'external_tensor':
                    df_obj = self.ctx.exec_locals.get(uid)
                    if df_obj is None:
                        df_obj = self.ctx.hash_table.get(uid)
                    tensor_val = None
                    if df_obj is not None:
                        if hasattr(df_obj, '_data_tensor') and df_obj._data_tensor is not None:
                            tensor_val = df_obj._data_tensor
                        elif isinstance(df_obj, torch.Tensor) or isinstance(df_obj, torch.nn.Parameter):
                            tensor_val = df_obj
                        elif hasattr(df_obj, 'values') and not callable(getattr(df_obj, 'values')):
                            tensor_val = df_obj.values
                    if tensor_val is not None:
                        db_name = getattr(df_obj, 'db_name', uid)
                        if db_name:
                            init_data[db_name] = tensor_val
                        init_data[uid] = tensor_val
            model = model_cls(init_data=init_data, training_spec=getattr(self.ctx, 'training_spec', None) or ps.TrainingSpec())
            self._temp_init_data = init_data
            return model

        def quantize(self) -> 'DataFrame':
            """Applies lazy mask physically and returns a new DataFrame instance with only valid rows."""
            import copy
            if self._mask_tensor is not None and hasattr(self, '_data_tensor') and self._data_tensor is not None:
                res = copy.copy(self)
                bool_mask = self._mask_tensor > 0
                if bool_mask.dim() > 1:
                    bool_mask = bool_mask.squeeze()
                res._data_tensor = self._data_tensor[bool_mask]
                res._mask_tensor = None
                res.shape = res._data_tensor.shape
                return res
            if hasattr(self, '_data_tensor') and self._data_tensor is not None and getattr(self, 'shape', None) is None:
                self.shape = self._data_tensor.shape
            return self


        def to_tensor(self) -> torch.Tensor:
            """Returns the internal data tensor, applying any lazy masks."""
            if not hasattr(self, '_data_tensor') or self._data_tensor is None:
                if self.prev_ops:
                    try:
                        model = self.get_model()
                        model.eval()
                        forward_kwargs = {}
                        if hasattr(self.ctx, 'inputs') and self.ctx.inputs:
                            for k in sorted(self.ctx.inputs.keys()):
                                forward_kwargs[k] = self._temp_init_data.get(k)
                        else:
                            for k, v in self._temp_init_data.items():
                                if isinstance(v, torch.Tensor):
                                    forward_kwargs[k] = v
                        _needs_grad = any(
                            isinstance(v, torch.Tensor) and v.requires_grad
                            for v in forward_kwargs.values()
                        ) or any(p.requires_grad for p in model.parameters())
                        if _needs_grad:
                            self._data_tensor = model(**forward_kwargs)
                        else:
                            with torch.no_grad():
                                self._data_tensor = model(**forward_kwargs)
                        if hasattr(self, '_temp_init_data'):
                            del self._temp_init_data
                    except Exception as e:
                        raise ValueError(f'No data attached to this DataFrame and lazy evaluation failed: {e}') from e
                else:
                    raise ValueError('No data attached to this DataFrame node.')
            data = self._data_tensor
            if self._mask_tensor is not None:
                data = data[self._mask_tensor]
            return data

        def to_parameter(self) -> torch.nn.Parameter:
            """Returns the internal data tensor wrapped as Parameter."""
            t = self.to_tensor()
            if isinstance(t, torch.nn.Parameter):
                return t
            return torch.nn.Parameter(t)

    class Series(DataFrame):
        """A single-column DataFrame."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if len(self.cols) > 1:
                raise ValueError('Series must have exactly one column')

    def eye(n: Union[int, float], ctx: ps.CTX) -> DataFrame:
        """Create a symbolic `(N, N)` identity matrix node on the active model device."""
        if isinstance(n, bool) or (isinstance(n, float) and not n.is_integer()):
            raise ValueError(f"EYE(n) expects a positive integer size, got {n}")
        n_int = int(n)
        if n_int < 1:
            raise ValueError(f"EYE(n) expects n >= 1, got {n_int}")
        _new_id = ctx.get_next_id('eye_')
        node = ps.IRNode(
            target_id=_new_id,
            op_type='linalg',
            func_name='eye',
            inputs=[],
            params={'n': n_int, 'out_width': n_int},
        )
        ctx.register_node(node)
        if n_int <= 64:
            out_cols = [f'{_new_id}_c{i}' for i in range(n_int)]
            col_widths = {c: 1 for c in out_cols}
        else:
            out_cols = [f'{_new_id}_c0']
            col_widths = {f'{_new_id}_c0': n_int}
        res = DataFrame(
            ctx=ctx,
            cols=out_cols,
            types=[torch.float32] * len(out_cols),
            db_name=_new_id,
            prev_ops=node,
            id=_new_id,
            shape=(n_int, n_int),
        )
        res._col_widths = col_widths
        ctx.hash_table[_new_id] = res
        return res

    def addmm(input: DataFrame, mat1: DataFrame, mat2: DataFrame, beta=1, alpha=1) -> DataFrame:
        """
        Performs a matrix multiplication of the matrices mat1 and mat2. 
        The matrix input is added to the final result.
        out = beta * input + alpha * (mat1 @ mat2)
        """
        ctx = mat1.ctx
        _new_id = ctx.get_next_id()
        return DataFrame(ctx=ctx, cols=None, types=[torch.float32], db_name=f'addmm', prev_ops=ps.IRNode(target_id=_new_id, op_type='addmm', func_name='torch.addmm', inputs=[input.id, mat1.id, mat2.id], params={'beta': beta, 'alpha': alpha}), id=_new_id)

    def read_excel(path: str, ctx: ps.CTX=None, string_strategy: str='ordinals', **kwargs) -> DataFrame:
        df = pd.read_excel(path, **kwargs)
        return from_pandas(df, ctx=ctx, string_strategy=string_strategy)

    def read_pickle(path: str, ctx: ps.CTX=None, **kwargs) -> DataFrame:
        df = pd.read_pickle(path, **kwargs)
        return from_pandas(df, ctx=ctx)
finally:
    system.watchdog.stop()
    system.exit_sandbox()