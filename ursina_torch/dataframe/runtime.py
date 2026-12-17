from __future__ import annotations
import os
# HMAC-SHA256: 7797c373b4a3bebe16ed283c19aafa26aaffb52d43cc811375dd5a92104423eb
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    from .core import DataFrame, Series
    import torch
    import pandas as pd
    import numpy as np

    def apply_case_when(*args, cases=None, default=None):
        """
        Runtime helper for case_when.
        args: [mask1, val1, mask2, val2, ..., default] flattened.
        cases: metadata list
        default: metadata
        """
        has_default = default is not None
        if has_default:
            res = args[-1]
        else:
            res = torch.zeros_like(args[1])
        limit = len(args) - (1 if has_default else 0)
        for i in range(limit - 2, -1, -2):
            mask = args[i]
            val = args[i + 1]
            if val.ndim == 0:
                val = val.expand_as(res)
            res = torch.where(mask.bool(), val, res)
        return res

    def apply_window_function(*args, func='rank', ascending=True, n_part=0, n_order=0):
        """
        Runtime helper for window functions.
        args: [p1, ..., pn, o1, ..., om, target?]
        """
        partitions = args[:n_part]
        orders = args[n_part:n_part + n_order]
        target = args[-1] if len(args) > n_part + n_order else None
        tensors_to_sort = list(partitions) + list(orders)
        if not tensors_to_sort:
            return torch.zeros(1, 1)
        N = tensors_to_sort[0].shape[0]
        indices = torch.arange(N, device=tensors_to_sort[0].device)
        for t in reversed(tensors_to_sort):
            t_sorted = t[indices]
            sub_idx = torch.argsort(t_sorted, dim=0, descending=not ascending, stable=True)
            if sub_idx.ndim > 1:
                sub_idx = sub_idx.squeeze()
            indices = indices[sub_idx]
        if n_part == 0:
            group_ids = torch.zeros(N, dtype=torch.long, device=indices.device)
        else:
            p_cols = [p[indices] for p in partitions]
            is_change = torch.zeros(N, dtype=torch.bool, device=indices.device)
            for p in p_cols:
                diff = (p[1:] != p[:-1]).reshape(-1)
                is_change[1:] |= diff
            group_ids = torch.cumsum(is_change.long(), dim=0)
        if func == 'sum':
            num_groups = group_ids.max().item() + 1
            t_sorted = target[indices]
            group_sums = torch.zeros(num_groups, 1, dtype=target.dtype, device=target.device)
            group_sums.index_add_(0, group_ids, t_sorted)
            res_sorted = group_sums[group_ids]
            inv_indices = torch.argsort(indices)
            return res_sorted[inv_indices]
        elif func == 'mean':
            num_groups = group_ids.max().item() + 1
            t_sorted = target[indices]
            group_sums = torch.zeros(num_groups, 1, dtype=target.dtype, device=target.device)
            group_sums.index_add_(0, group_ids, t_sorted)
            ones = torch.ones_like(t_sorted)
            group_counts = torch.zeros(num_groups, 1, dtype=target.dtype, device=target.device)
            group_counts.index_add_(0, group_ids, ones)
            group_means = group_sums / group_counts.clamp(min=1.0)
            res_sorted = group_means[group_ids]
            inv_indices = torch.argsort(indices)
            return res_sorted[inv_indices]
        elif func == 'rank':
            seq = torch.arange(N, device=indices.device).float().unsqueeze(1)
            counts = torch.bincount(group_ids)
            offsets = torch.cat([torch.tensor([0], device=indices.device), torch.cumsum(counts, 0)[:-1]])
            expanded_offsets = offsets.repeat_interleave(counts)
            ranks = seq - expanded_offsets.unsqueeze(1) + 1.0
            inv_indices = torch.argsort(indices)
            return ranks[inv_indices]
        return torch.zeros(N, 1)

    def apply_dt_part(tensor, part='year'):
        arr = tensor.detach().cpu().numpy().flatten()
        try:
            ts = pd.to_datetime(arr, unit='s')
        except:
            ts = pd.to_datetime(arr)
        if part == 'year':
            res = ts.year
        elif part == 'month':
            res = ts.month
        elif part == 'day':
            res = ts.day
        elif part == 'weekday':
            res = ts.weekday
        elif part == 'hour':
            res = ts.hour
        else:
            res = np.zeros_like(arr)
        return torch.tensor(res, dtype=torch.float32, device=tensor.device).unsqueeze(1)

    def apply_shift(tensor, periods=1, fill_value=0):
        if periods == 0:
            return tensor
        res = torch.roll(tensor, shifts=periods, dims=0)
        if periods > 0:
            res[:periods] = fill_value
        else:
            res[periods:] = fill_value
        return res

    def apply_dt_round(tensor, mode='floor', freq='D'):
        if tensor.numel() == 0:
            return tensor
        s_cpu = tensor.detach().cpu().numpy().flatten()
        s = pd.to_datetime(s_cpu, unit='s')
        if mode == 'floor':
            res = s.floor(freq)
        elif mode == 'ceil':
            res = s.ceil(freq)
        elif mode == 'round':
            res = s.round(freq)
        else:
            res = s
        try:
            res_ts = res.view('int64') / 1000000000.0
        except:
            res_ts = res.astype('int64') / 1000000000.0
        if hasattr(res_ts, 'to_numpy'):
            res_arr = res_ts.to_numpy().astype(np.float32)
        else:
            res_arr = np.array(res_ts, dtype=np.float32)
        return torch.from_numpy(res_arr).to(tensor.device).reshape(tensor.shape).to(dtype=tensor.dtype)

    def apply_isin(tensor, values=None):
        if not values:
            return torch.zeros_like(tensor)
        vals_t = torch.tensor(values, device=tensor.device, dtype=tensor.dtype)
        t_flat = tensor.view(-1, 1)
        v_flat = vals_t.view(1, -1)
        matches = t_flat == v_flat
        mask = matches.any(dim=1).float().view(-1, 1)
        return mask
        return mask

    def apply_rolling(tensor, window=3, min_periods=None, center=False, func='mean'):
        if min_periods is None:
            min_periods = window
        N, D = tensor.shape
        if N < window:
            return torch.full_like(tensor, float('nan'))
        padding = window - 1
        if center:
            pass
        pad = torch.full((padding, D), float('nan'), device=tensor.device, dtype=tensor.dtype)
        t_padded = torch.cat([pad, tensor], dim=0)
        windows = t_padded.unfold(0, window, 1)
        if func == 'mean':
            mask = ~torch.isnan(windows)
            sums = torch.nansum(windows, dim=2)
            counts = mask.sum(dim=2)
            res = sums / counts.clamp(min=1)
            res[counts < min_periods] = float('nan')
        elif func == 'sum':
            res = torch.nansum(windows, dim=2)
            mask = ~torch.isnan(windows)
            counts = mask.sum(dim=2)
            res[counts < min_periods] = float('nan')
        elif func == 'max':
            valid = windows.clone()
            valid[torch.isnan(valid)] = -float('inf')
            res = valid.max(dim=2)[0]
        elif func == 'min':
            valid = windows.clone()
            valid[torch.isnan(valid)] = float('inf')
            res = valid.min(dim=2)[0]
        elif func == 'var' or func == 'std':
            mask = ~torch.isnan(windows)
            n = mask.sum(dim=2)
            sum_x = torch.nansum(windows, dim=2)
            sum_sq = torch.nansum(windows ** 2, dim=2)
            num = sum_sq - sum_x ** 2 / n.clamp(min=1)
            res = num / (n - 1).clamp(min=1)
            res[n < min_periods] = float('nan')
            if func == 'std':
                res = torch.sqrt(res)
        else:
            res = torch.zeros_like(tensor)
        return res
        return res

    def apply_fillna(tensor, value=0.0):
        mask = torch.isnan(tensor)
        return torch.where(mask, torch.tensor(value, device=tensor.device, dtype=tensor.dtype), tensor)

    def apply_interpolate(tensor, method='linear'):
        N, D = tensor.shape
        out = tensor.clone()
        for d in range(D):
            col = out[:, d]
            is_nan = torch.isnan(col)
            if not is_nan.any():
                continue
            indices = torch.arange(N, device=tensor.device)
            valid_mask = ~is_nan
            valid_idx = indices[valid_mask]
            nan_idx = indices[is_nan]
            if len(valid_idx) == 0:
                continue
            right_detect = torch.searchsorted(valid_idx, nan_idx)
            right_idx_in_valid = right_detect.clamp(0, len(valid_idx) - 1)
            left_idx_in_valid = (right_detect - 1).clamp(0, len(valid_idx) - 1)
            idx_R = valid_idx[right_idx_in_valid]
            idx_L = valid_idx[left_idx_in_valid]
            dist = (idx_R - idx_L).float()
            dist[dist == 0] = 1.0
            delta = (nan_idx - idx_L).float()
            fraction = delta / dist
            fraction[idx_R - idx_L == 0] = 0.0
            val_L = col[idx_L]
            val_R = col[idx_R]
            interp_vals = val_L + fraction * (val_R - val_L)
            fill_col = torch.zeros_like(col)
            fill_col.scatter_(0, nan_idx, interp_vals)
            out[:, d] = torch.where(is_nan, fill_col, col)
        return out

    class DtAccessor:

        def __init__(self, df: 'DataFrame'):
            self.df = df

    def apply_melt(tensor, id_vars=None, value_vars=None, all_cols=None):
        N, D = tensor.shape
        if id_vars is None:
            id_vars = []
        if value_vars is None:
            value_vars = []
        K = len(value_vars)
        if K == 0:
            return torch.zeros(0, len(id_vars) + 2)
        if len(id_vars) > 0:
            id_tensor = tensor[:, id_vars]
        else:
            id_tensor = torch.zeros((N, 0), device=tensor.device)
        val_tensor = tensor[:, value_vars]
        id_repeated = id_tensor.repeat(K, 1)
        val_flat = val_tensor.t().reshape(-1).unsqueeze(1)
        properties = torch.arange(K, device=tensor.device, dtype=torch.float32).repeat_interleave(N).unsqueeze(1)
        result = torch.cat([id_repeated, properties, val_flat], dim=1)
        return result

    def apply_pivot_table(tensor, index=None, columns=None, values=None, aggfunc='mean', fill_value=0.0):
        N, D = tensor.shape
        if index is None:
            index = []
        if columns is None:
            columns = []
        if values is None:
            values = []
        idx_tensor = tensor[:, index].detach()
        unique_rows, row_inverse = torch.unique(idx_tensor, dim=0, return_inverse=True, sorted=True)
        num_rows = unique_rows.shape[0]
        col_tensor = tensor[:, columns].detach()
        unique_cols, col_inverse = torch.unique(col_tensor, dim=0, return_inverse=True, sorted=True)
        num_cols = unique_cols.shape[0]
        results = []
        for val_i, val_col_idx in enumerate(values):
            val_data = tensor[:, val_col_idx]
            flat_idx = row_inverse * num_cols + col_inverse
            grid_size = num_rows * num_cols
            out_flat = torch.full((grid_size,), float(fill_value), device=tensor.device, dtype=tensor.dtype)
            reduce_op = aggfunc
            if aggfunc == 'mean':
                reduce_op = 'mean'
            elif aggfunc == 'sum':
                reduce_op = 'sum'
            elif aggfunc == 'max':
                reduce_op = 'amax'
            elif aggfunc == 'min':
                reduce_op = 'amin'
            if aggfunc == 'mean':
                sum_flat = torch.zeros(grid_size, device=tensor.device, dtype=tensor.dtype)
                count_flat = torch.zeros(grid_size, device=tensor.device, dtype=tensor.dtype)
                sum_flat.scatter_add_(0, flat_idx, val_data)
                count_flat.scatter_add_(0, flat_idx, torch.ones_like(val_data))
                res_flat = sum_flat / count_flat.clamp(min=1)
                res_flat[count_flat == 0] = fill_value
            elif aggfunc == 'sum':
                res_flat = torch.zeros(grid_size, device=tensor.device, dtype=tensor.dtype)
                res_flat.scatter_add_(0, flat_idx, val_data)
            elif aggfunc == 'max':
                res_flat = torch.full((grid_size,), -float('inf'), device=tensor.device, dtype=tensor.dtype)
                res_flat.scatter_reduce_(0, flat_idx, val_data, reduce='amax', include_self=True)
                res_flat[res_flat == -float('inf')] = fill_value
            elif aggfunc == 'min':
                res_flat = torch.full((grid_size,), float('inf'), device=tensor.device, dtype=tensor.dtype)
                res_flat.scatter_reduce_(0, flat_idx, val_data, reduce='amin', include_self=True)
                res_flat[res_flat == float('inf')] = fill_value
            res_grid = res_flat.view(num_rows, num_cols)
            results.append(res_grid)
        final_grid = torch.cat(results, dim=1)
        return torch.cat([unique_rows, final_grid], dim=1)

        @property
        def year(self) -> 'DataFrame':
            return self.df.unary_op('dt_year')

        @property
        def month(self) -> 'DataFrame':
            return self.df.unary_op('dt_month')

        @property
        def day(self) -> 'DataFrame':
            return self.df.unary_op('dt_day')

        @property
        def hour(self) -> 'DataFrame':
            return self.df.unary_op('dt_hour')

        def floor(self, freq: str) -> 'DataFrame':
            """
            Floor the datetime to the specified frequency.
            e.g. 'D' (Day), 'H' (Hour), 'T' (Minute), 'S' (Second)
            """
            _new_id = self.df.ctx.get_next_id()
            params = {'freq': freq}
            return DataFrame(ctx=self.df.ctx, cols=self.df.cols, types=self.df.types, db_name=f'dt_floor_{freq}', prev_ops=ps.IRNode(target_id=_new_id, op_type='dt_floor', func_name='dt_floor', inputs=[self.df.id], params=params), id=_new_id)

        def ceil(self, freq: str) -> 'DataFrame':
            """
            Ceil the datetime to the specified frequency.
            """
            _new_id = self.df.ctx.get_next_id()
            params = {'freq': freq}
            return DataFrame(ctx=self.df.ctx, cols=self.df.cols, types=self.df.types, db_name=f'dt_ceil_{freq}', prev_ops=ps.IRNode(target_id=_new_id, op_type='dt_ceil', func_name='dt_ceil', inputs=[self.df.id], params=params), id=_new_id)

        def diff(self, periods=1) -> 'DataFrame':
            shifted = self.df.shift(periods)
            return self.df - shifted

    class StrAccessor:

        def __init__(self, df: 'DataFrame'):
            self.df = df

        def contains(self, pat: str, regex: bool=True) -> 'DataFrame':
            import re
            col_name = self.df.cols[0]
            mappings = None
            if self.df.metadata and 'string_mappings' in self.df.metadata:
                mappings = self.df.metadata['string_mappings'].get(col_name)
            if mappings is None:
                raise ValueError('String mappings not found for column.')
            matching_codes = []
            for i, s in enumerate(mappings):
                if regex:
                    if re.search(pat, str(s)):
                        matching_codes.append(i)
                elif pat in str(s):
                    matching_codes.append(i)
            _new_id = self.df.ctx.get_next_id()
            params = {'values': matching_codes}
            return DataFrame(ctx=self.df.ctx, cols=[f'{col_name}_contains_{pat}'], types=[torch.float32], db_name=f'str_contains', prev_ops=ps.IRNode(target_id=_new_id, op_type='isin', func_name='isin', inputs=[self.df.id], params=params), id=_new_id)

    def _get_dt(self):
        return DtAccessor(self)

    def _get_str(self):
        return StrAccessor(self)

    def shift(self, periods=1, fill_value=0):
        _new_id = self.ctx.get_next_id()
        return DataFrame(ctx=self.ctx, cols=self.cols, types=self.types, db_name=f'shift', prev_ops=ps.IRNode(target_id=_new_id, op_type='shift', func_name='roll', inputs=[self.id], params={'periods': periods, 'fill_value': fill_value}), id=_new_id)

    def rolling(self, window: int, min_periods: int=None, center: bool=False) -> Rolling:
        return Rolling(self, window, min_periods, center)

    def fillna(self, value: float=0.0) -> 'DataFrame':
        """Fill NaNs with a constant value."""
        _new_id = self.ctx.get_next_id()
        return DataFrame(ctx=self.ctx, cols=self.cols, types=self.types, db_name=f'fillna', prev_ops=ps.IRNode(target_id=_new_id, op_type='fillna', func_name='nan_to_num', inputs=[self.id], params={'value': value}), id=_new_id)

    def interpolate(self, method: str='linear') -> 'DataFrame':
        """
        Interpolate NaN values.
        Supports 'linear' only for now.
        """
        if method != 'linear':
            raise NotImplementedError('Only linear interpolation supported.')
        _new_id = self.ctx.get_next_id()
        return DataFrame(ctx=self.ctx, cols=self.cols, types=self.types, db_name=f'interpolate', prev_ops=ps.IRNode(target_id=_new_id, op_type='interpolate', func_name='interpolate', inputs=[self.id], params={'method': method}), id=_new_id)

    def melt(self, id_vars=None, value_vars=None, var_name=None, value_name='value') -> 'DataFrame':
        """
        Unpivot a DataFrame from wide to long format.
        """
        if id_vars is None:
            id_vars = []
        if value_vars is None:
            value_vars = [c for c in self.cols if c not in id_vars]
        _new_id = self.ctx.get_next_id()
        new_cols = id_vars + [var_name or 'variable', value_name]
        new_types = [self.types[self.columns_dict[c]] for c in id_vars] + [torch.float32, torch.float32]
        id_idx = [self.columns_dict[c] for c in id_vars]
        value_idx = [self.columns_dict[c] for c in value_vars]
        return DataFrame(ctx=self.ctx, cols=new_cols, types=new_types, db_name='melt', prev_ops=ps.IRNode(target_id=_new_id, op_type='melt', func_name='melt', inputs=[self.id], params={'id_vars': id_idx, 'value_vars': value_idx, 'var_name': var_name, 'value_name': value_name}), id=_new_id)

    def stack(self) -> 'DataFrame':
        """
        Stack the prescribed level(s) from columns to index.
        In our flat model, this essentially requires a MultiIndex logic which we lack.
        So we treat stack as `melt` of ALL columns?
        Or if we have index set?
        Assuming default pandas behavior on flat DF: Stacks all columns into a series with MultiIndex.
        Since we don't support MultiIndex effectively, `stack` is tricky.
        
        Alternative: `stack` behaves like `melt` where all cols become rows.
        """
        return self.melt(id_vars=[], value_vars=self.cols, var_name='level_1', value_name='0')

    def unstack(self, level=-1, fill_value=None) -> 'DataFrame':
        """
        Pivot a level of the (index) labels.
        Requires us to have a concept of Index.
        If we assumed the FIRST column(s) are index?
        
        Since we don't have MultiIndex, `unstack` is usually paired with `groupby`.
        `df.groupby([A, B]).agg(C).unstack()`
        
        Implementation:
        We need to perform a Pivot.
        `unstack` typically takes the last index level and makes it columns.
        
        If we implement `pivot_table` directly, it's easier.
        """
        raise NotImplementedError('unstack not fully supported without MultiIndex. Use pivot_table.')

    def pivot_table(self, values=None, index=None, columns=None, aggfunc='mean', fill_value=None) -> 'DataFrame':
        """
        Create a spreadsheet-style pivot table as a DataFrame.
        """
        if not index or not columns or (not values):
            raise ValueError('Must provide index, columns, and values.')
        cols_meta = None
        idx_indices = [self.columns_dict[c] for c in index]
        col_indices = [self.columns_dict[c] for c in columns] if isinstance(columns, list) else [self.columns_dict[columns]]
        val_indices = [self.columns_dict[c] for c in values] if isinstance(values, list) else [self.columns_dict[values]]
        new_cols = []
        _new_id = self.ctx.get_next_id()
        return DataFrame(ctx=self.ctx, cols=new_cols, types=None, db_name='pivot', prev_ops=ps.IRNode(target_id=_new_id, op_type='pivot_table', func_name='pivot_table', inputs=[self.id], params={'index': idx_indices, 'columns': col_indices, 'values': val_indices, 'aggfunc': aggfunc, 'fill_value': fill_value}), id=_new_id)

    def _delegate(func_name: str, *args, **kwargs):
        """Delegate call to the variadic_op of the first DataFrame found in args."""

        def _find_df(arg_list):
            for arg in arg_list:
                if isinstance(arg, ps.DF):
                    return arg
                if isinstance(arg, (list, tuple)):
                    found = _find_df(arg)
                    if found:
                        return found
            return None
        df = _find_df(args)
        if df:
            return df.variadic_op(func_name, *args, **kwargs)
        raise ValueError(f'First argument to {func_name} must be a DataFrame (SSA Node) or list of DFs.')

    def relu(x):
        return x.relu()

    def sigmoid(x):
        return x.sigmoid()

    def tanh(x):
        return x.tanh()

    def softmax(x, dim=1):
        return x.softmax(dim=dim)

    def exp(x):
        return x.unary_op('torch.exp')

    def log(x):
        return x.unary_op('torch.log')

    def dropout(x, p=0.5):
        return x.dropout(p=p)

    def mse(*args, **kwargs):
        return _delegate('mse', *args, **kwargs)

    def cross_entropy(*args, **kwargs):
        return _delegate('cross_entropy', *args, **kwargs)

    def l2_dist(*args, **kwargs):
        return _delegate('l2_dist', *args, **kwargs)

    def sq_l2_dist(*args, **kwargs):
        return _delegate('sq_l2_dist', *args, **kwargs)

    def add(*args, **kwargs):
        return _delegate('add', *args, **kwargs)

    def sub(*args, **kwargs):
        return _delegate('sub', *args, **kwargs)

    def mul(*args, **kwargs):
        return _delegate('mul', *args, **kwargs)

    def div(*args, **kwargs):
        return _delegate('div', *args, **kwargs)

    def matmul(*args, **kwargs):
        return _delegate('matmul', *args, **kwargs)

    def to_tensor(obj, dtype=torch.float32):
        if isinstance(obj, torch.Tensor):
            return obj.to(dtype)
        if hasattr(obj, 'values'):
            v = obj.values
            if isinstance(v, torch.Tensor):
                return v.to(dtype)
            if isinstance(v, np.ndarray):
                return torch.from_numpy(v.astype(np.float32)).to(dtype)
            return torch.tensor(v, dtype=dtype)
        if isinstance(obj, (np.ndarray, list)):
            return torch.tensor(obj, dtype=dtype)
        raise ValueError(f'Cannot convert {type(obj)} to tensor')

    def stack(inputs: list, dim=1):
        """
        Stacks a list of DataFrames or Tensors into a single DataFrame (Tensor).
        Used for vector construction syntax [a, b, c].
        Supports both Eager and Symbolic modes.
        """
        tensors = []
        ctx = None
        input_ids = []
        is_symbolic = False
        for x in inputs:
            if hasattr(x, 'ctx') and x.ctx:
                ctx = x.ctx
            if hasattr(x, 'values') and x.values is None:
                is_symbolic = True
        if is_symbolic:
            if not ctx:
                raise ValueError('Symbolic stack requires context.')
            for x in inputs:
                input_ids.append(x.id if hasattr(x, 'id') else str(x))
            _new_id = ctx.get_next_id()
            cols = [f'c{i}' for i in range(len(inputs))]
            types = [torch.float32] * len(inputs)
            res = DataFrame(ctx=ctx, cols=cols, types=types, id=_new_id)
            res.mk_node(_new_id)
            node = ps.IRNode(target_id=res.id, op_type='variadic_op', func_name='cat', inputs=input_ids, params={'dim': dim})
            ctx.ops_log[res.id] = node
            res.prev_ops = node
            return res
        for x in inputs:
            if hasattr(x, 'values'):
                tensors.append(x.values)
                if ctx is None and hasattr(x, 'ctx'):
                    ctx = x.ctx
                input_ids.append(x.id if hasattr(x, 'id') else str(x))
            elif isinstance(x, torch.Tensor):
                tensors.append(x)
                input_ids.append(str(x))
            else:
                tensors.append(torch.tensor(x))
                input_ids.append(str(x))
        if not tensors:
            return DataFrame({}, ctx=ctx)
        normalized_tensors = []
        for t in tensors:
            if t.ndim == 1:
                normalized_tensors.append(t.view(-1, 1))
            else:
                normalized_tensors.append(t)
        res_tensor = torch.cat(normalized_tensors, dim=dim)
        cols = [f'c{i}' for i in range(res_tensor.shape[1])]
        types = [torch.float32] * len(cols)
        _new_id = ctx.get_next_id() if ctx else f'stack_{xxhash.xxh64(str(tensors)).hexdigest()}'
        res = DataFrame(ctx=ctx, cols=cols, types=types, id=_new_id)
        res._data_tensor = res_tensor
        if ctx:
            res.mk_node(_new_id)
            node = ps.IRNode(target_id=res.id, op_type='variadic_op', func_name='cat', inputs=input_ids, params={'dim': dim})
            ctx.ops_log[res.id] = node
            res.prev_ops = node
        return res

    def mul_broadcast(lhs, rhs):
        """
        Multiplies two tensors with automatic broadcasting for 1D cases (Cross Join Support).
        If inputs are 1D and shapes differ (e.g. 10 and 7), it broadcasts to (N, M).
        """
        if hasattr(lhs, 'values'):
            lhs = lhs.values
        if hasattr(rhs, 'values'):
            rhs = rhs.values
        if not isinstance(lhs, torch.Tensor):
            lhs = torch.tensor(lhs)
        if not isinstance(rhs, torch.Tensor):
            rhs = torch.tensor(rhs)
        if lhs.ndim == 1 and rhs.ndim == 1 and (lhs.shape != rhs.shape):
            return lhs.view(-1, 1) * rhs.view(1, -1)
        return lhs * rhs

    def relu(x):
        """
        Applies ReLU activation. Returns a DataFrame to support chaining.
        Supports both Eager (values present) and Symbolic (graph building) modes.
        """
        ctx = None
        if hasattr(x, 'ctx'):
            ctx = x.ctx
        val = None
        if hasattr(x, 'values'):
            val = x.values
        elif isinstance(x, torch.Tensor):
            val = x
        if val is not None:
            res_tensor = torch.relu(val)
            cols = x.cols if hasattr(x, 'cols') else [f'c{i}' for i in range(res_tensor.shape[1])]
            types = [torch.float32] * len(cols)
            _new_id = ctx.get_next_id() if ctx else f'relu_{xxhash.xxh64(str(val)).hexdigest()}'
            res = DataFrame(ctx=ctx, cols=cols, types=types, id=_new_id)
            res._data_tensor = res_tensor
            if ctx:
                res.mk_node(_new_id)
                input_id = x.id if hasattr(x, 'id') else str(x)
                ctx.ops_log[res.id] = ps.IRNode(target_id=res.id, op_type='variadic_op', func_name='relu', inputs=[input_id])
            return res
        if ctx:
            cols = x.cols if hasattr(x, 'cols') else []
            types = x.types if hasattr(x, 'types') else []
            shape = x.shape if hasattr(x, 'shape') else None
            _new_id = ctx.get_next_id()
            res = DataFrame(ctx=ctx, cols=cols, types=types, id=_new_id, shape=shape)
            res.mk_node(_new_id)
            input_id = x.id if hasattr(x, 'id') else str(x)
            node = ps.IRNode(target_id=res.id, op_type='variadic_op', func_name='relu', inputs=[input_id])
            ctx.ops_log[res.id] = node
            res.prev_ops = node
            return res
        raise ValueError('pp.relu input has no values and no context for symbolic execution.')

    def abs(x):
        """Alias for x.abs() or torch.abs(x)"""
        if hasattr(x, 'abs'):
            return x.abs()
        import torch
        return torch.abs(x)
finally:
    system.watchdog.stop()
    system.exit_sandbox()