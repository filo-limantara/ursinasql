import traceback
import logging as _logging
import torch
import torch.nn as nn
import ursina_torch as pp
from ursina_torch.dataframe import DataFrame
import ursina_torch.ssa as ps
import numpy as np
import torch.optim as optim
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb
import ursina_torch.lineage as _lin
_logger = _logging.getLogger(__name__)

def execute_script(param_dict):
    ctx = None
    for v in param_dict.values():
        if hasattr(v, 'ctx') and isinstance(v.ctx, ps.CTX):
            ctx = v.ctx
            break
        elif hasattr(v, 'ctx') and hasattr(v.ctx, 'ops_log'):
            found_ctx = v.ctx
            # If it's already a ps.CTX wrapper, use directly
            if isinstance(found_ctx, ps.CTX):
                ctx = found_ctx
            else:
                # Wrap a core CTX in the PyTorch-specific CTX 
                ctx = ps.CTX.__new__(ps.CTX)
                ctx.core = found_ctx
                ctx.forward_input_varname = "x"
                ctx.training_spec = None
            break
    if ctx is None:
        ctx = ps.CTX()
    
    class ParameterContext:
        def __getitem__(self, key):
            return getattr(self, key)
    p = ParameterContext()

    def Inplace(base_cls):
        class _Inplace(base_cls): pass
        return _Inplace
    def Optimized(base_cls):
        class _Optimized(base_cls): pass
        return _Optimized
        
    class SymbolicLinear(nn.Module):
        def __init__(self, in_features, out_features, bias=True):
            super().__init__()
            self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
            if bias: self.bias = nn.Parameter(torch.Tensor(out_features))
            else: self.register_parameter('bias', None)
        def forward(self, x): return None
        
    def Tensor(*dims, **kwargs): return pp.DataFrame()

    def get_table(name):
        if isinstance(name, list): name = name[0]
        name_str = name.strip("'").strip('"') if isinstance(name, str) else name
        val = param_dict.get(name_str)
        
        # BRIDGE-2: Resolve from catalog if not found in param_dict
        if val is None and '_catalog' in param_dict:
            try:
                _handle = param_dict['_catalog'].load(name_str)
                val = _handle.to_pandas()
                param_dict[name_str] = val  # Cache for reuse within this script
            except (FileNotFoundError, KeyError):
                pass
        
        import pandas as pd
        if isinstance(val, pd.DataFrame) and not isinstance(val, (pp.DataFrame, ps.DF)):
             val = pp.from_pandas(val, ctx=ctx)
             param_dict[name_str] = val
        
        if hasattr(ctx, 'exec_locals') and name_str not in ctx.exec_locals:
             ctx.exec_locals[name_str] = val
             if hasattr(ctx, 'hash_table') and getattr(val, 'id', None) is not None:
                  ctx.hash_table[val.id] = val
             if hasattr(ctx, 'ops_log') and getattr(val, 'prev_ops', None) is not None:
                  ctx.ops_log[val.id] = val.prev_ops
             
        return val

    def _udtf_dispatch(func_name, *args, **kwargs):
        if not args:
            raise ValueError(f"Table function '{func_name}' requires a target table as its first argument.")
        target_table = args[0]
        extra_args = args[1:]
        if isinstance(target_table, str):
            target_table = get_table(target_table)

        method = getattr(target_table, func_name, None)
        if method is not None and getattr(method, '_is_relational_tensor', False):
            res = method(*extra_args, **kwargs)
        elif hasattr(param_dict.get('_sql_ctx'), 'functions') and func_name in param_dict['_sql_ctx'].functions:
            fn = param_dict['_sql_ctx'].functions[func_name]
            res = fn(target_table, *extra_args, **kwargs)
        elif method is not None and callable(method):
            res = method(*extra_args, **kwargs)
        elif func_name in param_dict and callable(param_dict[func_name]):
            res = param_dict[func_name](target_table, *extra_args, **kwargs)
        else:
            raise AttributeError(f"Table '{target_table}' has no relational tensor method '{func_name}'")

        # Disallow raw pandas.DataFrame from breaking the autograd graph!
        import pandas as pd
        if isinstance(res, pd.DataFrame) and not isinstance(res, (pp.DataFrame, ps.DF)):
            res = pp.from_pandas(res, ctx=ctx)

        from ursinas_core.decorators import validate_relational_tensor_output
        return validate_relational_tensor_output(res, func_name=func_name)

    def search(*args, **kwargs): return _udtf_dispatch('search', *args, **kwargs)
    def head(*args, **kwargs): return _udtf_dispatch('head', *args, **kwargs)
    def tail(*args, **kwargs): return _udtf_dispatch('tail', *args, **kwargs)
    def sample(*args, **kwargs): return _udtf_dispatch('sample', *args, **kwargs)
        
    def resolve_col(name, param_dict):
        if name == 'True': return True
        if name == 'False': return False
        
        res = get_table(name)
        if res is None:
            for key, value in param_dict.items():
                 tbl = get_table(key)
                 if hasattr(tbl, 'columns') and name in tbl.columns:
                     res = tbl[name]
                     break
                 if isinstance(tbl, dict) and name in tbl:
                     res = tbl[name]
                     break
                     
        if res is None:
            raise KeyError(f"Column '{name}' not found in params or tables: {list(param_dict.keys())}")
            
        if isinstance(res, (pp.DataFrame, ps.DF)):
             return res
             
        if hasattr(res, 'values'):
             import torch
             res = torch.tensor(res.values, dtype=torch.float32)
             if len(res.shape) == 1: res = res.unsqueeze(1)
             
        return res

    def symbolic_cat(tensors, dim=1):
        import torch
        if any(isinstance(t, (pp.DataFrame, ps.DF)) for t in tensors):
             ctx = None
             cols = []
             for t in tensors:
                 if isinstance(t, (pp.DataFrame, ps.DF)):
                     ctx = t.ctx
                     if t.cols: cols.extend(t.cols)
                     else: cols.append('unknown') 
                 else:
                     cols.append('tensor')
             op_id = ctx.get_next_id('cat_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='my_vector_stack', inputs=[t.id if hasattr(t, 'id') else t for t in tensors], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=cols, types=[torch.float32] * len(cols))
        return torch.cat(tensors, dim=dim)
        
    def my_concat(*args): return pp.DataFrame()
    def my_vector_stack(*args):
        tensors = []
        for x in args:
            if isinstance(x, (list, tuple)): tensors.extend(x) 
            else: tensors.append(x)
        cleaned = []
        for t in tensors:
            if hasattr(t, '_data_tensor'): t = t._data_tensor
            elif hasattr(t, 'values') and hasattr(t.values, 'ndim'): t = t.values
            elif hasattr(t, 'values') and isinstance(t.values, torch.Tensor): t = t.values
            if hasattr(t, 'ndim') and t.ndim == 1: cleaned.append(t.unsqueeze(1))
            else: cleaned.append(t)
        res = torch.cat(cleaned, dim=1)
        return res

    ctx.exec_globals['vector_seq'] = my_vector_stack
    ctx.exec_globals['my_concat'] = my_concat

    def symbolic_relu(x):
        if hasattr(x, 'relu'): return x.relu()
        import torch.nn.functional as F
        return F.relu(x)
    def symbolic_sigmoid(x):
        if hasattr(x, 'sigmoid'): return x.sigmoid()
        import torch.nn.functional as F
        return F.sigmoid(x)
    def symbolic_tanh(x):
        if hasattr(x, 'tanh'): return x.tanh()
        import torch.nn.functional as F
        return F.tanh(x)
    def symbolic_softmax(x, temperature=1.0):
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
             ctx = getattr(x, 'ctx', None)
             in_id = getattr(x, 'id', x)
             op_id = ctx.get_next_id('softmax_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_norm.softmax', inputs=[in_id], params={'temperature': temperature})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'{c}_softmax' for c in x.cols] if hasattr(x, 'cols') and x.cols else ['softmax'], types=[torch.float32]*(len(x.cols) if hasattr(x, 'cols') and x.cols else 1))
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.normalizers as _norm
        return _norm.softmax(_get_val(x), temperature=temperature)

    def symbolic_l1norm(x):
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
             ctx = getattr(x, 'ctx', None)
             in_id = getattr(x, 'id', x)
             op_id = ctx.get_next_id('l1norm_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_norm.l1norm', inputs=[in_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'{c}_l1norm' for c in x.cols] if hasattr(x, 'cols') and x.cols else ['l1norm'], types=[torch.float32]*(len(x.cols) if hasattr(x, 'cols') and x.cols else 1))
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.normalizers as _norm
        return _norm.l1norm(_get_val(x))

    def symbolic_l2norm(x):
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
             ctx = getattr(x, 'ctx', None)
             in_id = getattr(x, 'id', x)
             op_id = ctx.get_next_id('l2norm_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_norm.l2norm', inputs=[in_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'{c}_l2norm' for c in x.cols] if hasattr(x, 'cols') and x.cols else ['l2norm'], types=[torch.float32]*(len(x.cols) if hasattr(x, 'cols') and x.cols else 1))
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.normalizers as _norm
        return _norm.l2norm(_get_val(x))

    def symbolic_minmaxnorm(x):
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
             ctx = getattr(x, 'ctx', None)
             in_id = getattr(x, 'id', x)
             op_id = ctx.get_next_id('minmaxnorm_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_norm.minmaxnorm', inputs=[in_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'{c}_minmaxnorm' for c in x.cols] if hasattr(x, 'cols') and x.cols else ['minmaxnorm'], types=[torch.float32]*(len(x.cols) if hasattr(x, 'cols') and x.cols else 1))
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.normalizers as _norm
        return _norm.minmaxnorm(_get_val(x))

    def symbolic_lxnorm(x, order=2.0):
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
             ctx = getattr(x, 'ctx', None)
             in_id = getattr(x, 'id', x)
             op_id = ctx.get_next_id('lxnorm_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_norm.lxnorm', inputs=[in_id], params={'order': order})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'{c}_lxnorm' for c in x.cols] if hasattr(x, 'cols') and x.cols else ['lxnorm'], types=[torch.float32]*(len(x.cols) if hasattr(x, 'cols') and x.cols else 1))
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.normalizers as _norm
        return _norm.lxnorm(_get_val(x), order=order)

    def symbolic_wtaver(weights, features):
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [weights, features])
        if is_sym:
             ctx = getattr(weights, 'ctx', getattr(features, 'ctx', None))
             w_id = getattr(weights, 'id', weights)
             f_id = getattr(features, 'id', features)
             op_id = ctx.get_next_id('wtaver_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='_defuz.wtaver', inputs=[w_id, f_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['wtaver'], types=[torch.float32])
        def _get_val(t):
             if hasattr(t, '_data_tensor'): return t._data_tensor
             if hasattr(t, 'values'): 
                  v = t.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return t
        import ursina_torch.defuzzification as _defuz
        return _defuz.wtaver(_get_val(weights), _get_val(features))

    def symbolic_matmul(a, b):
        def _to_tensor(x):
             if hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__):
                 return x
             if callable(getattr(x, 'values', None)):
                 pass
             elif hasattr(x, 'values'):
                 res = torch.tensor(x.values, dtype=torch.float32)
                 if len(res.shape) == 1: res = res.unsqueeze(1)
                 return res
             if isinstance(x, (list, tuple)): return torch.tensor(x, dtype=torch.float32)
             return x
        ta = _to_tensor(a)
        tb = _to_tensor(b)
        
        chunk_size = getattr(a, 'chunk_size', None) or getattr(b, 'chunk_size', None)
        
        if hasattr(ta, '__class__') and ('DataFrame' in ta.__class__.__name__ or 'DF' in ta.__class__.__name__ or 'Series' in ta.__class__.__name__):
             ctx = getattr(ta, 'ctx', getattr(tb, 'ctx', None))
             a_id = getattr(ta, 'id', ta)
             b_id = getattr(tb, 'id', tb)
             op_id = ctx.get_next_id('matmul_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.matmul', inputs=[a_id, b_id], params={})
             ctx.ops_log[op_id] = node
             cols = ['result']
             shape_val = getattr(tb, 'shape', []) or []
             if shape_val and len(shape_val) >= 2:
                  cols = [f'features_{i}' for i in range(shape_val[-1])]
             res_df = pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=cols, types=[torch.float32]*len(cols))
             if chunk_size: res_df.chunk_size = chunk_size
             return res_df
             
        if chunk_size:
            res = []
            for chunk in torch.split(ta, chunk_size, dim=0):
                if hasattr(chunk, 'matmul'):
                    res.append(chunk.matmul(tb))
                else:
                    res.append(torch.matmul(chunk, tb))
            return torch.cat(res, dim=0)
            
        if hasattr(ta, 'matmul'): return ta.matmul(tb)
        return torch.matmul(ta, tb)

    def symbolic_cross_entropy(input, target):
        if hasattr(input, 'cross_entropy'): return input.cross_entropy(target)
        
        # Symbolic logic
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [input, target])
        if is_sym:
             ctx = getattr(input, 'ctx', getattr(target, 'ctx', None))
             in_id = getattr(input, 'id', input)
             tgt_id = getattr(target, 'id', target)
             op_id = ctx.get_next_id('loss_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.cross_entropy', inputs=[in_id, tgt_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['loss'], types=[torch.float32])

        import torch.nn.functional as F
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        
        tgt = _get_val(target)
        if tgt.dtype != torch.long and (tgt.ndim == 1 or (tgt.ndim == 2 and tgt.shape[1] == 1)):
             tgt = tgt.long()
        if tgt.ndim == 2 and tgt.shape[1] == 1:
             tgt = tgt.squeeze(1)
        
        return F.cross_entropy(_get_val(input), tgt)

    def symbolic_mse_loss(input, target):
        if hasattr(input, 'mse_loss'): return input.mse_loss(target)
        
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [input, target])
        if is_sym:
             ctx = getattr(input, 'ctx', getattr(target, 'ctx', None))
             in_id = getattr(input, 'id', input)
             tgt_id = getattr(target, 'id', target)
             op_id = ctx.get_next_id('loss_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.mse_loss', inputs=[in_id, tgt_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['loss'], types=[torch.float32])

        import torch.nn.functional as F
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        p = _get_val(input)
        t = _get_val(target)
        p_vec = p.view(-1, 1) if p.ndim == 1 else p
        t_vec = t.float().view_as(p_vec) if (isinstance(t, torch.Tensor) and t.dtype != torch.float32) else t.view_as(p_vec)
        return F.mse_loss(p_vec, t_vec)

    def symbolic_mean(input):
        if hasattr(input, 'mean'): return input.mean()
        is_sym = hasattr(input, '__class__') and ('DataFrame' in input.__class__.__name__ or 'DF' in input.__class__.__name__ or 'Series' in input.__class__.__name__)
        if is_sym:
             ctx = getattr(input, 'ctx', None)
             in_id = getattr(input, 'id', input)
             op_id = ctx.get_next_id('mean_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.mean', inputs=[in_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['mean'], types=[torch.float32])
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        return torch.mean(_get_val(input))

    def symbolic_similarity(a, b, eins="i,j->i"):
        if hasattr(a, 'similarity'): return a.similarity(b, eins)
        
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [a, b])
        if is_sym:
             ctx = getattr(a, 'ctx', getattr(b, 'ctx', None))
             a_id = getattr(a, 'id', a)
             b_id = getattr(b, 'id', b)
             op_id = ctx.get_next_id('sim_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='similarity', inputs=[a_id, b_id], params={'eins': eins})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['similarity'], types=[torch.float32])

        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        return torch.einsum(eins, _get_val(a), _get_val(b))

    def symbolic_regr_cov(a, b, correction=0):
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [a, b])
        if is_sym:
             ctx = getattr(a, 'ctx', getattr(b, 'ctx', None))
             a_id = getattr(a, 'id', a)
             b_id = getattr(b, 'id', b)
             op_id = ctx.get_next_id('cov_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='regr_cov', inputs=[a_id, b_id], params={'correction': correction})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['regr_cov'], types=[torch.float32])
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        return torch.cov(torch.stack([_get_val(a).view(-1), _get_val(b).view(-1)]), correction=correction)[0, 1]

    def symbolic_regr_corr(a, b):
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [a, b])
        if is_sym:
             ctx = getattr(a, 'ctx', getattr(b, 'ctx', None))
             a_id = getattr(a, 'id', a)
             b_id = getattr(b, 'id', b)
             op_id = ctx.get_next_id('corr_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='regr_corr', inputs=[a_id, b_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['regr_corr'], types=[torch.float32])
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        return torch.corrcoef(torch.stack([_get_val(a).view(-1), _get_val(b).view(-1)]))[0, 1]

    def symbolic_cosine_similarity(a, b):
        if hasattr(a, 'cosine_similarity'): return a.cosine_similarity(b)
        
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [a, b])
        if is_sym:
             ctx = getattr(a, 'ctx', getattr(b, 'ctx', None))
             a_id = getattr(a, 'id', a)
             b_id = getattr(b, 'id', b)
             op_id = ctx.get_next_id('cosim_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.cosine_similarity', inputs=[a_id, b_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['cosine_similarity'], types=[torch.float32])

        import torch.nn.functional as F
        def _get_val(x):
             if hasattr(x, '_data_tensor'): return x._data_tensor
             if hasattr(x, 'values'): 
                  v = x.values
                  if hasattr(v, 'ndim'): return v
                  return torch.tensor(v, dtype=torch.float32)
             return x
        return F.cosine_similarity(_get_val(a), _get_val(b))


    def symbolic_one_hot(x, num_classes=-1):
        if hasattr(x, 'one_hot'): return x.one_hot(num_classes)
        is_sym = hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__)
        if is_sym:
            ctx = getattr(x, 'ctx', None)
            x_id = getattr(x, 'id', x)
            op_id = ctx.get_next_id('onehot_')
            node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.one_hot', inputs=[x_id], params={'num_classes': num_classes})
            ctx.ops_log[op_id] = node
            n_cols = num_classes if (isinstance(num_classes, int) and num_classes > 0) else 1
            return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=[f'c_{i}' for i in range(n_cols)], types=[torch.float32] * n_cols)
        def _get_val(x):
            if hasattr(x, '_data_tensor'): return x._data_tensor
            if hasattr(x, 'values'): return torch.as_tensor(x.values)
            return x
        v = _get_val(x)
        if not isinstance(v, torch.Tensor):
            v = torch.as_tensor(v)
        return F.one_hot(v.long(), num_classes=num_classes).float()

    def symbolic_bce_loss(input, target):
        if hasattr(input, 'bce_loss'): return input.bce_loss(target)
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [input, target])
        if is_sym:
             ctx = getattr(input, 'ctx', getattr(target, 'ctx', None))
             in_id = getattr(input, 'id', input)
             tgt_id = getattr(target, 'id', target)
             op_id = ctx.get_next_id('loss_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.binary_cross_entropy', inputs=[in_id, tgt_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['loss'], types=[torch.float32])
        p = input.values if hasattr(input, 'values') else input
        t = target.values if hasattr(target, 'values') else target
        p_vec = p.view(-1, 1) if p.ndim == 1 else p
        t_vec = t.float().view_as(p_vec)
        import torch.nn.functional as F
        return F.binary_cross_entropy(p_vec.clamp(1e-7, 1.0 - 1e-7), t_vec)

    def symbolic_bce_with_logits_loss(input, target):
        if hasattr(input, 'bce_with_logits_loss'): return input.bce_with_logits_loss(target)
        is_sym = any(hasattr(x, '__class__') and ('DataFrame' in x.__class__.__name__ or 'DF' in x.__class__.__name__ or 'Series' in x.__class__.__name__) for x in [input, target])
        if is_sym:
             ctx = getattr(input, 'ctx', getattr(target, 'ctx', None))
             in_id = getattr(input, 'id', input)
             tgt_id = getattr(target, 'id', target)
             op_id = ctx.get_next_id('loss_')
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='torch.nn.functional.binary_cross_entropy_with_logits', inputs=[in_id, tgt_id], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=['loss'], types=[torch.float32])
        p = input.values if hasattr(input, 'values') else input
        t = target.values if hasattr(target, 'values') else target
        p_vec = p.view(-1, 1) if p.ndim == 1 else p
        t_vec = t.float().view_as(p_vec)
        import torch.nn.functional as F
        return F.binary_cross_entropy_with_logits(p_vec, t_vec)

    Linear = SymbolicLinear
    relu = symbolic_relu
    sigmoid = symbolic_sigmoid
    tanh = symbolic_tanh
    softmax = symbolic_softmax
    l1norm = symbolic_l1norm
    l2norm = symbolic_l2norm
    minmaxnorm = symbolic_minmaxnorm
    lxnorm = symbolic_lxnorm
    wtaver = symbolic_wtaver
    matmul = symbolic_matmul
    cross_entropy = symbolic_cross_entropy
    sparse_cross_entropy = symbolic_cross_entropy
    one_hot = symbolic_one_hot
    onehot = symbolic_one_hot
    def symbolic_features(input):
        return input

    bce_loss = symbolic_bce_loss
    bce = symbolic_bce_loss
    binary_cross_entropy = symbolic_bce_loss
    bce_with_logits_loss = symbolic_bce_with_logits_loss
    binary_cross_entropy_with_logits = symbolic_bce_with_logits_loss
    mse_loss = symbolic_mse_loss
    mse = symbolic_mse_loss
    mean_squared_error = symbolic_mse_loss
    mean = symbolic_mean
    similarity = symbolic_similarity
    cosine_similarity = symbolic_cosine_similarity
    regr_cov = symbolic_regr_cov
    regr_corr = symbolic_regr_corr
    features = symbolic_features

    # SEC (C3): Do NOT use globals() — keep table refs in scoped dict only.
    # Tables are accessible via get_table() which already handles resolution.
    _table_locals = {}
    for k, v in param_dict.items():
        if k.startswith('_'):  # Skip internal keys like _catalog
            continue
        _table_locals[k] = get_table(k)
        
    try:
        df_1 = get_table('df_data')
        res_2 = DataFrame(data={'alpha': df_1['col_a'], 'beta': df_1['col_b']}, ctx=ctx)
        
        __result_var_name__ = 'res_2'
        return locals()
    except Exception as e:
        _logger.error('ERROR executing script:', exc_info=True)
        raise e