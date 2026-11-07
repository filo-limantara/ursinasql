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
    
    class ParameterContext: pass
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
             
        return val
        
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
             node = ps.IRNode(target_id=op_id, op_type='variadic_op', func_name='my_concat', inputs=[t.id if hasattr(t, 'id') else t for t in tensors], params={})
             ctx.ops_log[op_id] = node
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=cols, types=[torch.float32] * len(cols))
        import torch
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
        return res.unsqueeze(1)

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
    def symbolic_softmax(x, dim=None):
        if hasattr(x, 'softmax'): return x.softmax(dim=dim)
        import torch.nn.functional as F
        return F.softmax(x, dim=dim)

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
             return pp.DataFrame(ctx=ctx, id=op_id, prev_ops=node, cols=cols, types=[torch.float32]*len(cols))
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
        return F.mse_loss(_get_val(input), _get_val(target))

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

    Linear = SymbolicLinear
    sigmoid = symbolic_sigmoid
    tanh = symbolic_tanh
    softmax = symbolic_softmax
    matmul = symbolic_matmul
    cross_entropy = symbolic_cross_entropy
    mse_loss = symbolic_mse_loss
    mean = symbolic_mean

    # SEC (C3): Do NOT use globals() — keep table refs in scoped dict only.
    # Tables are accessible via get_table() which already handles resolution.
    _table_locals = {}
    for k, v in param_dict.items():
        if k.startswith('_'):  # Skip internal keys like _catalog
            continue
        _table_locals[k] = get_table(k)
        
    try:
        p.w = pp.parameter(ctx, 'w', shape=(4, 3), optimized=True)
        p.b = pp.parameter(ctx, 'b', shape=(3,), optimized=True)
        df_1 = get_table('df_iris')
        fn_2 = matmul(df_1['features'], p.w)
        add_3 = fn_2 + p.b
        res_4 = DataFrame(data={'logits': add_3}, ctx=ctx)
        forward = res_4
        fn_6 = cross_entropy(forward['logits'], df_1['target'])
        # Training Configuration
        spec_7 = ps.TrainingSpec(lr=0.01, epochs=10, optimizer='adam', batch_size=None, loss_var_name=fn_6.id if fn_6 is not None else None, use_fabric=True)
        ModelClass_8 = ps.pytorch_compile(forward, classtype='classifier', loss_var_name=fn_6.id if fn_6 is not None else None)
        model_9 = ModelClass_8(training_spec=spec_7)
        model_9.fit(None, None)
        
        __result_var_name__ = 'model_9'
        return locals()
    except Exception as e:
        _logger.error('ERROR executing script:', exc_info=True)
        raise e