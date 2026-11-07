import traceback
import logging as _logging
import torch
import torch.nn as nn
import ursina_torch as pp
import ursina_torch.ssa as ps
import numpy as np
import torch.optim as optim
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb
_logger = _logging.getLogger(__name__)

def execute_script(param_dict):
    ctx = None
    for v in param_dict.values():
        if hasattr(v, 'ctx') and isinstance(v.ctx, ps.CTX):
            ctx = v.ctx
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
        return F.cross_entropy(_get_val(input), _get_val(target))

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

    Linear = SymbolicLinear
    sigmoid = symbolic_sigmoid
    tanh = symbolic_tanh
    softmax = symbolic_softmax
    matmul = symbolic_matmul
    cross_entropy = symbolic_cross_entropy
    mse_loss = symbolic_mse_loss

    # SEC (C3): Do NOT use globals() — keep table refs in scoped dict only.
    # Tables are accessible via get_table() which already handles resolution.
    _table_locals = {}
    for k, v in param_dict.items():
        if k.startswith('_'):  # Skip internal keys like _catalog
            continue
        _table_locals[k] = get_table(k)
        
    try:
        df_1 = get_table('df_random_projection_w')
        res_2 = pp.concat([df_1['wsl'], df_1['wsw'], df_1['wpl'], df_1['wpw']], axis=1)
        rplw = res_2
        df_3 = get_table('df_random_projection_b')
        res_4 = pp.concat([df_3['b1'], df_3['b2'], df_3['b3'], df_3['b4'], df_3['b5'], df_3['b6'], df_3['b7']], axis=1)
        rplb = res_4
        p.w2 = pp.parameter(ctx, 'w2', shape=(7, 14), init_df='df_optimizable_w', optimized=True, inplace=True)
        p.b2 = pp.parameter(ctx, 'b2', shape=(14,), init_df='df_optimizable_b', optimized=True, inplace=True)
        p.w3 = pp.parameter(ctx, 'w3', shape=(14, 3), init='xavier', optimized=True)
        p.b3 = pp.parameter(ctx, 'b3', shape=(3,), init='xavier', optimized=True)
        df_5 = get_table('df_iris')
        df_6 = df_5.dot_join(rplw, fx=lambda i, j: i * j, on_left=['sl', 'sw', 'pl', 'pw'], on_right=['wsl', 'wsw', 'wpl', 'wpw'])
        df_6 = (df_6).rename('h1_dot_w')
        df_7 = rplb
        df_8 = df_6.merge(df_7, how='inner', left_on=[], right_on=[])
        add_9 = df_8['h1_dot_w'] + df_8['bias']
        res_10 = pp.concat([(add_9).rename('h1')], axis=1)
        layer1 = res_10
        df_11 = layer1
        res_12 = pp.concat([(None).rename('h1')], axis=1)
        layer1_detailed = res_12
        df_13 = layer1
        fn_14 = matmul(df_13['h1'], p.w2)
        add_15 = fn_14 + p.b2
        res_16 = pp.concat([(add_15).rename('h2')], axis=1)
        layer2 = res_16
        df_17 = layer2
        fn_18 = matmul(df_17['h2'], p.w3)
        add_19 = fn_18 + p.b3
        res_20 = pp.concat([(add_19).rename('logits')], axis=1)
        forward = res_20
        fn_22 = cross_entropy(forward['logits'], df_5['target'])
        # Training Configuration
        spec_23 = ps.TrainingSpec(lr=0.001, epochs=10, optimizer='adam', batch_size=None)
        ModelClass_24 = ps.pytorch_compile(forward, classtype='classifier')
        model_25 = ModelClass_24(training_spec=spec_23)
        if 'df_iris' in param_dict:
            _X = param_dict['df_iris']
            _y = _X['target'] if hasattr(_X, 'columns') and 'target' in _X.columns else None
            if _y is not None:
                model_25.fit(_X, _y)
        
        __result_var_name__ = 'forward'
        return locals()
    except Exception as e:
        _logger.error('ERROR executing script:', exc_info=True)
        raise e