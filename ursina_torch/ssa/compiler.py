import os
# HMAC-SHA256: 01fdb24766d4576a6655d8980c96ef3ea67cef77fbbb19ee62b275a51efc3002
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:
    from .ir import *
    import torch
    import numpy as np
    import sys
    from solidthon.system import system
    system.exit_sandbox()
    import os

    def _parse_cols_idx_list(cols_idx):
        if cols_idx is None or cols_idx == '':
            return None
        if isinstance(cols_idx, (list, tuple)):
            return [int(c) for c in cols_idx]
        if isinstance(cols_idx, int):
            return [cols_idx]
        if isinstance(cols_idx, str):
            s = cols_idx.strip()
            if ':' in s and ',' not in s:
                parts = s.split(':')
                if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                    return list(range(int(parts[0].strip()), int(parts[1].strip())))
                return None
            items = [x.strip() for x in s.split(',') if x.strip()]
            if items and all(it.lstrip('-').isdigit() for it in items):
                return [int(it) for it in items]
        return None

    def _format_cols_slice(cols):
        if len(cols) >= 1 and cols == list(range(cols[0], cols[-1] + 1)):
            return f"{cols[0]}:{cols[-1] + 1}"
        return "[" + ", ".join(str(c) for c in cols) + "]"

    def _render_const_literal(obj):
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 0:
                return f'torch.tensor({repr(obj.item())}, dtype={obj.dtype})'
            if obj.numel() <= 1024:
                return f'torch.tensor({repr(obj.detach().cpu().tolist())}, dtype={obj.dtype})'
        r = repr(obj)
        if r.startswith('tensor('):
            return 'torch.' + r
        return r

    def _infer_node_width(uid, ops_log, hash_table, memo):
        if not isinstance(uid, str):
            return 1
        if uid in memo:
            return memo[uid]
        memo[uid] = -1
        obj = hash_table.get(uid) if hash_table else None
        w = -1
        if obj is not None:
            col_widths = getattr(obj, '_col_widths', None)
            cols = getattr(obj, 'cols', None)
            cw_sum = sum(int(col_widths.get(c, 1)) for c in cols) if (col_widths and cols) else 0
            schema_w = -1
            if hasattr(obj, 'resolve_schema'):
                schema = obj.resolve_schema()
                if schema and schema.shape and len(schema.shape) >= 2 and schema.shape[-1] and schema.shape[-1] > 0:
                    schema_w = int(schema.shape[-1])
                elif cw_sum > 0:
                    schema_w = cw_sum
                elif schema and schema.columns:
                    schema_w = len(schema.columns)
            w = max(schema_w, cw_sum) if cw_sum > 0 else schema_w
            if w <= 0 and cols:
                w = len(cols)
            if w <= 0 and hasattr(obj, '_data_tensor') and isinstance(obj._data_tensor, torch.Tensor):
                w = int(obj._data_tensor.shape[1]) if obj._data_tensor.ndim > 1 else 1
        if w <= 0 and uid in ops_log:
            ir = ops_log[uid]
            if ir.op_type == 'select':
                cols = _parse_cols_idx_list(ir.params.get('cols_idx'))
                if cols is not None:
                    w = len(cols)
            elif ir.op_type in ('combine_dfs', 'concat'):
                if ir.op_type == 'combine_dfs' or ir.params.get('axis', 0) == 1:
                    widths = [_infer_node_width(i.id if hasattr(i, 'id') else i, ops_log, hash_table, memo) for i in ir.inputs]
                    if widths and all(cw > 0 for cw in widths):
                        w = sum(widths)
            elif ir.op_type in ('squeeze', 'unary_op', 'dropout', 'fast_softmax', 'softmax', 'entmax15', 'entmax_elastic'):
                inp_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                w = _infer_node_width(inp_id, ops_log, hash_table, memo)
                if w <= 0:
                    w = 1
            elif ir.op_type == 'soft_merge':
                sm_p = ir.params or {}
                l_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                w0 = _infer_node_width(l_id, ops_log, hash_table, memo)
                w1 = 0
                if sm_p.get('blend_right', True):
                    b_idx = sm_p.get('blend_indices')
                    if b_idx is not None:
                        w1 = len(b_idx)
                    else:
                        r_id = ir.inputs[1].id if hasattr(ir.inputs[1], 'id') else ir.inputs[1]
                        w1 = _infer_node_width(r_id, ops_log, hash_table, memo)
                w_sc = 0
                if sm_p.get('expose_score', False):
                    sc_w = sm_p.get('score_width')
                    if sc_w is not None and int(sc_w) > 0:
                        w_sc = int(sc_w)
                    else:
                        r_id = ir.inputs[1].id if hasattr(ir.inputs[1], 'id') else ir.inputs[1]
                        r_obj = hash_table.get(r_id)
                        if r_obj is not None and getattr(r_obj, 'shape', None) and len(r_obj.shape) >= 1 and r_obj.shape[0]:
                            w_sc = int(r_obj.shape[0])
                if w0 > 0 and (not sm_p.get('blend_right', True) or w1 > 0) and (not sm_p.get('expose_score', False) or w_sc > 0):
                    w = w0 + w1 + w_sc
            elif ir.op_type == 'binary_op':
                widths = [_infer_node_width(i.id if hasattr(i, 'id') else i, ops_log, hash_table, memo) for i in ir.inputs if isinstance(i, str) or hasattr(i, 'id')]
                valid_w = [cw for cw in widths if cw > 0]
                if valid_w:
                    w = max(valid_w)
            elif ir.op_type == 'variadic_op':
                fn_name = ir.func_name or ''
                if fn_name == 'my_vector_stack':
                    widths = [_infer_node_width(i.id if hasattr(i, 'id') else i, ops_log, hash_table, memo) for i in ir.inputs]
                    if widths and all(cw > 0 for cw in widths):
                        w = sum(widths)
                elif fn_name in ('torch.matmul', '_defuz.wtaver') and len(ir.inputs) >= 2:
                    b_id = ir.inputs[1].id if hasattr(ir.inputs[1], 'id') else ir.inputs[1]
                    w = _infer_node_width(b_id, ops_log, hash_table, memo)
                elif fn_name == 'torch.nn.functional.one_hot':
                    nc = ir.params.get('num_classes', -1)
                    if isinstance(nc, int) and nc > 0:
                        w = nc
                elif ir.inputs:
                    inp_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                    w = _infer_node_width(inp_id, ops_log, hash_table, memo)
            elif ir.op_type == 'soft_filter':
                inp_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                w = _infer_node_width(inp_id, ops_log, hash_table, memo)
            elif ir.op_type == 'merge':
                l_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                r_id = ir.inputs[1].id if hasattr(ir.inputs[1], 'id') else ir.inputs[1]
                w0 = _infer_node_width(l_id, ops_log, hash_table, memo)
                w1 = _infer_node_width(r_id, ops_log, hash_table, memo)
                if ir.params.get('how', 'inner') == 'left_anti':
                    w = w0
                elif w0 > 0 and w1 > 0:
                    w = w0 + w1
            elif ir.op_type == 'groupby_transform':
                inp_id = ir.inputs[0].id if hasattr(ir.inputs[0], 'id') else ir.inputs[0]
                w0 = _infer_node_width(inp_id, ops_log, hash_table, memo)
                func = ir.params.get('func', 'mean')
                if w0 > 0:
                    w = w0 * len(func) if isinstance(func, list) else w0
            elif ir.op_type == 'linalg':
                ow = (ir.params or {}).get('out_width')
                if isinstance(ow, int) and ow > 0:
                    w = ow
        memo[uid] = w
        return w

    def _plan_static_topology(ops_log, hash_table, should_auto_scale, skip_scale_ext_ids, get_name):
        """
        Detects merge and groupby_transform ops whose key expressions depend purely on
        immutable external_tensor inputs (including column-sliced bypass over combine_dfs/concat)
        and emits __init__ precomputation lines so forward() runs with 0 TorchDynamo graph breaks.
        """
        width_memo = {}
        expr_memo = {}
        init_stmts = []
        req_p_attrs = []
        emitted_ext = set()
        hoisted_merges = {}
        hoisted_groupbys = {}
        gb_key_cache = {}
        canon_expr = {}
        counter = [0]

        def _next_tmp(prefix):
            counter[0] += 1
            return f"_st_{prefix}_{counter[0]}"

        def _emit_canon(prefix, canon_key, rhs_expr):
            if canon_key in canon_expr:
                return canon_expr[canon_key]
            tmp = _next_tmp(prefix)
            init_stmts.append(f"{tmp} = {rhs_expr}")
            canon_expr[canon_key] = tmp
            return tmp

        def _uid_of(inp):
            return inp.id if hasattr(inp, 'id') else inp

        def _apply_slice(var_expr, col_slice):
            if col_slice is None:
                return var_expr
            s = _format_cols_slice(col_slice)
            return f"({var_expr} if {var_expr}.ndim > 1 else {var_expr}.view(-1, 1))[:, {s}]"

        def _resolve(uid, col_slice=None):
            uid = _uid_of(uid)
            if not isinstance(uid, str):
                return (_render_const_literal(uid), True)
            if uid.endswith(']') and '[' in uid:
                uid = uid[:uid.find('[')]
            key = (uid, tuple(col_slice) if col_slice is not None else None)
            if key in expr_memo:
                return expr_memo[key]
            expr_memo[key] = (None, False)

            ir = ops_log.get(uid)
            if ir is None:
                return (None, False)
            tname = get_name(uid)
            tname_full = get_name(ir.target_id)

            if ir.op_type == 'external_tensor':
                if ir.params.get('optimized', True):
                    return (None, False)
                attr = f"p_{tname_full}"
                if attr not in req_p_attrs:
                    req_p_attrs.append(attr)
                base_var = f"_st_{tname_full}"
                if tname_full not in emitted_ext:
                    emitted_ext.add(tname_full)
                    scaling_stats = ir.params.get('scaling_stats')
                    if scaling_stats and should_auto_scale and ir.target_id not in skip_scale_ext_ids:
                        f_idx = scaling_stats.get('float_indices', [])
                        num_cols = scaling_stats.get('num_cols', len(f_idx))
                        if len(f_idx) == num_cols:
                            init_stmts.append(f"{base_var} = ((self.{attr} - self.mu_{tname_full}) / self.sigma_{tname_full}) if (hasattr(self, 'mu_{tname_full}') and hasattr(self, 'sigma_{tname_full}')) else self.{attr}")
                        else:
                            init_stmts.append(f"{base_var} = self.{attr}.clone()")
                            init_stmts.append(f"if hasattr(self, 'mu_{tname_full}') and hasattr(self, 'sigma_{tname_full}'): {base_var}[:, {f_idx}] = (self.{attr}[:, {f_idx}] - self.mu_{tname_full}) / self.sigma_{tname_full}")
                    else:
                        init_stmts.append(f"{base_var} = self.{attr}")
                res = _apply_slice(base_var, col_slice)
                if col_slice is not None:
                    tmp = _next_tmp(tname)
                    init_stmts.append(f"{tmp} = {res}")
                    res = tmp
                expr_memo[key] = (res, True)
                return expr_memo[key]

            if ir.op_type in ('parameter', 'linear', 'embedding', 'monotonic_tensor', 'external_module', 'dropout'):
                return (None, False)

            if ir.op_type == 'select':
                cols = _parse_cols_idx_list(ir.params.get('cols_idx'))
                if cols is not None:
                    if col_slice is not None:
                        if any(c >= len(cols) for c in col_slice):
                            return (None, False)
                        eff_cols = [cols[c] for c in col_slice]
                    else:
                        eff_cols = cols
                    res, ok = _resolve(ir.inputs[0], eff_cols)
                    expr_memo[key] = (res, ok)
                    return expr_memo[key]
                in_var, ok = _resolve(ir.inputs[0], None)
                if not ok:
                    return (None, False)
                cols_str = ir.params.get('cols_idx', '')
                tmp = _emit_canon(tname, ('select_str', in_var, str(cols_str)), f"({in_var} if {in_var}.ndim > 1 else {in_var}.view(-1, 1))[:, [{cols_str}]]")
                if col_slice is None:
                    res = tmp
                else:
                    res = _emit_canon(tname, ('slice', tmp, tuple(col_slice)), _apply_slice(tmp, col_slice))
                expr_memo[key] = (res, True)
                return expr_memo[key]

            if ir.op_type in ('combine_dfs', 'concat'):
                axis = 1 if ir.op_type == 'combine_dfs' else ir.params.get('axis', 0)
                if col_slice is not None and axis == 1:
                    child_widths = [_infer_node_width(_uid_of(inp), ops_log, hash_table, width_memo) for inp in ir.inputs]
                    if child_widths and all(w > 0 for w in child_widths):
                        total_w = sum(child_widths)
                        if all(0 <= c < total_w for c in col_slice):
                            per_child = []
                            for c in col_slice:
                                off = 0
                                for ci, w in enumerate(child_widths):
                                    if c < off + w:
                                        per_child.append((ci, c - off))
                                        break
                                    off += w
                            unique_ci = []
                            for ci, _ in per_child:
                                if ci not in unique_ci:
                                    unique_ci.append(ci)
                            if len(unique_ci) == 1:
                                ci = unique_ci[0]
                                res, ok = _resolve(ir.inputs[ci], [lc for _, lc in per_child])
                                if not ok:
                                    return (None, False)
                                tmp = _emit_canon(tname, ('expand2d', res), f"{res} if {res}.ndim > 1 else {res}.view(-1, 1)")
                                expr_memo[key] = (tmp, True)
                                return expr_memo[key]
                            parts = []
                            idx = 0
                            while idx < len(per_child):
                                ci = per_child[idx][0]
                                lcols = []
                                while idx < len(per_child) and per_child[idx][0] == ci:
                                    lcols.append(per_child[idx][1])
                                    idx += 1
                                p_var, ok = _resolve(ir.inputs[ci], lcols)
                                if not ok:
                                    return (None, False)
                                parts.append(f"({p_var} if {p_var}.ndim > 1 else {p_var}.view(-1, 1))")
                            tmp = _emit_canon(tname, ('cat1', tuple(parts)), f"torch.cat([{', '.join(parts)}], dim=1)")
                            expr_memo[key] = (tmp, True)
                            return expr_memo[key]
                child_vars = []
                for inp in ir.inputs:
                    cv, ok = _resolve(inp, None)
                    if not ok:
                        return (None, False)
                    child_vars.append(cv)
                if len(child_vars) == 1:
                    tmp = _emit_canon(tname, ('expand2d', child_vars[0]), f"{child_vars[0]} if {child_vars[0]}.ndim > 1 else {child_vars[0]}.view(-1, 1)")
                else:
                    cat_key = ('concat', axis, tuple(child_vars))
                    if cat_key in canon_expr:
                        tmp = canon_expr[cat_key]
                    else:
                        tmp = _next_tmp(tname)
                        init_stmts.append(f"_sc_{tmp} = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [{', '.join(child_vars)}]]")
                        init_stmts.append(f"_sm_{tmp} = max(x.size(0) for x in _sc_{tmp})")
                        init_stmts.append(f"{tmp} = torch.cat([x.expand(_sm_{tmp}, -1) if x.size(0) == 1 else x for x in _sc_{tmp}], dim={axis})")
                        canon_expr[cat_key] = tmp
                if col_slice is not None:
                    tmp = _emit_canon(tname, ('slice', tmp, tuple(col_slice)), _apply_slice(tmp, col_slice))
                expr_memo[key] = (tmp, True)
                return expr_memo[key]

            if ir.op_type == 'squeeze':
                in_var, ok = _resolve(ir.inputs[0], col_slice)
                if not ok:
                    return (None, False)
                dim = ir.params.get('dim')
                if dim is not None:
                    tmp = _emit_canon(tname, ('squeeze', in_var, dim), f"torch.squeeze({in_var}, {dim}) if {in_var}.ndim > {dim} else {in_var}")
                else:
                    tmp = _emit_canon(tname, ('squeeze', in_var, None), f"torch.squeeze({in_var})")
                expr_memo[key] = (tmp, True)
                return expr_memo[key]

            if ir.op_type == 'merge':
                how = ir.params.get('how', 'inner')
                if how not in ('inner', 'left', 'right', 'left_anti'):
                    return (None, False)
                lk_var, ok_lk = _resolve(ir.inputs[2], None)
                rk_var, ok_rk = _resolve(ir.inputs[3], None)
                if not (ok_lk and ok_rk):
                    return (None, False)
                if ir.target_id not in hoisted_merges:
                    init_stmts.append(f"_m_a_{tname_full}, _m_b_{tname_full} = pp.compute_static_merge_indices({lk_var}, {rk_var}, how='{how}')")
                    init_stmts.append(f"if _m_a_{tname_full} is not None: self.register_buffer('_m_a_{tname_full}', _m_a_{tname_full})")
                    if how in ('inner', 'left', 'right'):
                        init_stmts.append(f"if _m_a_{tname_full} is not None and _m_b_{tname_full} is not None: self.register_buffer('_m_b_{tname_full}', _m_b_{tname_full})")
                    hoisted_merges[ir.target_id] = how
                wL = _infer_node_width(_uid_of(ir.inputs[0]), ops_log, hash_table, width_memo)
                if col_slice is not None and how == 'inner' and wL > 0 and all(0 <= c < wL for c in col_slice):
                    l_sub, ok_ls = _resolve(ir.inputs[0], col_slice)
                    if ok_ls:
                        tmp = _emit_canon(tname, ('merge_lsub', l_sub, tname_full), f"torch.index_select({l_sub}, 0, _m_a_{tname_full}) if _m_a_{tname_full} is not None else pp.merge_tensors({l_sub}, {lk_var}, {lk_var}, {rk_var}, how='inner')[:, :len({col_slice})]")
                        expr_memo[key] = (tmp, True)
                        return expr_memo[key]
                l_var, ok_l = _resolve(ir.inputs[0], None)
                r_var, ok_r = _resolve(ir.inputs[1], None)
                if not (ok_l and ok_r):
                    return (None, False)
                full_key = (uid, None)
                if full_key in expr_memo and expr_memo[full_key][1]:
                    full_var = expr_memo[full_key][0]
                else:
                    full_var = f"_st_{tname_full}_full"
                    init_stmts.append(f"{full_var} = pp.apply_static_merge({l_var}, {r_var}, _m_a_{tname_full}, _m_b_{tname_full}, how='{how}') if _m_a_{tname_full} is not None else pp.merge_tensors({l_var}, {r_var}, {lk_var}, {rk_var}, how='{how}')")
                    expr_memo[full_key] = (full_var, True)
                if col_slice is not None:
                    tmp = _emit_canon(tname, ('slice', full_var, tuple(col_slice)), _apply_slice(full_var, col_slice))
                    expr_memo[key] = (tmp, True)
                else:
                    expr_memo[key] = (full_var, True)
                return expr_memo[key]

            if ir.op_type == 'soft_merge':
                wL = _infer_node_width(_uid_of(ir.inputs[0]), ops_log, hash_table, width_memo)
                if col_slice is not None and wL > 0 and all(0 <= c < wL for c in col_slice):
                    res, ok = _resolve(ir.inputs[0], col_slice)
                    expr_memo[key] = (res, ok)
                    return expr_memo[key]
                return (None, False)

            if ir.op_type == 'groupby_transform':
                k_vars = []
                for k_inp in ir.inputs[1:]:
                    kv, ok_k = _resolve(k_inp, None)
                    if not ok_k:
                        return (None, False)
                    k_vars.append(kv)
                gb_sig = tuple(k_vars)
                if gb_sig in gb_key_cache:
                    hoisted_groupbys[ir.target_id] = gb_key_cache[gb_sig]
                elif ir.target_id not in hoisted_groupbys:
                    gb_key_cache[gb_sig] = tname_full
                    init_stmts.append(f"_gb_inv_{tname_full}, _gb_ng_{tname_full} = pp.compute_static_groupby_topology([{', '.join(k_vars)}])")
                    init_stmts.append(f"if _gb_inv_{tname_full} is not None: self.register_buffer('_gb_inv_{tname_full}', _gb_inv_{tname_full}); self._gb_ng_{tname_full} = _gb_ng_{tname_full}")
                    hoisted_groupbys[ir.target_id] = tname_full
                # Only compute full output value if downstream static expressions explicitly require it
                return (None, False)

            if ir.op_type == 'custom_op':
                _func = (ir.func_name or '').lower()
                if ir.func_name and ir.func_name.startswith('self.'):
                    return (None, False)
                if _func in ('dropout',):
                    return (None, False)
                if _func == 'cast':
                    in_var, ok = _resolve(ir.inputs[0], col_slice)
                    if not ok:
                        return (None, False)
                    ttype = ir.params.get('target_type', 'torch.float32')
                    if ttype == 'FUZZYMV':
                        ttype = 'torch.float32'
                    elif ttype == 'BOOLEAN':
                        ttype = 'torch.bool'
                    tmp = _emit_canon(tname, ('cast', in_var, str(ttype)), f"{in_var}.to({ttype})")
                    expr_memo[key] = (tmp, True)
                    return expr_memo[key]
                return (None, False)

            return (None, False)

        for nid, ir in ops_log.items():
            if ir.op_type in ('merge', 'groupby_transform'):
                _resolve(nid, None)

        lines = []
        if (hoisted_merges or hoisted_groupbys) and init_stmts:
            cond = f"all(hasattr(self, _a) for _a in {repr(req_p_attrs)})" if req_p_attrs else "True"
            lines.append(f"        if {cond}:")
            lines.append("            with torch.no_grad():")
            for stmt in init_stmts:
                lines.append(f"                {stmt}")
        return hoisted_merges, hoisted_groupbys, lines

    def pytorch_codegen(df: DF, class_name: str=None, input_map: dict[str, str]=None, uuid_varname: bool=False, classtype: str=None, loss_var_name: str=None, auto_map: bool=True, **kwargs) -> str:
        """Generates PyTorch nn.Module source from DF graph."""
        class_name = class_name or df.ctx.name
        input_map = input_map or df.ctx.input_map
        if not input_map and not loss_var_name and auto_map and hasattr(df.ctx, 'inputs') and df.ctx.inputs:
            keys = sorted(df.ctx.inputs.keys())
            if len(keys) == 1:
                input_map = {keys[0]: 'x'}
            else:
                input_map = {k: f'x_{i}' for i, k in enumerate(keys)}
        inheritance_str = ''
        mixins = []
        if not classtype:
            mixins.append('BaseRegressor')
        else:
            ctype = classtype.lower()
            if ctype == 'classifier':
                mixins.append('BaseClassifier')
            elif ctype == 'regressor':
                mixins.append('BaseRegressor')
            elif ctype == 'transformer':
                mixins.append('BaseTransformer')
            elif ctype == 'clusterer':
                mixins.append('BaseClusterer')
            elif ctype == 'meta':
                mixins.append('BaseMetaEstimator')
            else:
                mixins.append(classtype)
        inheritance_str = ', '.join(mixins) + ', nn.Module' if mixins else 'nn.Module'
        ops_log = df.ctx.ops_log
        ctx_hash_table = df.ctx.hash_table
        ctx_id_to_uuid = df.ctx.id_to_uuid
        mapped_ids = set(input_map.values())
        reg_loss_keys = ('mse_loss', 'smooth_l1_loss', 'l1_loss', 'huber_loss')
        reg_loss_exact = {'mse', 'smooth_l1', 'l1', 'huber'}
        cls_loss_keys = ('cross_entropy', 'nll_loss', 'binary_cross_entropy', 'bce_with_logits', 'kl_div')
        cls_loss_exact = {'bce', 'bce_with_logits'}

        def _is_loss_match(func_lower, keys, exact):
            return any(k in func_lower for k in keys) or func_lower in exact

        def _ancestors(root_id):
            ordered = {}
            stack = [root_id]
            while stack:
                curr_id = stack.pop()
                if not isinstance(curr_id, str) or curr_id in ordered:
                    continue
                ordered[curr_id] = None
                curr = ops_log.get(curr_id)
                if not curr:
                    continue
                for inp in reversed(curr.inputs):
                    stack.append(inp.id if hasattr(inp, 'id') else inp)
            return ordered

        def _find_external_with_scaling(n_id):
            found = {}
            for anc_id in _ancestors(n_id):
                curr = ops_log.get(anc_id)
                if curr and curr.op_type == 'external_tensor' and curr.params.get('scaling_stats'):
                    found[anc_id] = None
            return list(found.keys())

        is_training_graph = bool(loss_var_name and str(loss_var_name) != 'None')
        active_ids = set()
        if is_training_graph:
            raw_roots = loss_var_name if isinstance(loss_var_name, (list, tuple, set)) else [loss_var_name]
            for r in raw_roots:
                r_id = r.id if hasattr(r, 'id') else r
                active_ids.update(_ancestors(r_id))
        active_nodes = [
            (nid, ops_log[nid]) for nid in ops_log if nid in active_ids
        ] if active_ids else list(ops_log.items())

        primary_losses = []
        all_active_losses = []
        cls_target_ext_ids = set()
        for _, ir_node in active_nodes:
            func_lower = str(getattr(ir_node, 'func_name', '')).lower()
            if _is_loss_match(func_lower, reg_loss_keys, reg_loss_exact):
                kind = 'reg'
            elif _is_loss_match(func_lower, cls_loss_keys, cls_loss_exact):
                kind = 'cls'
            else:
                continue

            all_active_losses.append((kind, ir_node))
            if kind == 'cls' and len(ir_node.inputs) > 1:
                t_in = ir_node.inputs[1]
                t_in_id = t_in.id if hasattr(t_in, 'id') else t_in
                cls_target_ext_ids.update(_find_external_with_scaling(t_in_id))
            if len(ir_node.inputs) > 0:
                p_in = ir_node.inputs[0]
                p_in_id = p_in.id if hasattr(p_in, 'id') else p_in
                if df.id in _ancestors(p_in_id):
                    primary_losses.append((kind, ir_node))

        # Classify the compiled output node df.id from losses that consume it (falling
        # back to all active losses if df.id sits downstream of the loss prediction).
        # Auxiliary losses on other branches (e.g. VAE reconstruction MSE) must not
        # misclassify a classifier output as regression.
        eval_losses = primary_losses if primary_losses else all_active_losses
        has_primary_cls = any(kind == 'cls' for kind, _ in eval_losses)
        is_regression = (not has_primary_cls) and any(kind == 'reg' for kind, _ in eval_losses)

        reg_target_ext_ids = []
        if is_regression:
            for kind, ir_node in eval_losses:
                if kind == 'reg' and len(ir_node.inputs) > 1:
                    t_in = ir_node.inputs[1]
                    t_in_id = t_in.id if hasattr(t_in, 'id') else t_in
                    for ext_id in _find_external_with_scaling(t_in_id):
                        if ext_id not in reg_target_ext_ids:
                            reg_target_ext_ids.append(ext_id)

        feature_ext_ids = set(_find_external_with_scaling(df.id))
        if (not has_primary_cls) and (not is_regression):
            for _, ir_node in active_nodes:
                op_t = getattr(ir_node, 'op_type', '')
                fn_l = str(getattr(ir_node, 'func_name', '') or '').lower()
                if op_t in ('binary_op', 'variadic_op') and fn_l in ('sub', 'torch.sub', 'operator.sub') and len(ir_node.inputs) >= 2:
                    id0 = ir_node.inputs[0].id if hasattr(ir_node.inputs[0], 'id') else ir_node.inputs[0]
                    id1 = ir_node.inputs[1].id if hasattr(ir_node.inputs[1], 'id') else ir_node.inputs[1]
                    anc0 = _ancestors(id0)
                    anc1 = _ancestors(id1)
                    cand_side = None
                    if df.id in anc0 and df.id not in anc1:
                        cand_side = id1
                    elif df.id in anc1 and df.id not in anc0:
                        cand_side = id0
                    if cand_side is not None:
                        for ext_id in _find_external_with_scaling(cand_side):
                            if ext_id not in feature_ext_ids and ext_id not in cls_target_ext_ids and ext_id not in reg_target_ext_ids:
                                reg_target_ext_ids.append(ext_id)
            if reg_target_ext_ids:
                is_regression = True

        # Never standardize label tensors passed into classification/discrete losses,
        # even if their raw dtype was float32 (e.g. binary 0.0/1.0 targets for BCE).
        skip_scale_ext_ids = cls_target_ext_ids - feature_ext_ids
        valid_reg_target_ext_ids = [eid for eid in reg_target_ext_ids if eid not in skip_scale_ext_ids]

        explicit_auto_scale = kwargs.get('auto_scale', None)
        should_auto_scale = is_training_graph if explicit_auto_scale is None else bool(explicit_auto_scale)
        is_target_scaled = bool(should_auto_scale and is_regression and len(valid_reg_target_ext_ids) > 0)
        class_weight_mode = kwargs.get('class_weight', None)
        is_balanced_cw = (str(class_weight_mode).strip().strip("'\"").lower() == 'balanced') if class_weight_mode is not None else False
        explicit_weight_norm = kwargs.get('weight_norm', None)
        if explicit_weight_norm is not None:
            use_weight_norm = bool(explicit_weight_norm)
        else:
            _spec = getattr(df.ctx, 'training_spec', None)
            _opt_name = getattr(_spec, 'optimizer', 'adam').lower() if _spec is not None else 'adam'
            use_weight_norm = (_opt_name != 'adamw')
        weight_norm_ids = set()
        mb_row_buffers = []

        def _is_pointwise_ssa_graph(ops_dict, root_id):
            non_pointwise_ops = {
                'agg', 'groupby_transform', 'hard_merge',
                'filter_rows', 'hard_filter', 'soft_filter', 'argsort', 'take',
                'head', 'tail', 'slice_rows', 'regr_corr', 'regr_cov', 'external_module',
            }
            reduction_ops = {'mean', 'sum', 'std', 'max', 'min', 'amin', 'amax', 'count'}
            row_ext_memo = {}

            def _depends_on_row_external(uid):
                if not isinstance(uid, str):
                    return False
                if uid in row_ext_memo:
                    return row_ext_memo[uid]
                row_ext_memo[uid] = False
                n = ops_dict.get(uid)
                if not n:
                    return False
                if n.op_type == 'external_tensor' and not (n.params or {}).get('optimized', True):
                    row_ext_memo[uid] = True
                    return True
                for inp in n.inputs:
                    inp_id = inp.id if hasattr(inp, 'id') else inp
                    if _depends_on_row_external(inp_id):
                        row_ext_memo[uid] = True
                        return True
                return False

            def _is_empty_key_slice(uid):
                if not isinstance(uid, str):
                    return False
                knode = ops_dict.get(uid)
                if not knode or knode.op_type != 'select':
                    return False
                cols_idx = (knode.params or {}).get('cols_idx', None)
                if cols_idx is None:
                    return False
                if isinstance(cols_idx, str):
                    return cols_idx.strip() == ''
                if isinstance(cols_idx, (list, tuple)):
                    return len(cols_idx) == 0
                return False

            for node in ops_dict.values():
                if node.op_type in non_pointwise_ops:
                    return False
                if node.op_type == 'soft_merge':
                    params = node.params or {}
                    if params.get('dim', -1) not in (-1, 1) or len(node.inputs) < 2:
                        return False
                    r_id = node.inputs[1].id if hasattr(node.inputs[1], 'id') else node.inputs[1]
                    if _depends_on_row_external(r_id):
                        return False
                    for idx_key in ('rkeys_idx', 'alpha_idx'):
                        k_idx = params.get(idx_key)
                        if k_idx is not None and k_idx < len(node.inputs):
                            k_id = node.inputs[k_idx].id if hasattr(node.inputs[k_idx], 'id') else node.inputs[k_idx]
                            if _depends_on_row_external(k_id):
                                return False
                elif node.op_type == 'merge':
                    if (node.params or {}).get('how', 'inner') != 'inner' or len(node.inputs) < 4:
                        return False
                    lk_id = node.inputs[2].id if hasattr(node.inputs[2], 'id') else node.inputs[2]
                    rk_id = node.inputs[3].id if hasattr(node.inputs[3], 'id') else node.inputs[3]
                    if not (_is_empty_key_slice(lk_id) and _is_empty_key_slice(rk_id)):
                        return False
                elif node.op_type in ('transpose', 'linalg'):
                    for inp in node.inputs:
                        inp_id = inp.id if hasattr(inp, 'id') else inp
                        if _depends_on_row_external(inp_id):
                            return False
            # Reject cross-row reductions inside the forward inference DAG
            fwd_visited = set()
            stack = [root_id]
            while stack:
                nid = stack.pop()
                if not isinstance(nid, str) or nid in fwd_visited:
                    continue
                fwd_visited.add(nid)
                node = ops_dict.get(nid)
                if not node:
                    continue
                if node.op_type in reduction_ops:
                    dim_val = node.params.get('dim', node.params.get('axis', None))
                    if dim_val is None or dim_val == 0:
                        return False
                for inp in node.inputs:
                    inp_id = inp.id if hasattr(inp, 'id') else inp
                    if isinstance(inp_id, str):
                        stack.append(inp_id)
            return True

        is_pointwise_graph = _is_pointwise_ssa_graph(ops_log, df.id)

        def _collect_topo(root_id, seen_set):
            order = []
            def _walk(uid):
                if not isinstance(uid, str) or uid in seen_set:
                    return
                node = ops_log.get(uid)
                if node:
                    for prev in node.inputs:
                        pid = prev.id if hasattr(prev, 'id') else prev
                        if isinstance(pid, str) and (pid in ops_log or pid in input_map):
                            _walk(pid)
                    if uid in ops_log:
                        order.append(uid)
                seen_set.add(uid)
            _walk(root_id)
            return order

        inference_order = _collect_topo(df.id, set())
        loss_order = _collect_topo(loss_var_name, set(inference_order)) if (loss_var_name and loss_var_name != 'None' and loss_var_name in ops_log) else []

        # =====================================================================
        # Boundary Dual-Manifold Conditioning (BDMC / Structural Homomorphism):
        # Partition the SSA DAG into the Raw Relational Manifold (M_raw, `_raw_<var>`)
        # for discrete predicates/filters/arithmetic and the Conditioned Continuous
        # Manifold (M_norm, `<var>`) for parameterized neural operators and gradients.
        # =====================================================================
        from .dual_manifold import analyze_dual_manifold
        _bdmc_width_memo = {}
        bdmc_plan = analyze_dual_manifold(
            ops_log=ops_log,
            inference_order=inference_order,
            loss_order=loss_order,
            final_output_id=df.id,
            should_auto_scale=should_auto_scale,
            skip_scale_ext_ids=skip_scale_ext_ids,
            hash_table=df.ctx.hash_table,
            infer_width_fn=lambda uid: _infer_node_width(uid, ops_log, df.ctx.hash_table, _bdmc_width_memo),
        )

        # =====================================================================
        # Phase 2a Autograd Planning (`GRAD(y, x)`):
        # Resolve the underlying target tensor (preferring `_raw_<ext>` before
        # BDMC scaling so physical derivatives account for `1 / sigma`) and
        # mark differentiated inputs as non-static so gradients stay intact.
        # =====================================================================
        def _strip_idx_early(pid):
            if isinstance(pid, str) and pid.endswith(']') and '[' in pid:
                return pid[:pid.find('[')]
            return pid

        def _unwrap_select_squeeze(node_id):
            cur = _strip_idx_early(node_id)
            cols_idx = None
            squeeze_dim = None
            seen_u = set()
            while isinstance(cur, str) and cur in ops_log and cur not in seen_u:
                seen_u.add(cur)
                n_ir = ops_log[cur]
                if n_ir.op_type == 'squeeze' and n_ir.inputs:
                    squeeze_dim = n_ir.params.get('dim', 1)
                    cur = _strip_idx_early(n_ir.inputs[0])
                elif n_ir.op_type == 'select' and n_ir.inputs:
                    cols_idx = _parse_cols_idx_list(n_ir.params.get('cols_idx', ''))
                    cur = _strip_idx_early(n_ir.inputs[0])
                else:
                    break
            return cur, cols_idx, squeeze_dim

        autograd_target_plan = {}
        grad_enabled_ext_ids = set()
        grad_enabled_node_ids = set()
        has_autograd_in_inference = False
        for _g_nid in inference_order + loss_order:
            _g_ir = ops_log.get(_g_nid)
            if not _g_ir or _g_ir.op_type != 'autograd':
                continue
            if _g_nid in inference_order:
                has_autograd_in_inference = True
            _y_raw = _g_ir.inputs[0] if len(_g_ir.inputs) > 0 else None
            _x_raw = _g_ir.inputs[1] if len(_g_ir.inputs) > 1 else None
            _y_id = _strip_idx_early(_y_raw.id if hasattr(_y_raw, 'id') else _y_raw)
            _x_id = _strip_idx_early(_x_raw.id if hasattr(_x_raw, 'id') else _x_raw)
            _y_anc = _ancestors(_y_id)
            _base_id, _cols_idx, _sq_dim = _unwrap_select_squeeze(_x_id)
            _base_ir = ops_log.get(_base_id)

            if _base_ir and _base_ir.op_type == 'external_tensor' and _base_id in _y_anc:
                grad_enabled_ext_ids.add(_base_id)
                _use_raw = bool(_base_ir.params.get('scaling_stats') and should_auto_scale and _base_id not in skip_scale_ext_ids)
                autograd_target_plan[_g_nid] = (_base_id, _cols_idx, _sq_dim, _use_raw)
            elif _x_id in _y_anc:
                _x_ir = ops_log.get(_x_id)
                if _x_ir and _x_ir.op_type == 'external_tensor':
                    grad_enabled_ext_ids.add(_x_id)
                    _use_raw = bool(_x_ir.params.get('scaling_stats') and should_auto_scale and _x_id not in skip_scale_ext_ids)
                    autograd_target_plan[_g_nid] = (_x_id, None, None, _use_raw)
                else:
                    grad_enabled_node_ids.add(_x_id)
                    autograd_target_plan[_g_nid] = (_x_id, None, None, False)
            elif _base_id in _y_anc:
                grad_enabled_node_ids.add(_base_id)
                autograd_target_plan[_g_nid] = (_base_id, _cols_idx, _sq_dim, False)
            else:
                if _base_ir and _base_ir.op_type == 'external_tensor':
                    grad_enabled_ext_ids.add(_base_id)
                elif _x_id in ops_log:
                    grad_enabled_node_ids.add(_x_id)
                autograd_target_plan[_g_nid] = (_x_id, None, None, False)

        _PURE_STATIC_OPS = {
            'select', 'concat', 'combine_dfs', 'squeeze', 'view', 'transpose',
            'slice_rows', 'filter_rows', 'unary_op', 'binary_op', 'variadic_op',
            'addmm', 'merge', 'groupby_transform', 'case_when', 'if_expr',
            'soft_filter', 'soft_merge', 'soft_if', 'soft_case', 'softmax',
            'stable_softmax', 'fast_softmax', 'entmax15', 'entmax', 'agg',
            'argsort', 'take', 'head', 'tail', 'custom_op',
        }
        _NON_DET_FUNCS = ('rand', 'dropout', 'bernoulli', 'multinomial')

        def _strip_idx(pid):
            if isinstance(pid, str) and pid.endswith(']') and '[' in pid:
                return pid[:pid.find('[')]
            return pid

        col_static = {}
        width_memo = {}

        def _all_static(inp):
            pid = inp.id if hasattr(inp, 'id') else inp
            if not isinstance(pid, str):
                return True
            bp = _strip_idx(pid)
            if bp not in ops_log:
                return bp not in df.ctx.hash_table and bp not in input_map
            cs = col_static.get(bp, False)
            return cs is True or (isinstance(cs, list) and len(cs) > 0 and all(cs))

        def _col_flags(inp):
            pid = inp.id if hasattr(inp, 'id') else inp
            if not isinstance(pid, str):
                return None
            bp = _strip_idx(pid)
            cs = col_static.get(bp, False)
            if isinstance(cs, list):
                return cs
            w = _infer_node_width(bp, ops_log, df.ctx.hash_table, width_memo)
            if w > 0:
                return [bool(cs)] * w
            return None

        if not is_pointwise_graph:
            for nid in inference_order:
                node = ops_log.get(nid)
                if not node:
                    continue
                op = node.op_type
                if nid in grad_enabled_ext_ids or nid in grad_enabled_node_ids or op == 'autograd':
                    col_static[nid] = False
                    continue
                if op == 'external_tensor':
                    raw_ext = df.ctx.hash_table.get(nid)
                    raw_t = raw_ext._data_tensor if hasattr(raw_ext, '_data_tensor') else raw_ext
                    ext_req_grad = isinstance(raw_t, torch.Tensor) and raw_t.requires_grad
                    col_static[nid] = (not node.params.get('optimized', True)) and (not ext_req_grad)
                    continue
                if op not in _PURE_STATIC_OPS:
                    col_static[nid] = False
                    continue
                fn = str(getattr(node, 'func_name', '') or '')
                fn_l = fn.lower()
                if fn.startswith('self.') or any(tok in fn_l for tok in _NON_DET_FUNCS):
                    col_static[nid] = False
                    continue

                if op == 'select':
                    cols = _parse_cols_idx_list(node.params.get('cols_idx'))
                    cf = _col_flags(node.inputs[0]) if node.inputs else None
                    if cols is not None and cf is not None and all(0 <= c < len(cf) for c in cols):
                        sel = [cf[c] for c in cols]
                        col_static[nid] = True if all(sel) else (False if not any(sel) else sel)
                    else:
                        col_static[nid] = all(_all_static(inp) for inp in node.inputs)
                elif op in ('combine_dfs', 'concat') and (op == 'combine_dfs' or node.params.get('axis', 0) == 1):
                    parts = [_col_flags(inp) for inp in node.inputs]
                    if parts and all(p is not None for p in parts):
                        flat = [b for p in parts for b in p]
                        col_static[nid] = True if all(flat) else (False if not any(flat) else flat)
                    else:
                        col_static[nid] = all(_all_static(inp) for inp in node.inputs)
                elif op == 'soft_merge':
                    if all(_all_static(inp) for inp in node.inputs):
                        col_static[nid] = True
                    else:
                        cfL = _col_flags(node.inputs[0]) if node.inputs else None
                        w_tot = _infer_node_width(nid, ops_log, df.ctx.hash_table, width_memo)
                        if cfL is not None and w_tot >= len(cfL):
                            flags = list(cfL) + [False] * (w_tot - len(cfL))
                            col_static[nid] = flags if any(flags) else False
                        else:
                            col_static[nid] = False
                elif op == 'merge':
                    how = node.params.get('how', 'inner')
                    if how in ('inner', 'left', 'right', 'left_anti') and len(node.inputs) >= 4 and _all_static(node.inputs[2]) and _all_static(node.inputs[3]):
                        cfL = _col_flags(node.inputs[0])
                        cfR = _col_flags(node.inputs[1])
                        if how == 'left_anti':
                            col_static[nid] = cfL if cfL is not None else _all_static(node.inputs[0])
                        elif cfL is not None and cfR is not None:
                            flat = list(cfL) + list(cfR)
                            col_static[nid] = True if all(flat) else (False if not any(flat) else flat)
                        else:
                            col_static[nid] = _all_static(node.inputs[0]) and _all_static(node.inputs[1])
                    else:
                        col_static[nid] = False
                else:
                    col_static[nid] = all(_all_static(inp) for inp in node.inputs)

        static_nodes = {nid for nid, v in col_static.items() if v is True}
        static_compute_ids = {nid for nid in inference_order if nid in static_nodes and ops_log[nid].op_type != 'external_tensor'}
        inference_static_set = static_nodes
        inf_set = set(inference_order)

        live_dynamic_set = set()
        dyn_stack = []
        if df.id in inf_set and df.id not in inference_static_set:
            dyn_stack.append(df.id)
        for cid in loss_order:
            cnode = ops_log.get(cid)
            if cnode:
                for inp in cnode.inputs:
                    pid = _strip_idx(inp.id if hasattr(inp, 'id') else inp)
                    if pid in inf_set and pid not in inference_static_set:
                        dyn_stack.append(pid)
        while dyn_stack:
            cur_id = dyn_stack.pop()
            if cur_id in live_dynamic_set or cur_id not in inf_set or cur_id in inference_static_set:
                continue
            live_dynamic_set.add(cur_id)
            cnode = ops_log.get(cur_id)
            if cnode:
                for inp in cnode.inputs:
                    pid = _strip_idx(inp.id if hasattr(inp, 'id') else inp)
                    if pid in inf_set and pid not in inference_static_set and pid not in live_dynamic_set:
                        dyn_stack.append(pid)
        live_dynamic_inf_nodes = [nid for nid in inference_order if nid in live_dynamic_set]

        consumed_by_dynamic = set()
        for cid in live_dynamic_inf_nodes + loss_order:
            cnode = ops_log.get(cid)
            if cnode:
                for inp in cnode.inputs:
                    pid = inp.id if hasattr(inp, 'id') else inp
                    if isinstance(pid, str):
                        consumed_by_dynamic.add(_strip_idx(pid))

        static_boundary_compute_ids = [
            nid for nid in inference_order
            if nid in static_compute_ids and (nid == df.id or nid in consumed_by_dynamic)
        ]
        shared_static_ext_ids = [
            nid for nid in inference_order
            if nid in inference_static_set and ops_log[nid].op_type == 'external_tensor'
            and (nid == df.id or nid in consumed_by_dynamic)
        ]

        cache_build_set = set()
        cb_stack = list(static_boundary_compute_ids)
        while cb_stack:
            cur_id = cb_stack.pop()
            if cur_id in cache_build_set or cur_id not in inf_set:
                continue
            cache_build_set.add(cur_id)
            cnode = ops_log.get(cur_id)
            if cnode:
                for inp in cnode.inputs:
                    pid = _strip_idx(inp.id if hasattr(inp, 'id') else inp)
                    if pid in inf_set and pid not in cache_build_set:
                        cb_stack.append(pid)
        cache_build_nodes = [nid for nid in inference_order if nid in cache_build_set]

        has_static_cache = (
            not is_pointwise_graph
            and len(static_compute_ids) >= 2
            and len(static_boundary_compute_ids) > 0
        )

        use_counts = {}
        for ir in ops_log.values():
            for inp in ir.inputs:
                if isinstance(inp, str):
                    bp = _strip_idx(inp)
                    use_counts[bp] = use_counts.get(bp, 0) + 1
        use_counts[df.id] = use_counts.get(df.id, 0) + 1

        _loss_root_ids = set()
        if loss_var_name and str(loss_var_name) != 'None':
            _raw_lroots = loss_var_name if isinstance(loss_var_name, (list, tuple, set)) else [loss_var_name]
            for _lr in _raw_lroots:
                _loss_root_ids.add(_lr.id if hasattr(_lr, 'id') else _lr)

        _INPLACE_SAFE_BINARY_FUNCS = {'torch.add', 'torch.sub', 'add', 'sub', 'torch.matmul', 'matmul'}
        _INPLACE_SAFE_VARIADIC_FUNCS = {'torch.matmul', 'matmul'}

        def is_inplace_safe(uid):
            if not isinstance(uid, str):
                return False
            if uid in input_map:
                return False
            if uid == df.id or uid in _loss_root_ids:
                return False
            if uid in grad_enabled_ext_ids or uid in grad_enabled_node_ids:
                return False
            if has_static_cache and uid in inference_static_set:
                return False
            node_ir = ops_log.get(uid)
            if not node_ir:
                return False
            if use_counts.get(uid, 0) != 1:
                return False
            # Soundness whitelist: only ops guaranteed to return fresh unaliased storage
            # whose backward does not depend on preserving their output tensor values.
            if node_ir.op_type == 'addmm':
                return True
            fn = str(getattr(node_ir, 'func_name', ''))
            if node_ir.op_type == 'binary_op' and fn in _INPLACE_SAFE_BINARY_FUNCS:
                return True
            if node_ir.op_type == 'variadic_op' and fn in _INPLACE_SAFE_VARIADIC_FUNCS:
                return True
            return False
        forward_args = sorted(list(set(input_map.values())))
        if not forward_args:
            forward_args = ['x']
        arg_str = ', '.join([f"{a}=None" for a in forward_args])
        if arg_str:
            arg_str += ', *args, **kwargs'
        else:
            arg_str = '*args, **kwargs'
        layers = []
        emb_layers = []
        lin_layers = []
        for ir in ops_log.values():
            if ir.func_name and ir.func_name.startswith('self.'):
                layer_name = ir.func_name.split('.')[1]
                if layer_name not in layers:
                    layers.append(layer_name)
            elif ir.op_type == 'embedding':
                num_emb = ir.params.get('num_embeddings', 1000)
                dim = ir.params.get('dim', 16)
                target_name = df.ctx.id_to_uuid.get(ir.target_id, ir.target_id) if uuid_varname else ir.target_id
                emb_layers.append(f"        self.add_module('emb_{target_name}', nn.Embedding({num_emb}, {dim}))")
                source_id = ir.params.get('source_id', None)
                requires_grad = ir.params.get('requires_grad', True)
            elif ir.op_type == 'linear':
                target_name = df.ctx.id_to_uuid.get(ir.target_id, ir.target_id) if uuid_varname else ir.target_id
                out_features = ir.params.get('out_features')
                bias = ir.params.get('bias', True)
                input_id = ir.inputs[0]
                input_obj = df.ctx.hash_table.get(input_id)
                in_features = ir.params.get('in_features')
                if in_features is None:
                    in_features = 1
                    if hasattr(input_obj, 'resolve_schema'):
                        schema = input_obj.resolve_schema()
                        if schema and schema.shape and (schema.shape[-1] > 0):
                            in_features = schema.shape[-1]
                        elif schema and schema.columns:
                            in_features = len(schema.columns)
                    if in_features <= 1 and hasattr(input_obj, 'cols') and input_obj.cols:
                        in_features = len(input_obj.cols)
                lin_layers.append(f"        self.add_module('lin_{target_name}', nn.Linear({in_features}, {out_features}, bias={bias}))")
            elif ir.op_type == 'monotonic_tensor':
                target_name = df.ctx.id_to_uuid.get(ir.target_id, ir.target_id) if uuid_varname else ir.target_id
                out_features = ir.params.get('out_features')
                num_basis = ir.params.get('num_basis', 8)
                steps = ir.params.get('steps', 50)
                input_id = ir.inputs[0]
                input_obj = df.ctx.hash_table.get(input_id)
                in_features = ir.params.get('in_features')
                if in_features is None:
                    in_features = 1
                    if hasattr(input_obj, 'resolve_schema'):
                        schema = input_obj.resolve_schema()
                        if schema and schema.shape and (schema.shape[-1] > 0):
                            in_features = schema.shape[-1]
                        elif schema and schema.columns:
                            in_features = len(schema.columns)
                    if in_features <= 1 and hasattr(input_obj, 'cols') and input_obj.cols:
                        in_features = len(input_obj.cols)
                lin_layers.append(f"        self.add_module('mono_{target_name}', pp.MonotonicTensor({in_features}, {out_features}, num_basis={num_basis}, steps={steps}))")
            elif ir.op_type == 'parameter':
                target_name = df.ctx.id_to_uuid.get(ir.target_id, ir.target_id) if uuid_varname else ir.target_id
                shape = ir.params.get('shape', (1,))
                init_mode = ir.params.get('init', None)
                if init_mode is None:
                    init_mode = 'zeros' if len(shape) <= 1 else 'xavier'
                target_col = ir.params.get('target', None)
                dtype = ir.params.get('dtype', 'torch.float32')
                in_place = ir.params.get('inplace', ir.params.get('in_place', False))
                source_id = ir.params.get('source_id', None)
                requires_grad = ir.params.get('optimized', ir.params.get('requires_grad', True))
                shape_str = str(tuple(shape))
                if init_mode == 'from_data':
                    fallback_init = f'torch.randn({shape_str}, dtype={dtype})'
                    if source_id:
                        init_call = f"init_data.get('{source_id}', {fallback_init})"
                    else:
                        init_call = f"init_data.get('p_{target_name}', {fallback_init})"
                    emb_layers.append(f'        val_{target_name} = {init_call}')
                    emb_layers.append(f'        if hasattr(val_{target_name}, "to_tensor") and callable(val_{target_name}.to_tensor):')
                    emb_layers.append(f'            val_{target_name} = val_{target_name}.to_tensor()')
                    emb_layers.append(f'        elif hasattr(val_{target_name}, "values") and not callable(val_{target_name}.values):')
                    emb_layers.append(f'            val_{target_name} = val_{target_name}.values')
                    
                    emb_layers.append(f'        if isinstance(val_{target_name}, nn.Parameter):')
                    if in_place:
                        emb_layers.append(f'            self.p_{target_name} = val_{target_name}')
                    else:
                        emb_layers.append(f'            self.p_{target_name} = nn.Parameter(val_{target_name}.data.clone(), requires_grad={requires_grad})')
                    emb_layers.append(f'        else:')
                    clone_str = "" if in_place else ".clone()"
                    emb_layers.append(f'            self.p_{target_name} = nn.Parameter(val_{target_name}{clone_str}, requires_grad={requires_grad})')
                elif init_mode == 'scale_transform':
                    from .dual_manifold import resolve_column_scale_ref
                    st_col_id = ir.params.get('init_scale_col_id')
                    st_mode = str(ir.params.get('init_scale_mode', 'scale_val')).lower()
                    st_col_name = str(ir.params.get('init_scale_col_name', '') or target_name)
                    st_lit = float(ir.params.get('init_scale_val', 0.0))
                    resolved = resolve_column_scale_ref(
                        st_col_id,
                        ops_log,
                        skip_scale_ext_ids,
                        infer_width_fn=lambda uid: _infer_node_width(uid, ops_log, df.ctx.hash_table, _bdmc_width_memo),
                        check_skip=bool(should_auto_scale),
                    )
                    if resolved is None and st_mode in ('unscale_val', 'unscale_spread'):
                        raise ValueError(f"Unable to unscale column '{st_col_name}'")
                    if should_auto_scale and resolved is not None:
                        _, st_idx, st_stats = resolved
                        st_mu = float(st_stats['col_means'][st_idx])
                        st_sigma = float(st_stats['col_stds'][st_idx])
                        if st_mode == 'scale_val':
                            init_scalar = (st_lit - st_mu) / st_sigma
                        elif st_mode == 'scale_spread':
                            init_scalar = st_lit / st_sigma
                        elif st_mode == 'unscale_val':
                            init_scalar = st_lit * st_sigma + st_mu
                        elif st_mode == 'unscale_spread':
                            init_scalar = st_lit * st_sigma
                        else:
                            raise ValueError(f"Unsupported scale_transform mode '{st_mode}'")
                    else:
                        init_scalar = st_lit
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.full({shape_str}, {repr(float(init_scalar))}, dtype={dtype}), requires_grad={requires_grad})')
                elif init_mode in ['empirical_prior', 'prior']:
                    emb_layers.append(f'        _prior_{target_name} = _compute_empirical_prior(init_data, {shape}, target_col={repr(target_col)}, is_regression={is_regression}, is_target_scaled={is_target_scaled})')
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter(_prior_{target_name}.to(dtype={dtype}), requires_grad={requires_grad})')
                elif init_mode in ['xavier', 'xavier_uniform', 'xavier_normal', 'kaiming_uniform', 'kaiming_normal', 'orthogonal']:
                    if len(shape) < 2:
                        emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.zeros({shape_str}, dtype={dtype}), requires_grad={requires_grad})')
                    else:
                        init_func = 'xavier_normal' if init_mode == 'xavier' else init_mode
                        emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.empty({shape_str}, dtype={dtype}), requires_grad={requires_grad})')
                        emb_layers.append(f'        nn.init.{init_func}_(self.p_{target_name})')
                elif init_mode == 'zeros':
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.zeros({shape_str}, dtype={dtype}), requires_grad={requires_grad})')
                elif init_mode == 'ones':
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.ones({shape_str}, dtype={dtype}), requires_grad={requires_grad})')
                elif init_mode in ['randn', 'normal']:
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter(torch.randn({shape_str}, dtype={dtype}), requires_grad={requires_grad})')
                else:
                    init_call = f'torch.{init_mode}({shape_str}, dtype={dtype})'
                    emb_layers.append(f'        self.p_{target_name} = nn.Parameter({init_call}, requires_grad={requires_grad})')
                if use_weight_norm and requires_grad and len(shape) == 2 and shape[0] >= 2 and shape[1] >= 2 and init_mode not in ('from_data', 'empirical_prior', 'prior', 'scale_transform'):
                    weight_norm_ids.add(ir.target_id)
                    emb_layers.append(f'        self.g_{target_name} = nn.Parameter(self.p_{target_name}.detach().norm(dim=0, keepdim=True).clamp_min(1e-6), requires_grad=True)')
            elif ir.op_type == 'external_module' or ir.op_type == 'external_tensor':
                target_name = df.ctx.id_to_uuid.get(ir.target_id, ir.target_id) if uuid_varname else ir.target_id
                source_obj_key = ir.params.get('source_obj', target_name)
                inplace = ir.params.get('inplace', False)
                optimized = ir.params.get('optimized', True)
                if inplace:
                    if ir.op_type == 'external_tensor':
                        emb_layers.append(f"        val_{target_name} = init_data['{source_obj_key}']")
                        emb_layers.append(f'        if hasattr(val_{target_name}, "to_tensor") and callable(val_{target_name}.to_tensor):')
                        emb_layers.append(f'            val_{target_name} = val_{target_name}.to_tensor()')
                        emb_layers.append(f'        elif hasattr(val_{target_name}, "values") and not callable(val_{target_name}.values):')
                        emb_layers.append(f'            val_{target_name} = val_{target_name}.values')
                        
                        emb_layers.append(f'        if isinstance(val_{target_name}, nn.Parameter):')
                        emb_layers.append(f'            self.p_{target_name} = val_{target_name}')
                        emb_layers.append(f'        else:')
                        emb_layers.append(f'            if not isinstance(val_{target_name}, torch.Tensor):')
                        emb_layers.append(f'                val_{target_name} = torch.tensor(val_{target_name}, dtype=torch.float32)')
                        emb_layers.append(f'            self.p_{target_name} = nn.Parameter(val_{target_name}, requires_grad={optimized})')
                    else:
                        emb_layers.append(f"        self.p_{target_name} = init_data['{source_obj_key}']")
                else:
                    emb_layers.append(f'        import copy')
                    if ir.op_type == 'external_tensor':
                        emb_layers.append(f"        val_{target_name} = init_data['{source_obj_key}']")
                        emb_layers.append(f'        if hasattr(val_{target_name}, "to_tensor") and callable(val_{target_name}.to_tensor):')
                        emb_layers.append(f'            val_{target_name} = val_{target_name}.to_tensor()')
                        emb_layers.append(f'        elif hasattr(val_{target_name}, "values") and not callable(val_{target_name}.values):')
                        emb_layers.append(f'            val_{target_name} = val_{target_name}.values')
                        emb_layers.append(f'        if not isinstance(val_{target_name}, torch.Tensor):')
                        emb_layers.append(f'            val_{target_name} = torch.tensor(val_{target_name}, dtype=torch.float32)')
                        emb_layers.append(f"        self.p_{target_name} = nn.Parameter(copy.deepcopy(val_{target_name}), requires_grad={optimized})")
                    else:
                        emb_layers.append(f"        self.p_{target_name} = copy.deepcopy(init_data['{source_obj_key}'])")
                if ir.op_type == 'external_tensor':
                    scaling_stats = ir.params.get('scaling_stats')
                    if scaling_stats and should_auto_scale and ir.target_id not in skip_scale_ext_ids:
                        means = scaling_stats.get('col_means', [])
                        stds = scaling_stats.get('col_stds', [])
                        emb_layers.append(f"        self.register_buffer('mu_{target_name}', torch.tensor({means}, dtype=torch.float32).view(1, -1))")
                        emb_layers.append(f"        self.register_buffer('sigma_{target_name}', torch.tensor({stds}, dtype=torch.float32).view(1, -1))")
                if optimized:
                    if ir.op_type == 'external_module':
                        emb_layers.append(f'        for param in self.p_{target_name}.parameters(): param.requires_grad = True')
                    else:
                        emb_layers.append(f'        self.p_{target_name}.requires_grad = True')
                elif ir.op_type == 'external_module':
                    emb_layers.append(f'        for param in self.p_{target_name}.parameters(): param.requires_grad = False')
                else:
                    emb_layers.append(f'        self.p_{target_name}.requires_grad = False')
                    if ir.op_type == 'external_tensor':
                        mb_row_buffers.append(f'self.p_{target_name}')
        spec_creation_code = '        pass'
        if getattr(df.ctx, 'training_spec', None):
            spec = df.ctx.training_spec
            lines = []
            if spec.optimizer:
                lines.append(f"optimizer='{spec.optimizer}'")
            if spec.optimizer_args:
                lines.append(f'optimizer_args={spec.optimizer_args}')
            if spec.lr is not None:
                lines.append(f'lr={spec.lr}')
            if spec.epochs:
                lines.append(f'epochs={spec.epochs}')
            if spec.batch_size:
                lines.append(f'batch_size={spec.batch_size}')
            if spec.criterion:
                lines.append(f"criterion='{spec.criterion}'")
            if spec.weight_decay is not None:
                lines.append(f'weight_decay={spec.weight_decay}')
            if spec.use_fabric:
                lines.append(f'use_fabric={spec.use_fabric}')
            if spec.accelerator:
                lines.append(f"accelerator='{spec.accelerator}'")
            if spec.devices:
                lines.append(f'devices={spec.devices}')
            if spec.strategy:
                lines.append(f"strategy='{spec.strategy}'")
            if spec.callback:
                lines.append(f'callback=_spec_callback')
            if spec.compile_model:
                lines.append(f'compile_model={spec.compile_model}')
            if spec.compile_backend:
                lines.append(f"compile_backend='{spec.compile_backend}'")
            if spec.compile_mode:
                lines.append(f"compile_mode='{spec.compile_mode}'")
            args_str = ', '.join(lines)
            spec_creation_code = f'        if training_spec is None:\n            training_spec = TrainingSpec({args_str})'
        init_body = ['        super().__init__()']
        init_body = []
        for layer in layers:
            init_body.append(f'        self.{layer} = None # TODO: Define layer')
        for uid, obj in df.ctx.hash_table.items():
            if obj is None:
                continue
            if str(uid).startswith('_') and len(str(uid)) >= 30:
                continue
            if not getattr(obj, 'prev_ops', None):
                is_param_like = isinstance(obj, (torch.nn.Module, torch.nn.Parameter, torch.Tensor)) or getattr(obj, 'role', None) in ('parameter', 'embedding')
                if not is_param_like:
                    continue
                db_name = getattr(obj, 'db_name', uid)
                if uid not in input_map and db_name not in input_map:
                    if isinstance(obj, torch.nn.Module):
                        emb_layers.append(f'        self.p_{db_name} = init_data.get("{db_name}")')
                    else:
                        emb_layers.append(f'        val_{db_name} = init_data.get("{db_name}")')
                        emb_layers.append(f'        if val_{db_name} is not None:')
                        emb_layers.append(f'            if hasattr(val_{db_name}, "to_tensor") and callable(val_{db_name}.to_tensor):')
                        emb_layers.append(f'                val_{db_name} = val_{db_name}.to_tensor()')
                        emb_layers.append(f'            elif hasattr(val_{db_name}, "values") and not callable(val_{db_name}.values):')
                        emb_layers.append(f'                val_{db_name} = val_{db_name}.values')
                        
                        emb_layers.append(f'            if isinstance(val_{db_name}, nn.Parameter):')
                        emb_layers.append(f'                self.p_{db_name} = val_{db_name}')
                        emb_layers.append(f'            else:')
                        emb_layers.append(f'                if not isinstance(val_{db_name}, torch.Tensor):')
                        emb_layers.append(f'                    val_{db_name} = torch.tensor(val_{db_name}, dtype=torch.float32)')
                        emb_layers.append(f'                self.p_{db_name} = nn.Parameter(val_{db_name}, requires_grad=True)')
        init_body.extend(emb_layers)
        init_body.extend(lin_layers)
        if not layers and (not emb_layers) and (not lin_layers):
            init_body.append('        pass')
        init_body.append('        self.apply(self._init_weights)')
        if is_pointwise_graph and mb_row_buffers:
            buf_list = ', '.join(mb_row_buffers)
            init_body.append(f'        _mb_counts = [b.shape[0] for b in [{buf_list}] if isinstance(b, torch.Tensor) and b.ndim >= 1]')
            init_body.append('        self._supports_minibatch = (len(_mb_counts) == len([' + buf_list + ']) and len(set(_mb_counts)) == 1 and _mb_counts[0] > 0)')
            init_body.append('        self._num_rows = _mb_counts[0] if self._supports_minibatch else 0')
        else:
            init_body.append('        self._supports_minibatch = False')
            init_body.append('        self._num_rows = 0')

        def _get_var_name(uid):
            return df.ctx.id_to_uuid.get(uid, uid) if uuid_varname else uid

        hoisted_merges, hoisted_groupbys, static_init_lines = _plan_static_topology(
            ops_log, df.ctx.hash_table, should_auto_scale, skip_scale_ext_ids, _get_var_name
        )
        if static_init_lines:
            init_body.extend(static_init_lines)
        init_body.append('        self._has_static_cache = False')
        if has_static_cache:
            static_req_ext_attrs = [
                f"p_{_get_var_name(nid)}" for nid in cache_build_nodes
                if ops_log[nid].op_type == 'external_tensor' and not ops_log[nid].params.get('optimized', True)
            ]
            if static_req_ext_attrs:
                cond_sc = f"all(hasattr(self, _a) and (not isinstance(getattr(self, _a), torch.Tensor) or not getattr(self, _a).requires_grad) for _a in {repr(static_req_ext_attrs)})"
            else:
                cond_sc = "True"
            init_body.append(f"        if {cond_sc}: self._precompute_static_cache()")

        def render_pytorch_op(df_id):
            ir = ops_log.get(df_id)
            if not ir:
                return None

            def get_name(uid):
                return ctx_id_to_uuid.get(uid, uid) if uuid_varname else uid
            target = get_name(ir.target_id)

            def get_rendered_input(uid):
                if not isinstance(uid, str):
                    if hasattr(uid, 'id'):
                        return get_rendered_input(uid.id)
                    return _render_const_literal(uid)
                if uid.endswith(']') and '[' in uid:
                    uid = uid[:uid.find('[')]
                if uid in mapped_ids:
                    return get_name(uid)
                # if uid in input_map:
                #     return input_map[uid]
                display_name = get_name(uid)
                node_op = ops_log.get(uid)
                if node_op:
                    if node_op.op_type == 'parameter':
                        return f'self.p_{display_name}'
                    if node_op.op_type == 'external_tensor':
                        return display_name
                df_obj = ctx_hash_table.get(uid)
                if df_obj and (not df_obj.prev_ops):
                    db_prefix = input_map.get(df_obj.db_name, df_obj.db_name)
                    if db_prefix:
                        if db_prefix == 'self':
                            return f'self.{display_name}'
                        if db_prefix == 'wrapper':
                            pass
                        if df_obj.db_name not in input_map and uid not in input_map:
                            return f'self.p_{db_prefix}'
                        return db_prefix
                if display_name == 'wrapper':
                    pass
                return display_name

            def _has_raw_twin(uid):
                """Returns True if `uid` emits a distinct `_raw_<var>` tensor in M_raw."""
                if not bdmc_plan.enabled:
                    return False
                raw_u = uid.id if hasattr(uid, 'id') else uid
                if not isinstance(raw_u, str):
                    return False
                if raw_u.endswith(']') and '[' in raw_u:
                    raw_u = raw_u[:raw_u.find('[')]
                if raw_u in bdmc_plan.needed_raw_ids:
                    return True
                node_op = ops_log.get(raw_u)
                if node_op and node_op.op_type == 'external_tensor':
                    return bool(node_op.params.get('scaling_stats') and should_auto_scale and raw_u not in skip_scale_ext_ids)
                return False

            def get_rendered_raw_input(uid):
                """Resolves `uid` in the Raw Relational Manifold (M_raw, `_raw_<var>`)."""
                base_str = get_rendered_input(uid)
                if _has_raw_twin(uid) and not base_str.startswith('self.'):
                    return f'_raw_{base_str}'
                return base_str

            inputs = [get_rendered_input(i) for i in ir.inputs]
            raw_inputs = [get_rendered_raw_input(i) for i in ir.inputs] if bdmc_plan.enabled else inputs
            needs_raw_out = bdmc_plan.enabled and (ir.target_id in bdmc_plan.needed_raw_ids)
            func_ref = input_map.get(ir.func_name, ir.func_name)
            if ir.op_type == 'parameter':
                return None
            if ir.op_type == 'parameter':
                return None
            nonlocal last_source_context
            prefix = ''
            current_context = getattr(ir, 'source_context', None)
            if current_context:
                if current_context != last_source_context:
                    nl = '\n' if last_source_context is not None else ''
                    prefix = f'{nl}# {current_context}\n'
                    last_source_context = current_context
                else:
                    prefix = ''
            comment = prefix
            if ir.op_type == 'select':
                cols_idx = ir.params.get('cols_idx', '')
                slice_str = f"[{cols_idx}]"
                try:
                    if isinstance(cols_idx, str):
                        _idxs = [int(x.strip()) for x in cols_idx.split(',') if x.strip()]
                    else:
                        _idxs = list(cols_idx)
                    if _idxs and _idxs == list(range(_idxs[0], _idxs[-1] + 1)):
                        slice_str = f"{_idxs[0]}:{_idxs[-1] + 1}"
                except Exception:
                    pass
                
                input_ref = inputs[0]
                raw_input_ref = raw_inputs[0]
                input_id = ir.inputs[0]
                input_obj = ctx_hash_table.get(input_id)
                if input_obj and (not input_obj.prev_ops):
                    if input_ref in mapped_ids:
                        norm_stmt = f'{comment}{target} = {input_ref}[:, {slice_str}]'
                    elif input_ref.startswith('self.'):
                        norm_stmt = f'{comment}{target} = {input_ref}[:, {slice_str}]'
                    else:
                        norm_stmt = f'{comment}{target} = self.{input_ref}[:, {slice_str}]'
                else:
                    norm_stmt = f'{comment}{target} = ({input_ref} if {input_ref}.ndim > 1 else {input_ref}.view(-1, 1))[:, {slice_str}]'
                if needs_raw_out:
                    raw_stmt = f'_raw_{target} = ({raw_input_ref} if {raw_input_ref}.ndim > 1 else {raw_input_ref}.view(-1, 1))[:, {slice_str}]'
                    return f'{norm_stmt}\n{raw_stmt}'
                return norm_stmt
            elif ir.op_type == 'concat':
                axis = ir.params.get('axis', 0)
                if len(inputs) == 1:
                    norm_stmt = f'{comment}{target} = {inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1)'
                    if needs_raw_out:
                        raw_stmt = f'_raw_{target} = {raw_inputs[0]} if {raw_inputs[0]}.ndim > 1 else {raw_inputs[0]}.view(-1, 1)'
                        return f'{norm_stmt}\n{raw_stmt}'
                    return norm_stmt
                items_str = ', '.join(inputs)
                norm_stmt = f'{comment}_c_objs_{target} = [x if x.ndim > 1 else x.view(-1, 1) for x in [{items_str}]]\n            _max_b_{target} = max([x.shape[0] for x in _c_objs_{target}])\n            {target} = torch.cat([x.expand(_max_b_{target}, -1) for x in _c_objs_{target}], dim={axis})'
                if needs_raw_out:
                    raw_items_str = ', '.join(raw_inputs)
                    raw_stmt = f'_c_raw_{target} = [x if x.ndim > 1 else x.view(-1, 1) for x in [{raw_items_str}]]\n            _max_rb_{target} = max([x.shape[0] for x in _c_raw_{target}])\n            _raw_{target} = torch.cat([x.expand(_max_rb_{target}, -1) for x in _c_raw_{target}], dim={axis})'
                    return f'{norm_stmt}\n            {raw_stmt}'
                return norm_stmt
            elif ir.op_type == 'soft_filter':
                sm = ir.params.get('scale_mask') if getattr(ir, 'params', None) else None
                if sm:
                    norm_stmt = (
                        f"{comment}_sm_{target} = torch.tensor({sm}, dtype={inputs[0]}.dtype, device={inputs[0]}.device)\n"
                        f"            _g_{target} = ({inputs[1]} if {inputs[1]}.ndim > 1 else {inputs[1]}.view(-1, 1))\n"
                        f"            {target} = {inputs[0]} * (_sm_{target} * _g_{target} + (1.0 - _sm_{target}))"
                    )
                    if needs_raw_out:
                        return f"{norm_stmt}\n            _raw_{target} = {raw_inputs[0]} * (_sm_{target} * _g_{target} + (1.0 - _sm_{target}))"
                    return norm_stmt
                norm_stmt = f'{comment}{target} = {inputs[0]} * ({inputs[1]} if {inputs[1]}.ndim > 1 else {inputs[1]}.view(-1, 1))'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]} * ({inputs[1]} if {inputs[1]}.ndim > 1 else {inputs[1]}.view(-1, 1))'
                return norm_stmt
            elif ir.op_type == 'slice_rows':
                start = ir.params.get('start', '')
                end = ir.params.get('end', '')
                step = ir.params.get('step', '')
                step_str = f":{step}" if step else ""
                start_str = str(start) if start is not None else ""
                end_str = str(end) if end is not None else ""
                norm_stmt = f'{comment}{target} = {inputs[0]}[{start_str}:{end_str}{step_str}]'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]}[{start_str}:{end_str}{step_str}]'
                return norm_stmt
            elif ir.op_type == 'filter_rows':
                # BDMC Invariant 1 & 2: Apply the exact relational mask (evaluated in M_raw)
                # synchronously to both M_norm (`{target}`) and M_raw (`_raw_{target}`).
                norm_stmt = f'{comment}_fmask_{target} = ({inputs[1]}.reshape(-1) > 0)\n            _src_{target} = {inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1)\n            {target} = _src_{target}[_fmask_{target}]'
                if needs_raw_out:
                    return f'{norm_stmt}\n            _rsrc_{target} = {raw_inputs[0]} if {raw_inputs[0]}.ndim > 1 else {raw_inputs[0]}.view(-1, 1)\n            _raw_{target} = _rsrc_{target}[_fmask_{target}]'
                return norm_stmt
            elif ir.op_type == 'row_count':
                norm_stmt = f'{comment}{target} = {inputs[0]}.new_tensor([[float({inputs[0]}.shape[0]) if {inputs[0]}.ndim >= 1 else 1.0]], dtype=torch.float32)'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {target}'
                return norm_stmt
            elif ir.op_type == 'groupby_collapse':
                keys_str = ', '.join(inputs[1:])
                norm_stmt = f'{comment}{target} = fast_groupby_collapse({inputs[0]}, keys=[{keys_str}])'
                if needs_raw_out:
                    raw_kstr = ', '.join(raw_inputs[1:])
                    return f'{norm_stmt}\n_raw_{target} = fast_groupby_collapse({raw_inputs[0]}, keys=[{raw_kstr}])'
                return norm_stmt
            elif ir.op_type == 'similar':
                target_info = ir.params.get('target_str', '')
                weight = ir.params.get('weight', 1.0)
                context = ir.params.get('context', '')
                return f"{comment}# Fuzzy match: target='{target_info}', weight={weight}\n        if torch.isnan({inputs[0]}).any(): raise ValueError('Runtime Error: FUZZYMV received NULL values')\n        {target} = _emb.compute_similarity({inputs[0]}, '{target_info}', weight={weight})"
            elif ir.op_type == 'around':
                target_info = ir.params.get('target_str', inputs[1] if len(inputs) > 1 else 'unknown')
                fstr_kwargs = ir.params.get('fstr_kwargs')
                if fstr_kwargs:
                    kwargs_str = ", ".join(f"'{k}': {get_rendered_input(v)}" for k, v in fstr_kwargs.items())
                    return f"{comment}# Dynamic crontab sequence proximity: target='{target_info}'\n        {target} = _emb.compute_dynamic_cron({inputs[0]}, '{target_info}', {{{kwargs_str}}})"
                else:
                    return f"{comment}# Sequence proximity: target='{target_info}'\n        {target} = _emb.compute_proximity({inputs[0]}, '{target_info}')"
            elif ir.op_type == 'custom_op':
                op_name = ir.params.get('op_name', 'UNKNOWN')
                args_str = ', '.join(inputs)
                return f"""{comment}_entry_{target} = _ops.get('{op_name}')\n            if _entry_{target} is None: raise RuntimeError("Custom op '{op_name}' is not registered. Use ursinasql_ops.register() first.")\n            {target} = _entry_{target}['fn']({args_str})"""
            elif ir.op_type == 'soft_merge':
                params = ir.params or {}
                metric = params.get('metric', 'precomputed')
                norm = params.get('norm')
                if norm is None and params.get('softmax_dim') is not None:
                    norm = 'softmax'
                rk_idx = params.get('rkeys_idx')
                a_idx = params.get('alpha_idx')
                rk_expr = inputs[rk_idx] if rk_idx is not None else 'None'
                a_expr = inputs[a_idx] if a_idx is not None else repr(params.get('alpha_val'))
                is_theta = params.get('is_theta', True)
                dim = params.get('dim', -1)
                b_idx = params.get('blend_indices')
                scale_by_dk = bool(params.get('scale_by_dk', False))
                expose_score = bool(params.get('expose_score', False))
                blend_right = bool(params.get('blend_right', True))
                return f"{comment}{target} = pp.soft_merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, rkeys={rk_expr}, metric={repr(metric)}, norm={repr(norm)}, alpha={a_expr}, is_theta={is_theta}, dim={dim}, blend_indices={repr(b_idx)}, scale_by_dk={scale_by_dk}, expose_score={expose_score}, blend_right={blend_right})"
            elif ir.op_type == 'entmax_elastic':
                params = ir.params or {}
                a_idx = params.get('alpha_idx')
                coeff_expr = inputs[a_idx] if a_idx is not None else repr(params.get('coeff_val'))
                return f"{comment}{target} = _norm.entmax_elastic({inputs[0]}, {coeff_expr}, is_theta={params.get('is_theta', True)}, dim={params.get('dim', -1)}, n_iter={params.get('n_iter', 20)})"
            elif ir.op_type == 'unary_op':
                kwarg_str = ', '.join([f'{k}={v}' for k, v in ir.params.items()])
                if kwarg_str:
                    kwarg_str = ', ' + kwarg_str
                func_name = ir.func_name
                if bdmc_plan.enabled and ir.target_id in bdmc_plan.nonlinear_raw_specs:
                    # BDMC Positive-Domain Nonlinear Guard (e.g., ln(t.c + 1), sqrt(t.c)):
                    # Evaluate in M_raw (`_raw_<in>`) so negative z-scores never emit NaN!
                    raw_call = f'{ir.func_name}({raw_inputs[0]}{kwarg_str})'
                    return (
                        f'{comment}_raw_{target} = {raw_call}\n'
                        f'{target} = ((_raw_{target} - _raw_{target}.mean(dim=0, keepdim=True)) / _raw_{target}.std(dim=0, keepdim=True).clamp_min(1e-7)) if (_raw_{target}.ndim >= 1 and _raw_{target}.shape[0] > 1) else _raw_{target}'
                    )
                if func_name in ['relu', 'sigmoid', 'tanh', 'torch.relu', 'torch.sigmoid', 'torch.tanh']:
                    if is_inplace_safe(ir.inputs[0]) and not needs_raw_out:
                        simple_name = func_name[6:] if func_name.startswith('torch.') else func_name
                        return f'{comment}{target} = torch.{simple_name}_({inputs[0]}{kwarg_str})'
                    call_fn = f'torch.{func_name}' if not func_name.startswith('torch.') else func_name
                    norm_stmt = f'{comment}{target} = {call_fn}({inputs[0]}{kwarg_str})'
                    if needs_raw_out:
                        return f'{norm_stmt}\n_raw_{target} = {call_fn}({raw_inputs[0]}{kwarg_str})'
                    return norm_stmt
                if func_name in ['softmax', 'stable_softmax']:
                    return f'{comment}{target} = _norm.stable_softmax({inputs[0]}{kwarg_str})'
                if func_name == 'fast_softmax':
                    return f'{comment}{target} = torch.softmax({inputs[0]}{kwarg_str})'
                if func_name in ['entmax15', 'entmax']:
                    return f'{comment}from ursina_torch.normalizers import entmax15\n        {target} = entmax15({inputs[0]}{kwarg_str})'
                if func_name == 'stop_grad':
                    norm_stmt = f'{comment}{target} = _ag.stop_grad({inputs[0]})'
                    if needs_raw_out:
                        return f'{norm_stmt}\n_raw_{target} = _ag.stop_grad({raw_inputs[0]})'
                    return norm_stmt
                if func_name == 'grad_reverse':
                    _alpha = ir.params.get('alpha', 1.0)
                    norm_stmt = f'{comment}{target} = _ag.grad_reverse({inputs[0]}, {_alpha})'
                    if needs_raw_out:
                        return f'{norm_stmt}\n_raw_{target} = _ag.grad_reverse({raw_inputs[0]}, {_alpha})'
                    return norm_stmt
                if func_name in ['float', 'long', 'int', 'bool', 'double']:
                    norm_stmt = f'{comment}{target} = {inputs[0]}.{func_name}()'
                    if needs_raw_out:
                        return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]}.{func_name}()'
                    return norm_stmt
                norm_stmt = f'{comment}{target} = {ir.func_name}({inputs[0]}{kwarg_str})'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {ir.func_name}({raw_inputs[0]}{kwarg_str})'
                return norm_stmt
            elif ir.op_type == 'hard_filter':
                t = ir.params.get('threshold', 0.5)
                norm_stmt = f'{comment}{target}_mask = ({inputs[0]} >= {t}).float()\n            {target} = {inputs[0]} * ({target}_mask - {inputs[0]}.detach() + {inputs[0]})'
                if needs_raw_out:
                    return f'{norm_stmt}\n            _raw_{target} = {raw_inputs[0]} * ({target}_mask - {inputs[0]}.detach() + {inputs[0]})'
                return norm_stmt
            elif ir.op_type == 'hard_merge':
                return f'{comment}{target}_w_idx = torch.argmax({inputs[2]}, dim=1)\n            {target}_w_hard = torch.nn.functional.one_hot({target}_w_idx, num_classes={inputs[2]}.shape[1]).float()\n            {target}_w_ste = {target}_w_hard - {inputs[2]}.detach() + {inputs[2]}\n            {target}_f = torch.matmul({target}_w_ste, {inputs[1]})\n            {target} = torch.cat(({inputs[0]}, {target}_f), dim=1)'
            elif ir.op_type == 'embedding':
                idx = ir.params.get('idx', 0)
                num_emb = ir.params.get('num_embeddings', 1000)
                emb_name = f'emb_{target}'
                return f'{comment}{target} = self.{emb_name}(({inputs[0]}[:, {idx}] if {inputs[0]}.ndim > 1 else {inputs[0]}).long().abs() % {num_emb})'
            elif ir.op_type == 'agg':
                dim = ir.params.get('dim', 0)
                return f'{comment}{target} = {ir.func_name}({inputs[0]}, dim={dim})'
            elif ir.op_type == 'variadic_op':
                args_str = ', '.join(inputs)
                _func = ir.func_name.replace('torch.', '') if ir.func_name.startswith('torch.') else ir.func_name
                if _func in ['stack', 'cat']:
                    return f'{comment}{target} = torch.{_func}([{args_str}], dim=1)'
                if _func in ['fuzzy_and', 'fuzzy_or']:
                    variant = ir.params.get('variant', 'DEFAULT').upper()
                    return f"{comment}{target} = _ops.{_func}({inputs[0]}, {inputs[1]}, variant='{variant}')"
                if _func in ['add', 'sub', 'mul', 'div']:
                    if len(inputs) == 2:
                        return f'''{comment}# Broadcasting fix
        _tensors_{target} = [(x if not isinstance(x, torch.Tensor) or x.ndim > 1 else x.view(-1, 1)) for x in [{args_str}]]
        {target} = torch.{_func}(*_tensors_{target})'''
                    return f'{comment}{target} = torch.{_func}({args_str})'
                if _func in ['matmul', 'relu', 'sigmoid', 'tanh', 'softmax', 'exp', 'randn_like', 'log']:
                    return f'{comment}{target} = torch.{_func}({args_str})'
                if ir.func_name == 'grad_reverse':
                    return f'{comment}{target} = _ag.grad_reverse({inputs[0]}, {inputs[1]})'
                if ir.func_name == 'regr_cov':
                    correction = ir.params.get('correction', 0)
                    return f'{comment}{target} = torch.cov(torch.stack([{inputs[0]}.view(-1), {inputs[1]}.view(-1)]), correction={correction})[0, 1]'
                if ir.func_name == 'regr_corr':
                    return f'{comment}{target} = torch.corrcoef(torch.stack([{inputs[0]}.view(-1), {inputs[1]}.view(-1)]))[0, 1]'
                if ir.func_name == 'mse':
                    return f'{comment}{target} = F.mse_loss({args_str})'
                if ir.func_name in ['one_hot', 'torch.nn.functional.one_hot', 'F.one_hot', 'onehot']:
                    num_classes = ir.params.get('num_classes', -1)
                    kw = f', num_classes={num_classes}' if (num_classes is not None and num_classes != -1) else ''
                    raw_alias = f'\n        _raw_{target} = {target}' if needs_raw_out else ''
                    return f'{comment}_inp_{target} = {inputs[0]}.squeeze(-1) if ({inputs[0]}.ndim > 1 and {inputs[0]}.shape[-1] == 1) else {inputs[0]}\n        {target} = F.one_hot(_inp_{target}.long(){kw}).float(){raw_alias}'
                if ir.func_name in ['cross_entropy', 'torch.nn.functional.cross_entropy', 'stable_cross_entropy']:
                    in0, in1 = inputs[0], inputs[1]
                    return f'''{comment}__tgt_{target} = {in1}.squeeze(1) if ({in1}.ndim == 2 and {in1}.shape[1] == 1) else {in1}
        {target} = F.binary_cross_entropy_with_logits({in0}.view(-1), __tgt_{target}.float().view(-1)) if {in0}.shape[-1] == 1 else safe_cross_entropy({in0}, __tgt_{target})'''
                if ir.func_name in ['fast_cross_entropy', 'torch.nn.functional.fast_cross_entropy']:
                    in0, in1 = inputs[0], inputs[1]
                    return f'''{comment}__tgt_{target} = {in1}.squeeze(1) if ({in1}.ndim == 2 and {in1}.shape[1] == 1) else {in1}
        {target} = F.binary_cross_entropy_with_logits({in0}.view(-1), __tgt_{target}.float().view(-1)) if {in0}.shape[-1] == 1 else F.cross_entropy({in0}, (__tgt_{target}.long() if (__tgt_{target}.dtype != torch.long and __tgt_{target}.ndim == 1) else __tgt_{target}))'''
                if ir.func_name in ['binary_cross_entropy_with_logits', 'torch.nn.functional.binary_cross_entropy_with_logits', 'bce_with_logits']:
                    in0, in1 = inputs[0], inputs[1]
                    return f'{comment}{target} = F.binary_cross_entropy_with_logits({in0}.float(), {in1}.float())'
                if ir.func_name == 'l2_dist':
                    return f'{comment}{target} = torch.cdist({args_str})'
                if ir.func_name == 'sq_l2_dist':
                    return f'{comment}{target} = _la.sq_l2_dist({args_str})'
                if ir.func_name == 'l1_dist':
                    return f'{comment}{target} = torch.cdist({args_str}, p=1.0)'
                if ir.func_name == 'min_index':
                    return f'{comment}{target} = torch.argmin({args_str}, dim=1)'
                if ir.func_name == 'min':
                    return f'{comment}{target} = torch.min({args_str}, dim=1)[0]'
                if ir.func_name == 'mean':
                    return f'{comment}{target} = torch.mean({args_str})'
                if ir.func_name in ['long', 'float', 'int', 'double', 'bool']:
                    return f'{comment}{target} = {inputs[0]}.{ir.func_name}()'
                
                kwarg_str = ', '.join([f'{k}={v}' for k, v in ir.params.items()])
                if kwarg_str:
                    if args_str: args_str += ', ' + kwarg_str
                    else: args_str = kwarg_str
                    
                if _func == 'normalize':
                    return f'{comment}{target} = F.normalize({args_str})'
                    
                if _func == 'cast':
                    target_type = ir.params.get('target_type', 'torch.float32')
                    if target_type == "FUZZYMV":
                        target_type = "torch.float32"
                    elif target_type == "BOOLEAN":
                        target_type = "torch.bool"
                    return f'{comment}{target} = {inputs[0]}.to({target_type})'
                    
                if ir.func_name in ['torch.nn.functional.cross_entropy', 'F.cross_entropy', 'cross_entropy', 'stable_cross_entropy']:
                    return f'{comment}{target} = safe_cross_entropy({args_str})'
                if ir.func_name in ['fast_cross_entropy', 'torch.nn.functional.fast_cross_entropy']:
                    return f'{comment}{target} = F.cross_entropy({args_str})'
                if ir.func_name in ['torch.nn.functional.binary_cross_entropy', 'F.binary_cross_entropy']:
                    return f'{comment}{target} = safe_binary_cross_entropy({args_str})'
                if ir.func_name in ['torch.nn.functional.binary_cross_entropy_with_logits', 'F.binary_cross_entropy_with_logits']:
                    return f'{comment}{target} = safe_binary_cross_entropy_with_logits({args_str})'
                if ir.func_name in ['torch.nn.functional.mse_loss', 'F.mse_loss']:
                    return f'{comment}{target} = safe_mse_loss({args_str})'
                    
                return f'{comment}{target} = {ir.func_name}({args_str})'
            elif ir.op_type == 'addmm':
                beta = ir.params.get('beta', 1)
                alpha = ir.params.get('alpha', 1)
                return f'{comment}{target} = torch.addmm({inputs[0]}, {inputs[1]}, {inputs[2]}, beta={beta}, alpha={alpha})'
            elif ir.op_type == 'binary_op':
                rendered_func = ir.func_name
                use_raw_cmp = bdmc_plan.enabled and (ir.target_id in bdmc_plan.raw_comparison_ids)
                base_inputs = raw_inputs if use_raw_cmp else inputs
                actual_inputs = base_inputs
                raw_actual_inputs = raw_inputs
                if rendered_func.startswith('self.') or rendered_func.startswith('F.') or rendered_func.startswith('torch.'):
                    dummy_vals = ('None', "'None'")
                    if not rendered_func.startswith('torch.'):
                        dummy_vals = ('0', '0.0', 'None', "'None'")
                    if len(base_inputs) == 2 and (str(base_inputs[1]) in dummy_vals or base_inputs[1] in dummy_vals):
                        actual_inputs = [base_inputs[0]]
                        raw_actual_inputs = [raw_inputs[0]]
                else:
                    rendered_func = input_map.get(rendered_func, rendered_func)

                # -------------------------------------------------------------
                # BDMC Invariant 3: Differentiable Soft-Predicate Margin Scaling
                # (`SOFT WHERE`, `SOFT IF`, `SOFT CASE`, e.g. `a.x_rev > 1000.0`).
                # Evaluates raw physical difference `(_raw_lhs - _raw_rhs)` and
                # divides ONLY by training-fold `sigma` (SIGMA_ONLY), preserving
                # the exact physical zero-crossing (`sigmoid(0) = 0.5` at threshold)
                # while keeping unit-conditioned gradients!
                # -------------------------------------------------------------
                if bdmc_plan.enabled and ir.target_id in bdmc_plan.soft_margin_specs and len(raw_actual_inputs) == 2:
                    sm_spec = bdmc_plan.soft_margin_specs[ir.target_id]
                    ext_var = get_name(sm_spec.ext_id)
                    s_idxs = sm_spec.scale_indices
                    ra, rb = raw_actual_inputs[0], raw_actual_inputs[1]
                    lines = [
                        f"{comment}# BDMC SIGMA_ONLY soft-margin conditioning (preserves exact physical zero-crossing)",
                        f"_ra, _rb = {ra}, {rb}",
                        f"_rb = _rb.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _ra.ndim == 2 and _rb.ndim == 1 and _ra.shape[0] == _rb.shape[0]) else _rb",
                        f"_ra = _ra.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _rb.ndim == 2 and _ra.ndim == 1 and _rb.shape[0] == _ra.shape[0]) else _ra",
                        f"_raw_{target} = torch.sub(_ra, _rb)",
                        f"_sig_{target} = (self.sigma_{ext_var}[:, {s_idxs}].squeeze() if _raw_{target}.ndim == 1 else self.sigma_{ext_var}[:, {s_idxs}]) if hasattr(self, 'sigma_{ext_var}') else 1.0",
                        f"{target} = _raw_{target} / _sig_{target}",
                    ]
                    return '\n'.join(lines)

                # -------------------------------------------------------------
                # BDMC Invariant 1 & 2: Raw Physical Affine Shift (`t.c - 1000`):
                # - In M_raw (`_raw_<target>`): computes exact physical `_raw_lhs +/- _raw_rhs`
                #   so downstream predicates (`WHERE (t.c - 1000) > 10000`) are 100% exact.
                # - In M_norm (`<target>`): preserves the zero-mean unit-variance z-score
                #   (`((x - c) - (mu - c)) / sigma == (x - mu) / sigma`) so downstream neural
                #   layers (`matmul`) never receive un-centered `-1000` activations.
                # -------------------------------------------------------------
                if bdmc_plan.enabled and ir.target_id in bdmc_plan.affine_shift_specs and len(raw_actual_inputs) == 2:
                    as_spec = bdmc_plan.affine_shift_specs[ir.target_id]
                    norm_src = inputs[as_spec.norm_source_input_idx]
                    norm_expr = f"(-{norm_src})" if as_spec.op_kind == 'sub_right' else norm_src
                    lines = [f"{comment}# BDMC Dual-Manifold affine shift (M_raw: exact offset, M_norm: zero-mean invariant)"]
                    if needs_raw_out:
                        ra, rb = raw_actual_inputs[0], raw_actual_inputs[1]
                        lines.extend([
                            f"_ra, _rb = {ra}, {rb}",
                            f"_rb = _rb.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _ra.ndim == 2 and _rb.ndim == 1 and _ra.shape[0] == _rb.shape[0]) else _rb",
                            f"_ra = _ra.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _rb.ndim == 2 and _ra.ndim == 1 and _rb.shape[0] == _ra.shape[0]) else _ra",
                            f"_raw_{target} = {rendered_func}(_ra, _rb)",
                        ])
                    lines.append(f"{target} = {norm_expr}")
                    return '\n'.join(lines)

                args_str = ', '.join(actual_inputs)
                if rendered_func.startswith('torch.bitwise_'):
                    if len(actual_inputs) == 2:
                        lines = [
                            f"{comment}# Bitwise cast to int",
                            f"_a, _b = {actual_inputs[0]}, {actual_inputs[1]}",
                            f"_a = _a.int() if (isinstance(_a, torch.Tensor) and getattr(_a, 'is_floating_point', lambda: False)()) else int(_a) if isinstance(_a, float) else _a",
                            f"_b = _b.int() if (isinstance(_b, torch.Tensor) and getattr(_b, 'is_floating_point', lambda: False)()) else int(_b) if isinstance(_b, float) else _b",
                            f"{target} = {rendered_func}(_a, _b)",
                            f"{target} = {target}.float() if isinstance({target}, torch.Tensor) and {target}.dtype not in (torch.float32, torch.bool) else {target}"
                        ]
                        if needs_raw_out:
                            lines.append(f"_raw_{target} = {target}")
                        return '\n'.join(lines)
                    elif len(actual_inputs) == 1:
                        lines = [
                            f"{comment}# Bitwise cast to int",
                            f"_a = {actual_inputs[0]}",
                            f"_a = _a.int() if (isinstance(_a, torch.Tensor) and getattr(_a, 'is_floating_point', lambda: False)()) else int(_a) if isinstance(_a, float) else _a",
                            f"{target} = {rendered_func}(_a)",
                            f"{target} = {target}.float() if isinstance({target}, torch.Tensor) and {target}.dtype not in (torch.float32, torch.bool) else {target}"
                        ]
                        if needs_raw_out:
                            lines.append(f"_raw_{target} = {target}")
                        return '\n'.join(lines)
                if rendered_func in ['torch.add', 'torch.sub', 'torch.mul', 'torch.div'] and len(actual_inputs) == 2:
                    lines = [
                        f"{comment}# Broadcasting fix for binary_op",
                        f"_a, _b = {actual_inputs[0]}, {actual_inputs[1]}",
                        f"_b = _b.view(-1, 1) if (isinstance(_a, torch.Tensor) and isinstance(_b, torch.Tensor) and _a.ndim == 2 and _b.ndim == 1 and _a.shape[0] == _b.shape[0]) else _b",
                        f"_a = _a.view(-1, 1) if (isinstance(_a, torch.Tensor) and isinstance(_b, torch.Tensor) and _b.ndim == 2 and _a.ndim == 1 and _b.shape[0] == _a.shape[0]) else _a",
                        f"{target} = {rendered_func}(_a, _b)"
                    ]
                    if needs_raw_out:
                        ra, rb = raw_actual_inputs[0], raw_actual_inputs[1]
                        lines.extend([
                            f"_ra, _rb = {ra}, {rb}",
                            f"_rb = _rb.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _ra.ndim == 2 and _rb.ndim == 1 and _ra.shape[0] == _rb.shape[0]) else _rb",
                            f"_ra = _ra.view(-1, 1) if (isinstance(_ra, torch.Tensor) and isinstance(_rb, torch.Tensor) and _rb.ndim == 2 and _ra.ndim == 1 and _rb.shape[0] == _ra.shape[0]) else _ra",
                            f"_raw_{target} = {rendered_func}(_ra, _rb)",
                        ])
                    return '\n'.join(lines)
                if rendered_func in ['torch.nn.functional.cross_entropy', 'F.cross_entropy']:
                    return f'{comment}{target} = safe_cross_entropy({args_str})'
                if rendered_func in ['torch.nn.functional.binary_cross_entropy', 'F.binary_cross_entropy']:
                    return f'{comment}{target} = safe_binary_cross_entropy({args_str})'
                if rendered_func in ['torch.nn.functional.binary_cross_entropy_with_logits', 'F.binary_cross_entropy_with_logits']:
                    return f'{comment}{target} = safe_binary_cross_entropy_with_logits({args_str})'
                if rendered_func in ['torch.nn.functional.mse_loss', 'F.mse_loss']:
                    return f'{comment}{target} = safe_mse_loss({args_str})'
                norm_stmt = f"{comment}{target} = {rendered_func}({args_str})"
                if needs_raw_out:
                    if use_raw_cmp:
                        return f"{norm_stmt}\n_raw_{target} = {target}"
                    raw_args_str = ', '.join(raw_actual_inputs)
                    return f"{norm_stmt}\n_raw_{target} = {rendered_func}({raw_args_str})"
                return norm_stmt
            elif ir.op_type == 'groupby_transform':
                func_name = ir.params.get('func', 'mean')
                grouped_df = inputs[0]
                key_tensors = inputs[1:]
                keys_str = ', '.join(key_tensors)
                func_repr = repr(func_name) if isinstance(func_name, list) else f"'{func_name}'"
                if ir.target_id in hoisted_groupbys:
                    gb_ref = hoisted_groupbys[ir.target_id]
                    norm_stmt = f"{comment}{target} = fast_groupby_transform({grouped_df}, keys=[{keys_str}], func={func_repr}, inverse_indices=self._gb_inv_{gb_ref}, num_groups=self._gb_ng_{gb_ref}) if (_use_static_topo and hasattr(self, '_gb_inv_{gb_ref}') and hasattr(self, '_gb_ng_{gb_ref}')) else fast_groupby_transform({grouped_df}, keys=[{keys_str}], func={func_repr})"
                    if needs_raw_out:
                        raw_gdf = raw_inputs[0]
                        raw_kstr = ', '.join(raw_inputs[1:])
                        raw_stmt = f"_raw_{target} = fast_groupby_transform({raw_gdf}, keys=[{raw_kstr}], func={func_repr}, inverse_indices=self._gb_inv_{gb_ref}, num_groups=self._gb_ng_{gb_ref}) if (_use_static_topo and hasattr(self, '_gb_inv_{gb_ref}') and hasattr(self, '_gb_ng_{gb_ref}')) else fast_groupby_transform({raw_gdf}, keys=[{raw_kstr}], func={func_repr})"
                        return f"{norm_stmt}\n{raw_stmt}"
                    return norm_stmt
                norm_stmt = f'{comment}{target} = fast_groupby_transform({grouped_df}, keys=[{keys_str}], func={func_repr})'
                if needs_raw_out:
                    raw_gdf = raw_inputs[0]
                    raw_kstr = ', '.join(raw_inputs[1:])
                    return f'{norm_stmt}\n_raw_{target} = fast_groupby_transform({raw_gdf}, keys=[{raw_kstr}], func={func_repr})'
                return norm_stmt
            elif ir.op_type == 'merge':
                how = ir.params.get('how', 'inner')
                if ir.target_id in hoisted_merges:
                    if how in ('inner', 'left', 'right'):
                        norm_stmt = f"{comment}{target} = pp.apply_static_merge({inputs[0]}, {inputs[1]}, self._m_a_{target}, self._m_b_{target}, how='{how}') if (_use_static_topo and hasattr(self, '_m_a_{target}') and hasattr(self, '_m_b_{target}')) else pp.merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, {inputs[3]}, how='{how}')"
                        if needs_raw_out:
                            raw_stmt = f"_raw_{target} = pp.apply_static_merge({raw_inputs[0]}, {raw_inputs[1]}, self._m_a_{target}, self._m_b_{target}, how='{how}') if (_use_static_topo and hasattr(self, '_m_a_{target}') and hasattr(self, '_m_b_{target}')) else pp.merge_tensors({raw_inputs[0]}, {raw_inputs[1]}, {raw_inputs[2]}, {raw_inputs[3]}, how='{how}')"
                            return f"{norm_stmt}\n{raw_stmt}"
                        return norm_stmt
                    elif how == 'left_anti':
                        norm_stmt = f"{comment}{target} = pp.apply_static_merge({inputs[0]}, {inputs[1]}, self._m_a_{target}, None, how='{how}') if (_use_static_topo and hasattr(self, '_m_a_{target}')) else pp.merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, {inputs[3]}, how='{how}')"
                        if needs_raw_out:
                            raw_stmt = f"_raw_{target} = pp.apply_static_merge({raw_inputs[0]}, {raw_inputs[1]}, self._m_a_{target}, None, how='{how}') if (_use_static_topo and hasattr(self, '_m_a_{target}')) else pp.merge_tensors({raw_inputs[0]}, {raw_inputs[1]}, {raw_inputs[2]}, {raw_inputs[3]}, how='{how}')"
                            return f"{norm_stmt}\n{raw_stmt}"
                        return norm_stmt
                norm_stmt = f"{comment}{target} = pp.merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, {inputs[3]}, how='{how}')"
                if needs_raw_out:
                    return f"{norm_stmt}\n_raw_{target} = pp.merge_tensors({raw_inputs[0]}, {raw_inputs[1]}, {raw_inputs[2]}, {raw_inputs[3]}, how='{how}')"
                return norm_stmt
            elif ir.op_type == 'case_when':
                case_specs = ir.params.get('cases', [])
                default_spec = ir.params.get('default')
                
                if default_spec:
                    if default_spec['type'] == 'df':
                        current_expr = inputs[default_spec['idx']]
                    else:
                        current_expr = str(default_spec['val'])
                else:
                    current_expr = "None"
                
                for i in reversed(range(len(case_specs))):
                    val_spec = case_specs[i]
                    mask_idx = val_spec['mask_idx']
                    mask_var = inputs[mask_idx]
                    if val_spec['type'] == 'df':
                        val_var = inputs[val_spec['idx']]
                    else:
                        val_var = str(val_spec['val'])
                    
                    if current_expr == "None":
                        # If no default, PyTorch needs a tensor. We'll use zeros matching val_var shape
                        # But actually if default is None, it defaults to val_var (this might be slightly wrong but better than None)
                        # Let's use val_var
                        current_expr = f"torch.zeros_like({val_var})" if not val_var.replace('.','').isdigit() else "0"
                    
                    current_expr = f"torch.where(({mask_var}).bool(), {val_var}, {current_expr})"
                
                return f"{comment}{target} = ({current_expr}).float()"
            elif ir.op_type == 'if_expr':
                cond_idx = ir.params.get('cond_idx', 0)
                true_idx = ir.params.get('true_idx', 1)
                false_idx = ir.params.get('false_idx', 2)
                return f"{comment}{target} = torch.where({inputs[cond_idx]}, {inputs[true_idx]}, {inputs[false_idx]})"
            elif ir.op_type == 'soft_if':
                is_margin = bool(ir.params.get('is_margin', False))
                tau = float(ir.params.get('tau', 1.0))
                return f"{comment}{target} = pp.soft_if_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, is_margin={is_margin}, tau={tau})"
            elif ir.op_type == 'soft_case':
                norm = ir.params.get('norm', 'entmax15')
                is_theta = bool(ir.params.get('is_theta', True))
                n_iter = int(ir.params.get('n_iter', 20))
                n_conds = int(ir.params.get('n_conds', 0))
                alpha_idx = ir.params.get('alpha_idx')
                if alpha_idx is not None:
                    alpha_arg = inputs[alpha_idx]
                    val_end = alpha_idx
                else:
                    alpha_arg = repr(ir.params.get('alpha_val'))
                    val_end = len(inputs)
                cond_args = ', '.join(inputs[:n_conds])
                val_args = ', '.join(inputs[n_conds:val_end])
                return f"{comment}{target} = pp.soft_case_tensors([{cond_args}], [{val_args}], norm='{norm}', alpha={alpha_arg}, is_theta={is_theta}, n_iter={n_iter})"
            elif ir.op_type == 'linear':
                layer_name = get_name(ir.target_id)
                return f'{comment}{target} = self.lin_{layer_name}({inputs[0]})'
            elif ir.op_type == 'monotonic_tensor':
                layer_name = get_name(ir.target_id)
                return f'{comment}{target} = self.mono_{layer_name}({inputs[0]})'
            elif ir.op_type == 'dropout':
                p = ir.params.get('p', 0.5)
                return f'{comment}{target} = F.dropout({inputs[0]}, p={p}, training=self.training)'
            elif ir.op_type in ['softmax', 'stable_softmax']:
                dim = ir.params.get('dim', 1)
                return f'{comment}{target} = _norm.stable_softmax({inputs[0]}, dim={dim})'
            elif ir.op_type == 'fast_softmax':
                dim = ir.params.get('dim', 1)
                return f'{comment}{target} = F.softmax({inputs[0]}, dim={dim})'
            elif ir.op_type in ['entmax15', 'entmax']:
                dim = ir.params.get('dim', -1)
                return f'{comment}{target} = _norm.entmax15({inputs[0]}, dim={dim})'

            elif ir.op_type == 'view':
                shape = ir.params.get('shape')
                shape_str = ', '.join(map(str, shape))
                return f'{comment}{target} = {inputs[0]}.view({shape_str})'
            elif ir.op_type == 'transpose':
                dim0 = ir.params.get('dim0', 0)
                dim1 = ir.params.get('dim1', 1)
                return f'{comment}{target} = torch.transpose({inputs[0]}, {dim0}, {dim1})'
            elif ir.op_type == 'external_tensor':
                input_var = input_map.get(str(ir.target_id))
                if not input_var and ir.params.get('db_name'):
                    input_var = input_map.get(ir.params.get('db_name'))
                db_name = ir.params.get('db_name', target)
                if input_var == 'x':
                    raw_val = f'x if x is not None else kwargs.get("{db_name}", self.p_{target})'
                else:
                    if input_var and input_var != db_name:
                        raw_val = f'kwargs.get("{input_var}", kwargs.get("{db_name}", self.p_{target}))'
                    else:
                        raw_val = f'kwargs.get("{db_name}", self.p_{target})'
                if is_pointwise_graph and not ir.params.get('optimized', True):
                    raw_val = f'(({raw_val})[_batch_idx] if _batch_idx is not None else ({raw_val}))'
                raw_val = f'_to_external_tensor({raw_val}, self.p_{target})'
                
                scaling_stats = ir.params.get('scaling_stats')
                if scaling_stats and should_auto_scale and ir.target_id not in skip_scale_ext_ids:
                    f_idx = scaling_stats.get('float_indices', [])
                    num_cols = scaling_stats.get('num_cols', len(f_idx))
                    raw_init = f"{raw_val}.detach().requires_grad_(True)" if ir.target_id in grad_enabled_ext_ids else raw_val
                    if len(f_idx) == num_cols:
                        return f"{comment}_raw_{target} = {raw_init}\n{target} = ((_raw_{target} - self.mu_{target}) / self.sigma_{target}) if (hasattr(self, 'mu_{target}') and hasattr(self, 'sigma_{target}')) else _raw_{target}"
                    else:
                        return f"{comment}_raw_{target} = {raw_init}\n_norm_{target} = _raw_{target}.clone()\n_norm_{target}[:, {f_idx}] = ((_raw_{target}[:, {f_idx}] - self.mu_{target}) / self.sigma_{target}) if (hasattr(self, 'mu_{target}') and hasattr(self, 'sigma_{target}')) else _raw_{target}[:, {f_idx}]\n{target} = _norm_{target}"
                else:
                    if ir.target_id in grad_enabled_ext_ids:
                        return f'{comment}{target} = {raw_val}.detach().requires_grad_(True)'
                    return f'{comment}{target} = {raw_val}'
            elif ir.op_type == 'autograd':
                t_base_id, t_cols_idx, t_sq_dim, t_use_raw = autograd_target_plan.get(ir.target_id, (ir.inputs[1], None, None, False))
                t_name = get_name(t_base_id)
                t_expr = f'_raw_{t_name}' if t_use_raw else t_name
                norm_stmt = f'{comment}{target} = _ag.compute_grad({inputs[0]}, {t_expr}, cols_idx={repr(t_cols_idx)}, squeeze_dim={repr(t_sq_dim)})'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {target}'
                return norm_stmt
            elif ir.op_type == 'linalg':
                fn = ir.func_name
                p = ir.params or {}
                if fn == 'eye':
                    n_val = int(p.get('n', 1))
                    norm_stmt = f'{comment}{target} = _la.eye({repr(n_val)}, device=_la.module_device(self))'
                elif fn == 'pinv':
                    if len(inputs) >= 2:
                        norm_stmt = f'{comment}{target} = _la.pinv({inputs[0]}, rcond={inputs[1]})'
                    elif 'rcond' in p and p['rcond'] is not None:
                        norm_stmt = f'{comment}{target} = _la.pinv({inputs[0]}, rcond={repr(float(p["rcond"]))})'
                    else:
                        norm_stmt = f'{comment}{target} = _la.pinv({inputs[0]})'
                elif fn == 'solve':
                    if len(inputs) >= 3:
                        norm_stmt = f'{comment}{target} = _la.solve({inputs[0]}, {inputs[1]}, jitter={inputs[2]})'
                    else:
                        jit = repr(float(p.get('jitter', 0.0)))
                        norm_stmt = f'{comment}{target} = _la.solve({inputs[0]}, {inputs[1]}, jitter={jit})'
                elif fn in ('cholesky', 'eigh_packed', 'eigh_vals', 'eigh_vecs', 'logdet'):
                    default_jit = 1e-6 if fn == 'cholesky' else 0.0
                    if len(inputs) >= 2:
                        norm_stmt = f'{comment}{target} = _la.{fn}({inputs[0]}, jitter={inputs[1]})'
                    else:
                        jit = repr(float(p.get('jitter', default_jit)))
                        norm_stmt = f'{comment}{target} = _la.{fn}({inputs[0]}, jitter={jit})'
                elif fn in ('det', 'trace', 'diag', 'transpose'):
                    norm_stmt = f'{comment}{target} = _la.{fn}({inputs[0]})'
                else:
                    raise ValueError(f"Unsupported linalg IR function: '{fn}'")
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {target}'
                return norm_stmt
            elif ir.op_type == 'parameter':
                if ir.target_id in weight_norm_ids:
                    return f'{comment}{target} = self.g_{target} * (self.p_{target} / self.p_{target}.norm(dim=0, keepdim=True).clamp_min(1e-8))'
                return f'{comment}{target} = self.p_{target}'
            elif ir.op_type == 'scale_transform':
                st_spec = bdmc_plan.scale_transform_specs.get(ir.target_id)
                st_mode = str(ir.params.get('mode', 'scale_val')).lower()
                st_col_name = str(ir.params.get('col_name', '') or target)
                has_sym = bool(ir.params.get('has_sym_val', False))
                lit_val = ir.params.get('literal_val', 0.0)
                if st_spec is None:
                    if st_mode in ('unscale_val', 'unscale_spread'):
                        raise ValueError(f"Unable to unscale column '{st_col_name}'")
                    is_ident = True
                    ext_var, st_idx = None, None
                else:
                    is_ident = st_spec.is_identity or (not bdmc_plan.enabled) or (st_spec.ext_id is None) or (st_spec.scale_idx is None)
                    ext_var = get_name(st_spec.ext_id) if st_spec.ext_id else None
                    st_idx = st_spec.scale_idx
                if is_ident:
                    if has_sym and len(inputs) >= 2:
                        return f'{comment}{target} = {inputs[1]}'
                    return f'{comment}{target} = {inputs[0]}.new_full((1,), {repr(float(lit_val))}, dtype=torch.float32)'
                mu_expr = f'self.mu_{ext_var}[:, {st_idx}].squeeze()'
                sig_expr = f'self.sigma_{ext_var}[:, {st_idx}].squeeze()'
                if has_sym and len(inputs) >= 2:
                    v_expr = inputs[1]
                    if st_mode == 'scale_val':
                        return f'{comment}{target} = ({v_expr} - {mu_expr}) / {sig_expr}'
                    elif st_mode == 'scale_spread':
                        return f'{comment}{target} = {v_expr} / {sig_expr}'
                    elif st_mode == 'unscale_val':
                        return f'{comment}{target} = {v_expr} * {sig_expr} + {mu_expr}'
                    elif st_mode == 'unscale_spread':
                        return f'{comment}{target} = {v_expr} * {sig_expr}'
                else:
                    v_lit = repr(float(lit_val))
                    if st_mode == 'scale_val':
                        return f'{comment}{target} = (({v_lit} - {mu_expr}) / {sig_expr}).reshape(1)'
                    elif st_mode == 'scale_spread':
                        return f'{comment}{target} = ({v_lit} / {sig_expr}).reshape(1)'
                    elif st_mode == 'unscale_val':
                        return f'{comment}{target} = ({v_lit} * {sig_expr} + {mu_expr}).reshape(1)'
                    elif st_mode == 'unscale_spread':
                        return f'{comment}{target} = ({v_lit} * {sig_expr}).reshape(1)'
                raise ValueError(f"Unsupported scale_transform mode '{st_mode}'")
            elif ir.op_type == 'external_module':
                arg_str = ', '.join(inputs)
                return f'{comment}{target} = self.p_{target}({arg_str})'
            elif ir.op_type == 'argsort':
                desc = ir.params.get('descending', False)
                return f'{comment}{target} = torch.argsort({inputs[0]}.reshape(-1), dim=0, descending={desc}, stable=True)'
            elif ir.op_type == 'take':
                return f'{comment}{target} = torch.index_select({inputs[0]}, 0, {inputs[1]})'
            elif ir.op_type == 'combine_dfs':
                if len(inputs) == 1:
                    norm_stmt = f'{comment}{target} = {inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1)'
                    if needs_raw_out:
                        return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]} if {raw_inputs[0]}.ndim > 1 else {raw_inputs[0]}.view(-1, 1)'
                    return norm_stmt
                arg_list = ', '.join(inputs)
                norm_stmt = f'{comment}_tensors_{target} = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [{arg_list}]]\n            _max_size_{target} = max(x.size(0) for x in _tensors_{target})\n            _tensors_{target} = [x.expand(_max_size_{target}, -1) if x.size(0) == 1 else x for x in _tensors_{target}]\n            {target} = torch.cat(_tensors_{target}, dim=1)'
                if needs_raw_out:
                    raw_arg_list = ', '.join(raw_inputs)
                    raw_stmt = f'_rtensors_{target} = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [{raw_arg_list}]]\n            _rmax_size_{target} = max(x.size(0) for x in _rtensors_{target})\n            _rtensors_{target} = [x.expand(_rmax_size_{target}, -1) if x.size(0) == 1 else x for x in _rtensors_{target}]\n            _raw_{target} = torch.cat(_rtensors_{target}, dim=1)'
                    return f'{norm_stmt}\n            {raw_stmt}'
                return norm_stmt
            elif ir.op_type == 'squeeze':
                dim = ir.params.get('dim')
                dim_str = f', {dim}' if dim is not None else ''
                norm_stmt = f'{comment}{target} = torch.squeeze({inputs[0]}{dim_str})'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = torch.squeeze({raw_inputs[0]}{dim_str})'
                return norm_stmt
            elif ir.op_type == 'head':
                n = ir.params.get('n', 5)
                norm_stmt = f'{comment}{target} = {inputs[0]}[:{n}]'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]}[:{n}]'
                return norm_stmt
            elif ir.op_type == 'tail':
                n = ir.params.get('n', 5)
                norm_stmt = f'{comment}{target} = {inputs[0]}[-{n}:]'
                if needs_raw_out:
                    return f'{norm_stmt}\n_raw_{target} = {raw_inputs[0]}[-{n}:]'
                return norm_stmt
            elif ir.op_type == 'window_function':
                func = ir.params.get('func', 'rank')
                asc = ir.params.get('ascending', True)
                n_part = int(ir.params.get('num_partition_keys', 0))
                n_order = int(ir.params.get('num_order_keys', 0))
                offset = int(ir.params.get('offset', 1))
                fv = ir.params.get('fill_value', float('nan'))
                fv_str = "float('nan')" if (isinstance(fv, float) and fv != fv) else repr(fv)
                args_str = ', '.join(inputs)
                norm_stmt = f"{comment}{target} = pp.apply_window_function({args_str}, func={repr(func)}, ascending={repr(asc)}, n_part={n_part}, n_order={n_order}, offset={offset}, fill_value={fv_str})"
                if needs_raw_out:
                    raw_args = ', '.join(raw_inputs)
                    return f"{norm_stmt}\n_raw_{target} = pp.apply_window_function({raw_args}, func={repr(func)}, ascending={repr(asc)}, n_part={n_part}, n_order={n_order}, offset={offset}, fill_value={fv_str})"
                return norm_stmt
            elif ir.op_type == 'shift':
                p = int(ir.params.get('periods', 1))
                fv = ir.params.get('fill_value', float('nan'))
                fv_str = "float('nan')" if (isinstance(fv, float) and fv != fv) else repr(fv)
                return f'{comment}{target} = pp.apply_shift({inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1), periods={p}, fill_value={fv_str})'
            elif ir.op_type == 'rolling':
                w = int(ir.params.get('window', 3))
                mp = ir.params.get('min_periods')
                c = bool(ir.params.get('center', False))
                f = ir.params.get('func', 'mean')
                return f"{comment}{target} = pp.apply_rolling({inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1), window={w}, min_periods={repr(mp)}, center={c}, func={repr(f)})"
            elif ir.op_type == 'fillna':
                v = ir.params.get('value', 0.0)
                return f'{comment}{target} = pp.apply_fillna({inputs[0]}, value={repr(v)})'
            elif ir.op_type in ('cumsum', 'cummin', 'cummax'):
                ax = int(ir.params.get('axis', 0))
                return f"{comment}{target} = pp.apply_cumop({inputs[0]}, func={repr(ir.op_type)}, axis={ax})"
            elif ir.op_type == 'unique':
                return f'{comment}{target} = pp.apply_unique({inputs[0]})'
            elif ir.op_type == 'nunique':
                dn = bool(ir.params.get('dropna', True))
                return f'{comment}{target} = pp.apply_nunique({inputs[0]}, dropna={dn})'
            return f'# unknown op type: {ir.op_type}'
        needs_helper = any((ir.op_type in ('groupby_transform', 'groupby_collapse') for ir in ops_log.values()))
        if needs_helper:
            helper_code = "\ndef fast_groupby_transform(df, keys, func='mean', inverse_indices=None, num_groups=None):\n    if not keys and inverse_indices is None: return df\n    is_1d = df.ndim == 1\n    if is_1d: df = df.view(-1, 1)\n    if inverse_indices is None or num_groups is None:\n        inverse_indices, num_groups = pp.compute_static_groupby_topology(keys)\n    out_dim = df.shape[1]\n    \n    # 3. Handle Recursive/List funcs\n    if isinstance(func, list):\n        res_list = []\n        for f in func:\n            res_list.append(fast_groupby_transform(df, keys, func=f, inverse_indices=inverse_indices, num_groups=num_groups))\n        return torch.cat(res_list, dim=1)\n\n    # 4. Aggregations\n    # Common: Counts\n    ones = torch.ones(df.shape[0], 1, device=df.device, dtype=df.dtype)\n    counts = torch.zeros(num_groups, 1, device=df.device, dtype=df.dtype)\n    counts.index_add_(0, inverse_indices, ones)\n    counts_clamped = counts.clamp(min=1.0) # Avoid div by zero\n\n    res = df\n    if func == 'count':\n        # Broadcast counts back\n        res = torch.index_select(counts, 0, inverse_indices).expand(-1, out_dim)\n\n    elif func == 'sum' or func == 'mean' or func == 'std':\n        sums = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype)\n        sums.index_add_(0, inverse_indices, df)\n        \n        if func == 'sum':\n            res = torch.index_select(sums, 0, inverse_indices)\n            \n        elif func == 'mean':\n            means = sums / counts_clamped\n            res = torch.index_select(means, 0, inverse_indices)\n            \n        elif func == 'std':\n            # E[X^2] - (E[X])^2\n            sums_sq = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype)\n            sums_sq.index_add_(0, inverse_indices, df ** 2)\n            means_sq = sums_sq / counts_clamped\n            means = sums / counts_clamped\n            var = means_sq - (means ** 2)\n            var = var.clamp(min=0.0) # Numerical stability\n            stds = torch.sqrt(var + 1e-8)\n            res = torch.index_select(stds, 0, inverse_indices)\n\n    elif func == 'min':\n        mins = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('inf'))\n        try:\n             mins.index_reduce_(0, inverse_indices, df, reduce='amin', include_self=False)\n        except:\n             mins = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('inf'))\n             idx_expand = inverse_indices.unsqueeze(1).expand(-1, out_dim)\n             mins.scatter_reduce_(0, idx_expand, df, reduce='amin', include_self=False)\n        res = torch.index_select(mins, 0, inverse_indices)\n    \n    elif func == 'max':\n        maxs = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('-inf'))\n        try:\n             maxs.index_reduce_(0, inverse_indices, df, reduce='amax', include_self=False)\n        except:\n             idx_expand = inverse_indices.unsqueeze(1).expand(-1, out_dim)\n             maxs.scatter_reduce_(0, idx_expand, df, reduce='amax', include_self=False)\n        res = torch.index_select(maxs, 0, inverse_indices)\n\n    elif isinstance(func, str) and (func == 'median' or func.startswith('quantile:')):\n        q_val = 0.5 if func == 'median' else float(func.split(':', 1)[1])\n        counts_long = counts.squeeze(1).long()\n        perm = torch.argsort(inverse_indices)\n        sg = inverse_indices[perm]\n        gs = torch.cumsum(counts_long, dim=0) - counts_long\n        rk = torch.arange(df.shape[0], device=df.device) - gs[sg]\n        max_c = int(counts_long.max().item()) if df.shape[0] > 0 else 1\n        pad_inf = torch.full((num_groups, max_c, out_dim), float('inf'), device=df.device, dtype=df.dtype)\n        pad_inf[sg, rk] = df[perm]\n        s_pad, _ = torch.sort(pad_inf, dim=1)\n        v_idx = q_val * (counts_clamped.squeeze(1) - 1.0)\n        lo = v_idx.floor().long().clamp(min=0, max=max_c - 1)\n        hi = v_idx.ceil().long().clamp(min=0, max=max_c - 1)\n        frac = (v_idx - lo.to(df.dtype)).unsqueeze(1)\n        ga = torch.arange(num_groups, device=df.device)\n        q_groups = s_pad[ga, lo] * (1.0 - frac) + s_pad[ga, hi] * frac\n        res = torch.index_select(q_groups, 0, inverse_indices)\n\n    if is_1d: return res.squeeze(1)\n    return res\n\ndef fast_groupby_collapse(df, keys):\n    if not keys or df.ndim == 0 or df.shape[0] == 0:\n        return df\n    is_1d = df.ndim == 1\n    if is_1d: df = df.view(-1, 1)\n    inverse_indices, num_groups = pp.compute_static_groupby_topology(keys)\n    pos = torch.arange(df.shape[0], device=df.device, dtype=torch.long)\n    first_idx = torch.full((num_groups,), df.shape[0], device=df.device, dtype=torch.long)\n    first_idx.scatter_reduce_(0, inverse_indices, pos, reduce='amin', include_self=True)\n    res = torch.index_select(df, 0, first_idx)\n    if is_1d: return res.squeeze(1)\n    return res\n"
        else:
            helper_code = ''

        # Always append my_vector_stack and safe loss helpers
        helper_code += f"\n_BALANCED_CLASS_WEIGHT = {is_balanced_cw}\n"
        helper_code += """
def safe_cross_entropy(pred, target):
    if pred.ndim == 1 or (pred.ndim == 2 and pred.shape[1] == 1):
        p = pred.view(-1, 1)
        t = target.float().view(-1, 1)
        w = None
        if _BALANCED_CLASS_WEIGHT and t.numel() > 0:
            n_pos = (t > 0.5).float().sum().clamp(min=1.0)
            n_neg = (t <= 0.5).float().sum().clamp(min=1.0)
            tot = float(t.numel())
            w = torch.where(t > 0.5, tot / (2.0 * n_pos), tot / (2.0 * n_neg))
        if (p >= 0.0).all() and (p <= 1.0).all():
            return F.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t, weight=w)
        else:
            return F.binary_cross_entropy_with_logits(p, t, weight=w)
    t = target.long()
    if t.ndim > 1:
        t = t.squeeze(1)
    cw = None
    if _BALANCED_CLASS_WEIGHT and t.numel() > 0:
        n_cls = pred.shape[-1]
        counts = torch.bincount(t.clamp(min=0, max=n_cls - 1), minlength=n_cls).float().clamp(min=1.0)
        cw = float(t.numel()) / (float(n_cls) * counts)
    return _norm.stable_cross_entropy(pred, t, weight=cw)

def safe_binary_cross_entropy(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    t = target.float().view_as(p)
    return F.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t)

def safe_binary_cross_entropy_with_logits(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    t = target.float().view_as(p)
    return F.binary_cross_entropy_with_logits(p, t)

def safe_mse_loss(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    if isinstance(target, torch.Tensor):
        t = target.float().view_as(p) if target.dtype != torch.float32 else target.view_as(p)
    else:
        t = torch.full_like(p, float(target))
    return F.mse_loss(p, t)

def _to_external_tensor(val, ref_tensor):
    if isinstance(val, torch.Tensor):
        return val
    if hasattr(val, '_data_tensor') and isinstance(val._data_tensor, torch.Tensor):
        return val._data_tensor
    if hasattr(val, 'values'):
        import numpy as np
        arr = np.asarray(val.values, dtype=np.float32)
        return torch.as_tensor(arr, dtype=ref_tensor.dtype, device=ref_tensor.device)
    return torch.as_tensor(val, dtype=ref_tensor.dtype, device=ref_tensor.device)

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

def _compute_empirical_prior(init_data, shape, target_col=None, is_regression=False, is_target_scaled=False):
    import torch
    import numpy as np
    num_classes = shape[0] if len(shape) > 0 else 1
    tgt_tensor = None
    if init_data:
        if target_col and target_col in init_data:
            tgt_tensor = init_data[target_col]
        elif target_col and any(hasattr(v, 'columns') and target_col in v.columns for v in init_data.values()):
            for v in init_data.values():
                if hasattr(v, 'columns') and target_col in v.columns:
                    tgt_tensor = v[target_col]
                    break
        if tgt_tensor is None:
            for candidate in ['df_target', 'target', 'y', 'labels', 'df_y']:
                if candidate in init_data:
                    tgt_tensor = init_data[candidate]
                    break
        if tgt_tensor is None:
            for k, v in init_data.items():
                if k.startswith('_') or k.startswith('p_'): continue
                if hasattr(v, 'columns'):
                    for col_name in ['target', 'label', 'y', 'class', 'dropout']:
                        if col_name in v.columns:
                            tgt_tensor = v[col_name]
                            break
                elif hasattr(v, 'cols'):
                    for col_name in ['target', 'label', 'y', 'class', 'dropout']:
                        if col_name in v.cols:
                            tgt_tensor = v
                            break
                if tgt_tensor is not None:
                    break

    if tgt_tensor is not None:
        y_arr = None
        if hasattr(tgt_tensor, '_data_tensor') and tgt_tensor._data_tensor is not None:
            cols = getattr(tgt_tensor, 'cols', [])
            idx = 0
            for candidate_col in ([target_col] if target_col else ['target', 'label', 'y', 'class', 'dropout']):
                if candidate_col and candidate_col in cols:
                    idx = cols.index(candidate_col)
                    break
            y_arr = tgt_tensor._data_tensor[:, idx]
        elif hasattr(tgt_tensor, 'columns') and hasattr(tgt_tensor, '__getitem__'):
            target_key = target_col if (target_col and target_col in tgt_tensor.columns) else None
            if not target_key:
                for candidate_col in ['target', 'label', 'y', 'class', 'dropout']:
                    if candidate_col in tgt_tensor.columns:
                        target_key = candidate_col
                        break
            if target_key:
                y_arr = tgt_tensor[target_key].values
            elif len(tgt_tensor.columns) == 1:
                y_arr = tgt_tensor.iloc[:, 0].values
        elif hasattr(tgt_tensor, 'values') and not callable(tgt_tensor.values):
            y_arr = tgt_tensor.values
        elif hasattr(tgt_tensor, 'to_tensor') and callable(tgt_tensor.to_tensor):
            y_arr = tgt_tensor.to_tensor()
        else:
            y_arr = tgt_tensor

        if hasattr(y_arr, 'to_numpy'):
            y_arr = y_arr.to_numpy()
        elif isinstance(y_arr, torch.Tensor):
            y_arr = y_arr.detach().cpu().numpy()
        elif not isinstance(y_arr, np.ndarray):
            y_arr = np.asarray(y_arr)

        y_arr = y_arr.squeeze()
        if y_arr.ndim == 1 and len(y_arr) > 0:
            y_float = y_arr.astype(float)
            y_valid = y_float[~np.isnan(y_float)]
            total = len(y_valid)
            if total > 0:
                if is_regression:
                    if is_target_scaled:
                        return torch.zeros(shape, dtype=torch.float32)
                    mean_val = float(np.mean(y_valid))
                    return torch.full(shape, mean_val, dtype=torch.float32)
                y_clean = y_valid.astype(int)
                if num_classes > 1:
                    y_nonneg = y_clean[y_clean >= 0]
                    if len(y_nonneg) > 0:
                        counts = np.bincount(y_nonneg, minlength=num_classes)[:num_classes].astype(float)
                        probs = (counts + 1.0) / (len(y_nonneg) + num_classes)
                        log_probs = np.log(probs)
                        prior = log_probs - np.mean(log_probs)
                        return torch.tensor(prior, dtype=torch.float32)
                else:
                    pos_count = np.sum(y_clean == 1)
                    p = (pos_count + 1.0) / (total + 2.0)
                    logit = float(np.log(p / (1.0 - p)))
                    return torch.full(shape, logit, dtype=torch.float32)
    return torch.zeros(shape, dtype=torch.float32)
"""
        last_source_context = None
        capture_src_ctx = (os.environ.get('URSINA_CAPTURE_SOURCE_CONTEXT') == '1')
        rendered_op_cache = {}

        def _emit_rendered_nodes(node_ids, indent='        '):
            lines = []
            for nid in node_ids:
                if not capture_src_ctx and nid in rendered_op_cache:
                    cached = rendered_op_cache[nid]
                    if cached:
                        lines.extend(f'{indent}{sub}' for sub in cached)
                    continue
                line = render_pytorch_op(nid)
                if line:
                    sublines = [s.strip() for s in line.split('\n') if s.strip()]
                    if nid in grad_enabled_node_ids:
                        _gname = _get_var_name(nid)
                        sublines.append(f'{_gname} = {_gname} if (torch.is_tensor({_gname}) and {_gname}.requires_grad) else ({_gname}.detach().requires_grad_(True) if torch.is_tensor({_gname}) else {_gname})')
                    if not capture_src_ctx:
                        rendered_op_cache[nid] = sublines
                    lines.extend(f'{indent}{sub}' for sub in sublines)
                elif not capture_src_ctx:
                    rendered_op_cache[nid] = ()
            return lines

        code_topo_loss = _emit_rendered_nodes(loss_order, indent='        ')
        static_cache_method_lines = []
        if has_static_cache:
            code_topo_inference = ["        if _use_static_topo and getattr(self, '_has_static_cache', False):"]
            code_topo_inference.extend(_emit_rendered_nodes(shared_static_ext_ids, indent='            '))
            for b_id in static_boundary_compute_ids:
                b_name = _get_var_name(b_id)
                code_topo_inference.append(f"            {b_name} = self._sc_{b_name}")
                if bdmc_plan.enabled and b_id in bdmc_plan.needed_raw_ids:
                    code_topo_inference.append(f"            _raw_{b_name} = self._sc__raw_{b_name}")
            code_topo_inference.extend(_emit_rendered_nodes(live_dynamic_inf_nodes, indent='            '))
            if len(code_topo_inference) == 1:
                code_topo_inference.append('            pass')
            code_topo_inference.append("        else:")
            full_inf_lines = _emit_rendered_nodes(inference_order, indent='            ')
            code_topo_inference.extend(full_inf_lines if full_inf_lines else ['            pass'])

            static_cache_method_lines.append('')
            static_cache_method_lines.append(f'    def _precompute_static_cache(self, {arg_str}):')
            static_cache_method_lines.append('        _use_static_topo = True')
            static_cache_method_lines.append('        with torch.no_grad():')
            static_cache_method_lines.extend(_emit_rendered_nodes(cache_build_nodes, indent='            '))
            for b_id in static_boundary_compute_ids:
                b_name = _get_var_name(b_id)
                static_cache_method_lines.append(f"            self.register_buffer('_sc_{b_name}', {b_name}.detach().contiguous())")
                if bdmc_plan.enabled and b_id in bdmc_plan.needed_raw_ids:
                    static_cache_method_lines.append(f"            self.register_buffer('_sc__raw_{b_name}', _raw_{b_name}.detach().contiguous())")
            static_cache_method_lines.append('        self._has_static_cache = True')
        else:
            code_topo_inference = _emit_rendered_nodes(inference_order, indent='        ')
                
        final_output_name = df.id
        if final_output_name in input_map:
            final_output_name = input_map[final_output_name]
        elif hasattr(df, 'db_name') and df.db_name in input_map and (not getattr(df, 'prev_ops', None)):
            final_output_name = input_map[df.db_name]
        elif uuid_varname:
            final_output_name = df.ctx.id_to_uuid.get(df.id, df.id)
        spec_creation_code = '        pass'
        if getattr(df.ctx, 'training_spec', None):
            spec = df.ctx.training_spec
            fields = []
            if spec.optimizer:
                fields.append(f"optimizer='{spec.optimizer}'")
            if spec.optimizer_args:
                fields.append(f'optimizer_args={spec.optimizer_args}')
            if spec.lr is not None:
                fields.append(f'lr={spec.lr}')
            if spec.epochs:
                fields.append(f'epochs={spec.epochs}')
            if spec.batch_size:
                fields.append(f'batch_size={spec.batch_size}')
            if spec.criterion:
                fields.append(f"criterion='{spec.criterion}'")
            if spec.weight_decay is not None:
                fields.append(f'weight_decay={spec.weight_decay}')
            if spec.use_fabric:
                fields.append(f'use_fabric={spec.use_fabric}')
        src_lines = ['import torch', 'import torch.nn as nn', 'import torch.nn.functional as F', 'from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator', 'import ursina_torch as pp', 'import ursina_torch.autograd_ops as _ag', 'import ursina_torch.linalg_ops as _la', 'import ursina_sql.ops as _ops', 'import ursina_sql.embeddings as _emb', 'import ursina_torch.normalizers as _norm', 'import ursina_torch.defuzzification as _defuz', '', '', helper_code, '', f'class {class_name}({inheritance_str}):', '    def __init__(self, training_spec=None, init_data=None, **kwargs):', '        if init_data is None: init_data = {}', spec_creation_code, '        nn.Module.__init__(self)', '        # Initialize mixins if present', f'        for base in {class_name}.__bases__:', "            if base.__name__ != 'Module':", '                base.__init__(self, training_spec=training_spec, **kwargs)']
        src_lines.extend(init_body)
        if static_cache_method_lines:
            src_lines.extend(static_cache_method_lines)
        src_lines.extend(['', f'    def forward(self, {arg_str}):'])
        src_lines.extend(["        # FORWARD KWARGS KEYS print statement removed for TorchDynamo compatibility"])
        if hoisted_merges or hoisted_groupbys or has_static_cache:
            _arg_checks = ' and '.join(f'({a} is None)' for a in forward_args) if forward_args else 'True'
            src_lines.append(f"        _use_static_topo = {_arg_checks} and (not args) and (not kwargs)")
        if is_pointwise_graph:
            src_lines.append("        _batch_idx = kwargs.get('_batch_idx', None)")
        if has_autograd_in_inference:
            src_lines.append('        with torch.enable_grad():')
            src_lines.extend(['    ' + ln for ln in code_topo_inference])
        else:
            src_lines.extend(code_topo_inference)
        
        # Target Output Denormalization & BDMC Homomorphic Closure Hook:
        #   - Regression neural outputs exit M_norm -> M_raw via inverse target scaling T_norm^{-1}.
        #   - Pure relational query outputs (no trainable parameter ancestors, e.g.,
        #     `SELECT * FROM t WHERE (t.c - 1000) > 10000`) exit directly via M_raw (`_raw_<out>`).
        denorm_expr = final_output_name
        if is_target_scaled and not bdmc_plan.final_output_is_physical:
            target_scale_ext = valid_reg_target_ext_ids[0]
            tgt_name = df.ctx.id_to_uuid.get(target_scale_ext, target_scale_ext) if uuid_varname else target_scale_ext
            denorm_expr = f"({final_output_name} * self.sigma_{tgt_name}.squeeze() + self.mu_{tgt_name}.squeeze())"
        elif bdmc_plan.enabled and bdmc_plan.final_output_is_raw:
            denorm_expr = f"_raw_{final_output_name}"

        if loss_var_name and loss_var_name != 'None':
            src_lines.extend([f'        if not self.training: return {denorm_expr}'])
            src_lines.extend(code_topo_loss)
            src_lines.extend([f'        return {denorm_expr}, {loss_var_name}'])
        else:
            src_lines.extend([f'        return {denorm_expr}'])
            
        src_lines.extend(['', '    def _init_weights(self, module):', '        if isinstance(module, nn.Linear):', '            nn.init.xavier_normal_(module.weight)', '            if module.bias is not None:', '                nn.init.constant_(module.bias, 0)', '        elif isinstance(module, nn.Embedding):', '            nn.init.normal_(module.weight, mean=0.0, std=0.02)'])
        src = chr(10).join(src_lines)
        return src.strip()

    _PYTORCH_CLASS_CACHE = {}

    def pytorch_compile(df: DF, loss_var_name: str=None, **kwargs):
        """
        Public API for compiling an Ursina DataFrame into an executable PyTorch nn.Module class.
        
        Transpiles the SSA lineage graph of the given DataFrame into clean PyTorch code,
        executes it in a sandboxed runtime context, and returns a dynamically constructed
        PyTorch module CLASS or partial constructor with baked initial state.
        
        Debugging & Script Dumping Capabilities:
        -----------------------------------------
        1. Attached Code String:
           The generated source code string is attached to the returned class, partial,
           and model instance via the `_generated_code` attribute:
               `model._generated_code` -> str
        
        2. On-Demand Script Dump:
           The returned class/model provides a `dump_script(file_path=...)` helper:
               `model.dump_script("dump_iris_script_internal.py")`
           If `file_path` is omitted, it defaults to `dump_<class_name>_internal.py`.
        
        3. Automatic Script Dump via Argument:
           Pass `dump_path="my_script.py"` directly to this function to write the code
           immediately upon compilation:
               `ps.pytorch_compile(df, dump_path="dump_iris_script_internal.py")`
        
        4. Zero-Code Automatic Dump via Environment Variable:
           Set the environment variable `URSINA_DUMP_INTERNAL` or `URSINASQL_DUMP_INTERNAL`:
               - "1" or "true": dumps to default `dump_<class_name>_internal.py`.
               - "<path>": dumps directly to the specified file path.
           When unset, no disk I/O occurs, ensuring maximum benchmark and runtime efficiency.
        
        Args:
            df (DF): Source DataFrame containing the graph execution context.
            loss_var_name (str, optional): Target loss variable identifier for training pipelines.
            **kwargs:
                input_map (dict, optional): Mapping of SSA node IDs to external input names.
                auto_map (bool, optional): Automatically map external dataframe inputs (default: True).
                dump_path (str, optional): File path to dump the generated script for debugging.
                classtype (str, optional): Estimator type hint ('classifier', 'regressor', etc.).
        
        Returns:
            Union[Type[nn.Module], functools.partial]: Compiled PyTorch module class or partial constructor.
        """
        input_map = kwargs.get('input_map', {})
        auto_map = kwargs.get('auto_map', True)
        if not input_map and not loss_var_name and auto_map:
            # Attempt auto-map only if not doing full SQL training (which bakes everything)
            for k, v in df.ctx.hash_table.items():
                if v is None:
                    continue
                if getattr(v, 'role', '') == 'data':
                    if hasattr(v, 'db_name'):
                        input_map[k] = v.db_name
                    else:
                        input_map[k] = k
        if 'input_map' not in kwargs:
            kwargs['input_map'] = input_map
        code = pytorch_codegen(df, loss_var_name=loss_var_name, **kwargs)
        class_name = df.ctx.name
        
        if code in _PYTORCH_CLASS_CACHE:
            cls = _PYTORCH_CLASS_CACHE[code]
        else:
            exec_globals = df.ctx.exec_globals
            exec_locals = df.ctx.exec_locals
            exec_context = {**exec_globals, **exec_locals}
            import ursina_torch as pp
            exec_context['BaseEstimator'] = pp.BaseEstimator
            exec_context['BaseClassifier'] = pp.BaseClassifier
            exec_context['BaseRegressor'] = pp.BaseRegressor
            exec_context['BaseTransformer'] = pp.BaseTransformer
            exec_context['BaseClusterer'] = pp.BaseClusterer
            exec_context['BaseMetaEstimator'] = pp.BaseMetaEstimator
            exec_context['TrainingSpec'] = pp.TrainingSpec
            if getattr(df.ctx, 'training_spec', None) and df.ctx.training_spec.callback:
                exec_context['_spec_callback'] = df.ctx.training_spec.callback
            
            exec(code, exec_context)
            if class_name in exec_context:
                cls = exec_context[class_name]
                if len(_PYTORCH_CLASS_CACHE) < 512:
                    _PYTORCH_CLASS_CACHE[code] = cls
            else:
                raise ValueError(f"Compiled class '{class_name}' not found in execution scope.")

        # Attach generated source code string and on-demand dump method to class
        cls._generated_code = code

        def _dump_script_fn(self_or_path=None, file_path=None):
            """
            Dumps the internal PyTorch neural network script to disk for inspection and debugging.
            
            Works both as a class method and as an instance method:
                model.dump_script("dump_iris_script_internal.py")
                cls.dump_script("dump_iris_script_internal.py")
                
            Args:
                self_or_path: Instance/class reference when called as a method, OR destination
                              file path if called directly as a function.
                file_path: Optional explicit file path. Defaults to 'dump_<class_name>_internal.py'.
                
            Returns:
                str: Absolute or relative path to the saved script file.
                
            Note:
                Uses `io.open` for compatibility across both standard Python runtimes
                and Solidthon VirtualFileSystem sandboxes.
            """
            path = file_path or (self_or_path if isinstance(self_or_path, str) else None) or f"dump_{class_name}_internal.py"
            import io
            with io.open(path, "w", encoding="utf-8") as f:
                f.write(code)
            return path

        cls.dump_script = _dump_script_fn

        # Automatic debug dump via environment variable or kwargs:
        # Activated via kwargs['dump_path'] or environment variable URSINA_DUMP_INTERNAL.
        # When neither is provided, disk I/O is skipped to preserve benchmark performance.
        dump_target = kwargs.get("dump_path") or os.environ.get("URSINA_DUMP_INTERNAL") or os.environ.get("URSINASQL_DUMP_INTERNAL")
        if dump_target:
            try:
                target_file = dump_target if isinstance(dump_target, str) and dump_target.lower() not in ("1", "true") else f"dump_{class_name}_internal.py"
                import io
                with io.open(target_file, "w", encoding="utf-8") as f:
                    f.write(code)
            except Exception:
                pass

        exec_locals = df.ctx.exec_locals
        if exec_locals:
            sanitized_locals = exec_locals.copy()
            for k, v in exec_locals.items():
                if k in df.ctx.ops_log:
                    node = df.ctx.ops_log[k]
                    if node.params.get('optimized', False):
                        if hasattr(v, 'init_param') and v.init_param is not None:
                            if 'Tensor' in v.init_param.__class__.__name__:
                                sanitized_locals[k] = v.init_param
            partial_cls = functools.partial(cls, init_data=sanitized_locals)
            partial_cls._generated_code = code
            partial_cls.dump_script = _dump_script_fn
            return partial_cls
        return cls
finally:
    system.watchdog.stop()
    system.exit_sandbox()