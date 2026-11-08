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
        is_regression = False
        if not (classtype and 'classifier' in str(classtype).lower()):
            for node_id, ir_node in ops_log.items():
                func_lower = str(getattr(ir_node, 'func_name', '')).lower()
                if any(k in func_lower for k in ['mse_loss', 'smooth_l1_loss', 'l1_loss', 'torch.nn.functional.mse_loss', 'torch.nn.functional.l1_loss', 'torch.nn.functional.smooth_l1_loss']) or func_lower in ['mse', 'smooth_l1', 'l1']:
                    is_regression = True
                    break
        explicit_auto_scale = kwargs.get('auto_scale', None)
        should_auto_scale = is_regression if explicit_auto_scale is None else explicit_auto_scale
        use_counts = {}
        for ir in ops_log.values():
            for inp in ir.inputs:
                if isinstance(inp, str):
                    use_counts[inp] = use_counts.get(inp, 0) + 1
        use_counts[df.id] = use_counts.get(df.id, 0) + 1

        def is_inplace_safe(uid):
            if not isinstance(uid, str):
                return False
            if uid in input_map:
                return False
            if uid == df.id:
                return False
            node_ir = ops_log.get(uid)
            if not node_ir:
                return False
            count = use_counts.get(uid, 0)
            if node_ir.op_type in ['parameter', 'external_tensor', 'external_module', 'linear', 'embedding', 'monotonic_tensor']:
                return False
            return count == 1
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
                elif init_mode in ['empirical_prior', 'prior']:
                    emb_layers.append(f'        _prior_{target_name} = _compute_empirical_prior(init_data, {shape}, target_col={repr(target_col)})')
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
                    if scaling_stats and should_auto_scale:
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

        def render_pytorch_op(df_id):
            ir = ops_log.get(df_id)
            if not ir:
                return None

            def get_name(uid):
                return df.ctx.id_to_uuid.get(uid, uid) if uuid_varname else uid
            target = get_name(ir.target_id)
            mapped_ids = set(input_map.values())

            def get_rendered_input(uid):
                if not isinstance(uid, str):
                    if hasattr(uid, 'id'):
                        return get_rendered_input(uid.id)
                    r = repr(uid)
                    if r.startswith('tensor('):
                        return 'torch.' + r
                    return r
                if uid.endswith(']') and '[' in uid:
                    uid = uid[:uid.find('[')]
                if uid in mapped_ids:
                    return get_name(uid)
                # if uid in input_map:
                #     return input_map[uid]
                display_name = get_name(uid)
                node_op = df.ctx.ops_log.get(uid)
                if node_op:
                    if node_op.op_type == 'parameter':
                        return f'self.p_{display_name}'
                    if node_op.op_type == 'external_tensor':
                        return display_name
                df_obj = df.ctx.hash_table.get(uid)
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
            inputs = [get_rendered_input(i) for i in ir.inputs]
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
                input_id = ir.inputs[0]
                input_obj = df.ctx.hash_table.get(input_id)
                if input_obj and (not input_obj.prev_ops):
                    if input_ref in input_map.values():
                        return f'{comment}{target} = {input_ref}[:, {slice_str}]'
                    if input_ref.startswith('self.'):
                        return f'{comment}{target} = {input_ref}[:, {slice_str}]'
                    return f'{comment}{target} = self.{input_ref}[:, {slice_str}]'
                else:
                    return f'{comment}{target} = ({input_ref} if {input_ref}.ndim > 1 else {input_ref}.view(-1, 1))[:, {slice_str}]'
            elif ir.op_type == 'concat':
                axis = ir.params.get('axis', 0)
                if len(inputs) == 1:
                    return f'{comment}{target} = {inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1)'
                items_str = ', '.join(inputs)
                return f'{comment}_c_objs_{target} = [x if x.ndim > 1 else x.view(-1, 1) for x in [{items_str}]]\n            _max_b_{target} = max([x.shape[0] for x in _c_objs_{target}])\n            {target} = torch.cat([x.expand(_max_b_{target}, -1) for x in _c_objs_{target}], dim={axis})'
            elif ir.op_type == 'soft_filter':
                return f'{comment}{target} = {inputs[0]} * ({inputs[1]} if {inputs[1]}.ndim > 1 else {inputs[1]}.view(-1, 1))'
            elif ir.op_type == 'slice_rows':
                start = ir.params.get('start', '')
                end = ir.params.get('end', '')
                step = ir.params.get('step', '')
                step_str = f":{step}" if step else ""
                start_str = str(start) if start is not None else ""
                end_str = str(end) if end is not None else ""
                return f'{comment}{target} = {inputs[0]}[{start_str}:{end_str}{step_str}]'
            elif ir.op_type == 'filter_rows':
                return f'{comment}{target} = {inputs[0]}[{inputs[1]}.reshape(-1) > 0]'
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
                sdim = ir.params.get('softmax_dim')
                expr = f'torch.matmul({inputs[2]}, {inputs[1]})'
                if sdim is not None:
                    expr = f'torch.softmax({expr}, dim={sdim})'
                return f'{comment}{target}_f = {expr} \n            {target} = torch.cat(({inputs[0]}, {target}_f), dim=1)'
            elif ir.op_type == 'unary_op':
                kwarg_str = ', '.join([f'{k}={v}' for k, v in ir.params.items()])
                if kwarg_str:
                    kwarg_str = ', ' + kwarg_str
                func_name = ir.func_name
                if func_name in ['relu', 'sigmoid', 'tanh', 'torch.relu', 'torch.sigmoid', 'torch.tanh']:
                    if is_inplace_safe(ir.inputs[0]):
                        simple_name = func_name[6:] if func_name.startswith('torch.') else func_name
                        return f'{comment}{target} = torch.{simple_name}_({inputs[0]}{kwarg_str})'
                    return f'{comment}{target} = torch.{func_name}({inputs[0]}{kwarg_str})'
                if func_name in ['softmax', 'stable_softmax']:
                    return f'{comment}{target} = _norm.stable_softmax({inputs[0]}{kwarg_str})'
                if func_name == 'fast_softmax':
                    return f'{comment}{target} = torch.softmax({inputs[0]}{kwarg_str})'
                if func_name in ['entmax15', 'entmax']:
                    return f'{comment}from ursina_torch.normalizers import entmax15\n        {target} = entmax15({inputs[0]}{kwarg_str})'
                if func_name in ['float', 'long', 'int', 'bool', 'double']:

                    return f'{comment}{target} = {inputs[0]}.{func_name}()'
                return f'{comment}{target} = {ir.func_name}({inputs[0]}{kwarg_str})'
            elif ir.op_type == 'hard_filter':
                t = ir.params.get('threshold', 0.5)
                return f'{comment}{target}_mask = ({inputs[0]} >= {t}).float()\n            {target} = {inputs[0]} * ({target}_mask - {inputs[0]}.detach() + {inputs[0]})'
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
                    return f'{comment}_inp_{target} = {inputs[0]}.squeeze(-1) if ({inputs[0]}.ndim > 1 and {inputs[0]}.shape[-1] == 1) else {inputs[0]}\n        {target} = F.one_hot(_inp_{target}.long(){kw}).float()'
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
                actual_inputs = inputs
                if rendered_func.startswith('self.') or rendered_func.startswith('F.') or rendered_func.startswith('torch.'):
                    dummy_vals = ('None', "'None'")
                    if not rendered_func.startswith('torch.'):
                        dummy_vals = ('0', '0.0', 'None', "'None'")
                    if len(inputs) == 2 and str(inputs[1]) in dummy_vals:
                        actual_inputs = [inputs[0]]
                    elif len(inputs) == 2 and inputs[1] in dummy_vals:
                        actual_inputs = [inputs[0]]
                else:
                    rendered_func = input_map.get(rendered_func, rendered_func)
                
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
                        return '\n'.join(lines)
                    elif len(actual_inputs) == 1:
                        lines = [
                            f"{comment}# Bitwise cast to int",
                            f"_a = {actual_inputs[0]}",
                            f"_a = _a.int() if (isinstance(_a, torch.Tensor) and getattr(_a, 'is_floating_point', lambda: False)()) else int(_a) if isinstance(_a, float) else _a",
                            f"{target} = {rendered_func}(_a)",
                            f"{target} = {target}.float() if isinstance({target}, torch.Tensor) and {target}.dtype not in (torch.float32, torch.bool) else {target}"
                        ]
                        return '\n'.join(lines)
                if rendered_func in ['torch.add', 'torch.sub', 'torch.mul', 'torch.div'] and len(actual_inputs) == 2:
                    lines = [
                        f"{comment}# Broadcasting fix for binary_op",
                        f"_a, _b = {actual_inputs[0]}, {actual_inputs[1]}",
                        f"_b = _b.view(-1, 1) if (isinstance(_a, torch.Tensor) and isinstance(_b, torch.Tensor) and _a.ndim == 2 and _b.ndim == 1 and _a.shape[0] == _b.shape[0]) else _b",
                        f"_a = _a.view(-1, 1) if (isinstance(_a, torch.Tensor) and isinstance(_b, torch.Tensor) and _b.ndim == 2 and _a.ndim == 1 and _b.shape[0] == _a.shape[0]) else _a",
                        f"{target} = {rendered_func}(_a, _b)"
                    ]
                    return '\n'.join(lines)
                if rendered_func in ['torch.nn.functional.cross_entropy', 'F.cross_entropy']:
                    return f'{comment}{target} = safe_cross_entropy({args_str})'
                if rendered_func in ['torch.nn.functional.binary_cross_entropy', 'F.binary_cross_entropy']:
                    return f'{comment}{target} = safe_binary_cross_entropy({args_str})'
                if rendered_func in ['torch.nn.functional.binary_cross_entropy_with_logits', 'F.binary_cross_entropy_with_logits']:
                    return f'{comment}{target} = safe_binary_cross_entropy_with_logits({args_str})'
                if rendered_func in ['torch.nn.functional.mse_loss', 'F.mse_loss']:
                    return f'{comment}{target} = safe_mse_loss({args_str})'
                return f"{comment}{target} = {rendered_func}({args_str})"
            elif ir.op_type == 'groupby_transform':
                func_name = ir.params.get('func', 'mean')
                grouped_df = inputs[0]
                key_tensors = inputs[1:]
                keys_str = ', '.join(key_tensors)
                if isinstance(func_name, list):
                    return f'{comment}{target} = fast_groupby_transform({grouped_df}, keys=[{keys_str}], func={func_name})'
                else:
                    return f"{comment}{target} = fast_groupby_transform({grouped_df}, keys=[{keys_str}], func='{func_name}')"
            elif ir.op_type == 'merge':
                how = ir.params.get('how', 'inner')
                return f"{comment}{target} = pp.merge_tensors({inputs[0]}, {inputs[1]}, {inputs[2]}, {inputs[3]}, how='{how}')"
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
                    
                    current_expr = f"torch.where({mask_var}, {val_var}, {current_expr})"
                
                return f"{comment}{target} = {current_expr}"
            elif ir.op_type == 'if_expr':
                cond_idx = ir.params.get('cond_idx', 0)
                true_idx = ir.params.get('true_idx', 1)
                false_idx = ir.params.get('false_idx', 2)
                return f"{comment}{target} = torch.where({inputs[cond_idx]}, {inputs[true_idx]}, {inputs[false_idx]})"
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
                return f'{comment}from ursina_torch.normalizers import entmax15\n        {target} = entmax15({inputs[0]}, dim={dim})'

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
                
                scaling_stats = ir.params.get('scaling_stats')
                if scaling_stats and should_auto_scale:
                    f_idx = scaling_stats.get('float_indices', [])
                    num_cols = scaling_stats.get('num_cols', len(f_idx))
                    if len(f_idx) == num_cols:
                        return f"{comment}_raw_{target} = {raw_val}\n{target} = ((_raw_{target} - self.mu_{target}) / self.sigma_{target}) if (hasattr(self, 'mu_{target}') and hasattr(self, 'sigma_{target}')) else _raw_{target}"
                    else:
                        return f"{comment}_raw_{target} = {raw_val}\n_norm_{target} = _raw_{target}.clone()\n_norm_{target}[:, {f_idx}] = ((_raw_{target}[:, {f_idx}] - self.mu_{target}) / self.sigma_{target}) if (hasattr(self, 'mu_{target}') and hasattr(self, 'sigma_{target}')) else _raw_{target}[:, {f_idx}]\n{target} = _norm_{target}"
                else:
                    return f'{comment}{target} = {raw_val}'
            elif ir.op_type == 'parameter':
                return f'{comment}{target} = self.p_{target}'
            elif ir.op_type == 'external_module':
                arg_str = ', '.join(inputs)
                return f'{comment}{target} = self.p_{target}({arg_str})'
            elif ir.op_type == 'argsort':
                desc = ir.params.get('descending', False)
                return f'{comment}{target} = torch.argsort({inputs[0]}, dim=0, descending={desc}, stable=True).squeeze()'
            elif ir.op_type == 'take':
                return f'{comment}{target} = torch.index_select({inputs[0]}, 0, {inputs[1]})'
            elif ir.op_type == 'combine_dfs':
                if len(inputs) == 1:
                    return f'{comment}{target} = {inputs[0]} if {inputs[0]}.ndim > 1 else {inputs[0]}.view(-1, 1)'
                arg_list = ', '.join(inputs)
                return f'{comment}_tensors_{target} = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [{arg_list}]]\n            _max_size_{target} = max(x.size(0) for x in _tensors_{target})\n            _tensors_{target} = [x.expand(_max_size_{target}, -1) if x.size(0) == 1 else x for x in _tensors_{target}]\n            {target} = torch.cat(_tensors_{target}, dim=1)'
            elif ir.op_type == 'squeeze':
                dim = ir.params.get('dim')
                dim_str = f', {dim}' if dim is not None else ''
                return f'{comment}{target} = torch.squeeze({inputs[0]}{dim_str})'
            elif ir.op_type == 'head':
                n = ir.params.get('n', 5)
                return f'{comment}{target} = {inputs[0]}[:{n}]'
            elif ir.op_type == 'tail':
                n = ir.params.get('n', 5)
                return f'{comment}{target} = {inputs[0]}[-{n}:]'
            return f'# unknown op type: {ir.op_type}'
        needs_helper = any((ir.op_type == 'groupby_transform' for ir in ops_log.values()))
        if needs_helper:
            helper_code = "\ndef fast_groupby_transform(df, keys, func='mean'):\n    if not keys: return df\n    is_1d = df.ndim == 1\n    if is_1d: df = df.view(-1, 1)\n    # 1. Flatten Keys\n    flat_keys = [k.squeeze() if k.ndim > 1 else k for k in keys]\n    comp_keys = []\n    for k in flat_keys:\n        u, inv = torch.unique(k, return_inverse=True)\n        comp_keys.append(inv)\n    stacked_keys = torch.stack(comp_keys, dim=1)\n    \n    # 2. Group IDs\n    u_groups, inverse_indices = torch.unique(stacked_keys, dim=0, return_inverse=True)\n    num_groups = u_groups.shape[0]\n    out_dim = df.shape[1]\n    \n    # 3. Handle Recursive/List funcs\n    if isinstance(func, list):\n        res_list = []\n        for f in func:\n            res_list.append(fast_groupby_transform(df, keys, func=f))\n        return torch.cat(res_list, dim=1)\n\n    # 4. Aggregations\n    # Common: Counts\n    ones = torch.ones(df.shape[0], 1, device=df.device, dtype=df.dtype)\n    counts = torch.zeros(num_groups, 1, device=df.device, dtype=df.dtype)\n    counts.index_add_(0, inverse_indices, ones)\n    counts_clamped = counts.clamp(min=1.0) # Avoid div by zero\n\n    res = df\n    if func == 'count':\n        # Broadcast counts back\n        res = torch.index_select(counts, 0, inverse_indices).expand(-1, out_dim)\n\n    elif func == 'sum' or func == 'mean' or func == 'std':\n        sums = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype)\n        sums.index_add_(0, inverse_indices, df)\n        \n        if func == 'sum':\n            res = torch.index_select(sums, 0, inverse_indices)\n            \n        elif func == 'mean':\n            means = sums / counts_clamped\n            res = torch.index_select(means, 0, inverse_indices)\n            \n        elif func == 'std':\n            # E[X^2] - (E[X])^2\n            sums_sq = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype)\n            sums_sq.index_add_(0, inverse_indices, df ** 2)\n            means_sq = sums_sq / counts_clamped\n            means = sums / counts_clamped\n            var = means_sq - (means ** 2)\n            var = var.clamp(min=0.0) # Numerical stability\n            stds = torch.sqrt(var + 1e-8)\n            res = torch.index_select(stds, 0, inverse_indices)\n\n    elif func == 'min':\n        mins = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('inf'))\n        try:\n             mins.index_reduce_(0, inverse_indices, df, reduce='amin', include_self=False)\n        except:\n             mins = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('inf'))\n             idx_expand = inverse_indices.unsqueeze(1).expand(-1, out_dim)\n             mins.scatter_reduce_(0, idx_expand, df, reduce='amin', include_self=False)\n        res = torch.index_select(mins, 0, inverse_indices)\n    \n    elif func == 'max':\n        maxs = torch.zeros(num_groups, out_dim, device=df.device, dtype=df.dtype).fill_(float('-inf'))\n        try:\n             maxs.index_reduce_(0, inverse_indices, df, reduce='amax', include_self=False)\n        except:\n             idx_expand = inverse_indices.unsqueeze(1).expand(-1, out_dim)\n             maxs.scatter_reduce_(0, idx_expand, df, reduce='amax', include_self=False)\n        res = torch.index_select(maxs, 0, inverse_indices)\n\n    if is_1d: return res.squeeze(1)\n    return res\n"
        else:
            helper_code = ''

        # Always append my_vector_stack and safe loss helpers
        helper_code += """
def safe_cross_entropy(pred, target):
    if pred.ndim == 1 or (pred.ndim == 2 and pred.shape[1] == 1):
        p = pred.view(-1, 1)
        t = target.float().view(-1, 1)
        if (p >= 0.0).all() and (p <= 1.0).all():
            return F.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t)
        else:
            return F.binary_cross_entropy_with_logits(p, t)
    t = target.long()
    if t.ndim > 1:
        t = t.squeeze(1)
    return _norm.stable_cross_entropy(pred, t)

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
    t = target.float().view_as(p) if (isinstance(target, torch.Tensor) and target.dtype != torch.float32) else target.view_as(p)
    return F.mse_loss(p, t)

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

def _compute_empirical_prior(init_data, shape, target_col=None):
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
            y_clean = y_arr[~np.isnan(y_arr)].astype(int)
            total = len(y_clean)
            if total > 0:
                if num_classes > 1:
                    counts = np.bincount(y_clean, minlength=num_classes)[:num_classes].astype(float)
                    probs = (counts + 1.0) / (total + num_classes)
                    log_probs = np.log(probs)
                    prior = log_probs - np.mean(log_probs)
                    return torch.tensor(prior, dtype=torch.float32)
                else:
                    pos_count = np.sum(y_clean == 1)
                    p = (pos_count + 1.0) / (total + 2.0)
                    logit = np.log(p / (1.0 - p))
                    return torch.tensor([logit], dtype=torch.float32)
    return torch.zeros(shape, dtype=torch.float32)
"""
        last_source_context = None
        code_topo_inference = []
        code_topo_loss = []
        code_topo = code_topo_inference
        visited_topo = set()

        def traverse_render(df_id):
            if df_id in visited_topo:
                return
            ir = ops_log.get(df_id)
            if ir:
                for prev in ir.inputs:
                    prev_id = prev.id if hasattr(prev, 'id') else prev
                    if isinstance(prev_id, str) and (prev_id in ops_log or prev_id in input_map):
                        traverse_render(prev_id)
                line = render_pytorch_op(df_id)
                if line:
                    for subline in line.split('\n'):
                        clean_line = subline.strip()
                        if clean_line:
                            code_topo.append(f'        {clean_line}')
            visited_topo.add(df_id)
        traverse_render(df.id)
        if loss_var_name and loss_var_name != 'None':
            code_topo = code_topo_loss
            if loss_var_name in ops_log:
                traverse_render(loss_var_name)
                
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
        src_lines = ['import torch', 'import torch.nn as nn', 'import torch.nn.functional as F', 'from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator', 'import ursina_torch as pp', 'import ursina_sql.ops as _ops', 'import ursina_sql.embeddings as _emb', 'import ursina_torch.normalizers as _norm', 'import ursina_torch.defuzzification as _defuz', '', '', helper_code, '', f'class {class_name}({inheritance_str}):', '    def __init__(self, training_spec=None, init_data=None, **kwargs):', '        if init_data is None: init_data = {}', spec_creation_code, '        nn.Module.__init__(self)', '        # Initialize mixins if present', f'        for base in {class_name}.__bases__:', "            if base.__name__ != 'Module':", '                base.__init__(self, training_spec=training_spec, **kwargs)']
        src_lines.extend(init_body)
        src_lines.extend(['', f'    def forward(self, {arg_str}):'])
        src_lines.extend(["        # FORWARD KWARGS KEYS print statement removed for TorchDynamo compatibility"])
        src_lines.extend(code_topo_inference)
        
        # Target Output Denormalization Hook
        denorm_expr = final_output_name
        if should_auto_scale:
            for node_id, ir_node in ops_log.items():
                func_lower = str(getattr(ir_node, 'func_name', '')).lower()
                if any(k in func_lower for k in ['mse_loss', 'smooth_l1_loss', 'l1_loss', 'torch.nn.functional.mse_loss', 'torch.nn.functional.l1_loss', 'torch.nn.functional.smooth_l1_loss']) or func_lower in ['mse', 'smooth_l1', 'l1']:
                    def find_external_with_scaling(n_id):
                        curr = ops_log.get(n_id)
                        if not curr: return None
                        if curr.op_type == 'external_tensor' and curr.params.get('scaling_stats'):
                            return n_id
                        for inp in curr.inputs:
                            inp_id = inp.id if hasattr(inp, 'id') else inp
                            found = find_external_with_scaling(inp_id)
                            if found: return found
                        return None
                    
                    if len(ir_node.inputs) > 1:
                        target_in = ir_node.inputs[1]
                        target_in_id = target_in.id if hasattr(target_in, 'id') else target_in
                        target_scale_ext = find_external_with_scaling(target_in_id)
                        if target_scale_ext:
                            tgt_name = df.ctx.id_to_uuid.get(target_scale_ext, target_scale_ext) if uuid_varname else target_scale_ext
                            denorm_expr = f"({final_output_name} * self.sigma_{tgt_name} + self.mu_{tgt_name})"
                            break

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