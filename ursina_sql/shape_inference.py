import sqlglot
from sqlglot import exp
from .ursinasqlv2 import UrsinaSQL, ParameterDecl, WithParameters, Matmul, SoftIf, SoftCase, SoftJoin, DotJoin
from .auto_shape import (
    DimVar,
    DimUnifier,
    is_auto_dim_expr,
    unify_broadcast_dims,
    finalize_auto_shapes,
    _is_concrete_int,
)

class UrsinasCompilerError(Exception):
    def __init__(self, message: str, query: str = None, line: int = None, col: int = None, end_col: int = None):
        self.raw_message = message
        self.query = query
        self.line = line
        self.col = col
        self.end_col = end_col
        super().__init__(self.format_error())
        
    def format_error(self):
        if not self.query or not self.line:
            return f"Compiler Error: {self.raw_message}"
            
        lines = self.query.split('\n')
        target_line = "<line not found>"
        
        # 1-indexed lines
        if 1 <= self.line <= len(lines):
            target_line = lines[self.line - 1]
            
        start_col = self.col or 1
        # SQLGlot meta['end'] is global index, so we can't use it directly as end_col
        # We just draw a fixed number of carets (e.g. 6 for matmul)
        end_col = start_col + 5
        
        carets = " " * (start_col - 1) + "^" * (end_col - start_col + 1)
        
        # ANSI Colors
        RED = "\033[1;31m"
        BLUE = "\033[1;34m"
        YELLOW = "\033[1;33m"
        GRAY = "\033[1;30m"
        RESET = "\033[0m"

        return f"""
{RED}========================================{RESET}
{RED}URSINASQL COMPILER ERROR{RESET}
{RED}========================================{RESET}
Phase: {BLUE}IR Lowering / Static Inference{RESET}
Error Type: {YELLOW}{self.raw_message}{RESET}

  {GRAY}--> query:{self.line}:{start_col}{RESET}
   {GRAY}|{RESET}
{self.line:2d} {GRAY}|{RESET} {target_line}
   {GRAY}|{RESET} {RED}{carets}{RESET} {self.raw_message}
   {GRAY}|{RESET}
{RED}========================================{RESET}
"""

def get_node_span(node):
    if hasattr(node, 'meta') and node.meta and 'line' in node.meta:
        return node.meta.get('line'), node.meta.get('col'), node.meta.get('end', node.meta.get('col'))
    for k, v in node.args.items():
        if v:
            if isinstance(v, list):
                for child in v:
                    if hasattr(child, 'meta'):
                        l, s, e = get_node_span(child)
                        if l: return l, s, e
            elif hasattr(v, 'meta'):
                l, s, e = get_node_span(v)
                if l: return l, s, e
    return None, None, None

class SemanticResolutionVisitor:
    def __init__(self, context: dict, query_str: str):
        self.context = context
        self.query_str = query_str
        self.allowed_functions = {
            'relu', 'sigmoid', 'tanh', 'softmax', 'matmul', 
            'sum', 'avg', 'mean', 'max', 'min',
            'fuzzy_and', 'fuzzy_or', 'fuzzy_not', 'fuzzy_implies',
            'regr_sxx', 'regr_syy', 'regr_sxy', 'regr_slope', 
            'regr_intercept', 'regr_r2', 'regr_count', 'regr_avgx', 'regr_avgy',
            'corr', 'covar_pop', 'covar_samp', 'quantile', 'approx_quantile', 'normalize',
            'percentile', 'percentile_cont', 'percentile_disc', 'percentile_approx', 'median',
            'stdev', 'stddev', 'std', 'var',
            'cast', 'coalesce', 'if', 'concat', 'abs', 'round', 'floor', 'ceil',
            'tensor', 'embedof', 'intdictof',
            'scale_val', 'scale_spread', 'unscale_val', 'unscale_spread',
            'check_domain', 'domain_loss', 'fol_domain_hinge', 'fol_assert_domain', 'fol_filter_domain',
            'fol_tuple_in', 'fol_isin', 'fol_if', 'fol_not_true', 'fol_not_false',
            'fol_not_true_3vl', 'fol_not_false_3vl', 'fol_exists_cmp', 'fol_non_empty',
            'fol_quant_pairs', 'fol_quant_agg', 'fol_quant_global', 'fol_const_mask', 'fol_remap_str_codes',
        }
        # Add any custom functions registered in the full_context (executor)
        for k in self.context.keys():
            if callable(self.context[k]):
                self.allowed_functions.add(k.lower())
                
        # Add PyTorch natively transpiled symbolic functions
        _SYMBOLIC_FUNCS = {
            'CROSS_ENTROPY', 'SPARSE_CROSS_ENTROPY', 'ONE_HOT', 'ONEHOT', 'BCE_WITH_LOGITS_LOSS', 'BCE_LOSS', 'MSE_LOSS', 'RELU', 'SIGMOID', 'TANH',
            'SOFTMAX', 'ENTMAX', 'ENTMAX15', 'ENTMAX_ELASTIC', 'ELASTIC_ENTMAX',
            'SOFT_IF', 'SOFT_CASE', 'SOFT_MIN', 'SOFT_MAX', 'MATMUL', 'MEAN', 'SIMILARITY', 'COSINE_SIMILARITY',
            'L1NORM', 'L2NORM', 'MINMAXNORM', 'LXNORM', 'WTAVER',
            'XAVIER', 'KAIMING', 'ZEROS', 'ONES', 'RANDN',
            'LINEAR', 'CONV2D', 'MAXPOOL2D', 'DROPOUT', 'BATCHNORM1D', 'BATCHNORM2D',
            'MODULE', 'TENSOR', 'PARAMETER', 'MONOTONIC', 'MONOTONICTENSOR', 'MONOTONIC_TENSOR',
            'GAUSSMF', 'TRIMF', 'GBELL', 'TRAPMF',
            'MSE', 'MEAN_SQUARED_ERROR', 'BCE', 'BINARY_CROSS_ENTROPY', 'BINARY_CROSS_ENTROPY_WITH_LOGITS', 'FEATURES',
            'STOP_GRAD', 'GRAD_REVERSE', 'GRAD',
            'PINV', 'SOLVE', 'CHOLESKY', 'EIGH', 'EIGH_VALS', 'EIGH_VECS',
            'LOGDET', 'DET', 'TRANSPOSE', 'TRACE', 'DIAG', 'EYE',
        }
        for k in _SYMBOLIC_FUNCS:
            self.allowed_functions.add(k.lower())
            
        # Add user-registered and built-in compiler plugins
        from ursina_sql import ops
        for k in ops.list_ops():
            self.allowed_functions.add(k.lower())

    def validate(self, ast_root: exp.Expression):
        self.walk(ast_root)

    def walk(self, node: exp.Expression):
        if not node:
            return

        # Check function calls
        if isinstance(node, exp.Anonymous):
            func_name = node.this.lower()
            
            # Allow explicit torch calls
            is_valid_prefix = func_name.startswith('torch.')
            
            # Allow parameterized macro calls if it's a child of a `p.` Dot node
            if not is_valid_prefix and node.parent and isinstance(node.parent, exp.Dot):
                parent_name = str(node.parent.this).lower()
                if parent_name == 'p':
                    is_valid_prefix = True

            if not is_valid_prefix and func_name not in self.allowed_functions:
                l, s, e = get_node_span(node)
                raise UrsinasCompilerError(
                    f"Cannot find function `{func_name}` in this scope.",
                    self.query_str, l, s, e
                )

        # Check table names
        if isinstance(node, exp.Table):
            table_name = node.this.this if hasattr(node.this, 'this') else str(node.this)
            # In real system, we might track CTEs in this visitor too.
            # For simplicity, we just assume if it's a table, we could validate it.
            # (Skipping strict table validation here to avoid false positives with CTEs)
            
        for k, v in node.args.items():
            if isinstance(v, list):
                for child in v:
                    if isinstance(child, exp.Expression):
                        self.walk(child)
            elif isinstance(v, exp.Expression):
                self.walk(v)

class ShapeInferenceVisitor:
    def __init__(self, context: dict, query_str: str):
        self.context = context
        self.query_str = query_str
        self.env = {}
        self.table_aliases = {}
        self._in_group_by = False
        self.unifier = DimUnifier()
        self._param_raw_shapes = {}
        self.resolved_param_shapes = {}
        self._current_tables = []
        self._base_table_cols = {}
        
    def infer(self, ast_root: exp.Expression):
        # 1. Seed environment with parameters (preserving WithParameters namespace)
        registered_decls = set()
        for wp in ast_root.find_all(WithParameters):
            wp_alias = wp.this.name if wp.this else "p"
            for param in wp.expressions:
                if isinstance(param, ParameterDecl):
                    registered_decls.add(id(param))
                    self._seed_parameter_decl(param, wp_alias)

        for param in ast_root.find_all(ParameterDecl):
            if id(param) not in registered_decls:
                self._seed_parameter_decl(param, "p")
                
        # 2. Seed environment with tables
        for name, val in self.context.items():
            if hasattr(val, 'shape'):
                self.env[name] = tuple(val.shape)
            elif hasattr(val, 'columns'):
                self.env[name] = (None, len(val.columns))
            if hasattr(val, 'columns'):
                self._base_table_cols[name] = {str(c) for c in val.columns}
            elif hasattr(val, 'cols'):
                self._base_table_cols[name] = {str(c) for c in val.cols}

        # 2b. Map table aliases from FROM/JOIN clauses
        for table in ast_root.find_all(exp.Table):
            tbl_name = table.this.name if hasattr(table.this, 'name') else str(table.this)
            alias = table.alias
            if alias:
                self.table_aliases[alias] = tbl_name
                if tbl_name in self.env:
                    self.env[alias] = self.env[tbl_name]

        # 3. Walk execution DAG
        self.walk(ast_root)

        # 4. Finalize and validate all `auto` dimensions
        self.resolved_param_shapes = finalize_auto_shapes(
            self.unifier, self._param_raw_shapes, self.query_str
        )
        for (ns, pname), concrete_shape in self.resolved_param_shapes.items():
            self.env[f"{ns}.{pname}"] = concrete_shape
            self.env[pname] = concrete_shape

    def _seed_parameter_decl(self, param: ParameterDecl, p_ns: str):
        shape = []
        if hasattr(param.this, 'expressions'):
            for dim in param.this.expressions:
                if isinstance(dim, exp.EQ):
                    continue
                if isinstance(dim, exp.Literal) and dim.is_number:
                    shape.append(int(dim.this))
                elif is_auto_dim_expr(dim):
                    shape.append(DimVar(p_ns, param.alias, axis=len(shape), decl_node=param))
        if shape:
            shape_t = tuple(shape)
            self._param_raw_shapes[(p_ns, param.alias)] = shape_t
            self.env[f"{p_ns}.{param.alias}"] = shape_t
            self.env[param.alias] = shape_t
        
    def resolve_shape(self, node: exp.Expression):
        if not node:
            return None
            
        # Identifier lookups (Variables, tables)
        if isinstance(node, exp.Identifier):
            return self.unifier.resolve_shape(self.env.get(node.this))
            
        if isinstance(node, exp.Column):
            # Check for star wildcard like x.*
            if node.name == "*" or isinstance(getattr(node, 'this', None), exp.Star):
                if node.table:
                    tbl = self.table_aliases.get(node.table, node.table)
                    return self.unifier.resolve_shape(self.env.get(tbl, self.env.get("df_features")))
                if len(self._current_tables) == 1 and self._current_tables[0] in self.env:
                    return self.unifier.resolve_shape(self.env[self._current_tables[0]])
                return self.unifier.resolve_shape(self.env.get("df_features"))

            col_name = node.this.this if hasattr(node.this, 'this') else str(node.this)
            if node.table:
                candidates = [f"{node.table}.{col_name}"]
                if node.table in self.table_aliases:
                    candidates.append(f"{self.table_aliases[node.table]}.{col_name}")
                for cand in candidates:
                    if cand in self.env:
                        return self.unifier.resolve_shape(self.env[cand])
                resolved_tbl = self.table_aliases.get(node.table, node.table)
                if col_name in self._base_table_cols.get(resolved_tbl, ()):
                    return (None, 1)
                if col_name in self.env:
                    return self.unifier.resolve_shape(self.env[col_name])
                return None

            for tbl in self._current_tables:
                scoped_key = f"{tbl}.{col_name}"
                if scoped_key in self.env:
                    return self.unifier.resolve_shape(self.env[scoped_key])
                if col_name in self._base_table_cols.get(tbl, ()):
                    return (None, 1)

            if col_name in self.env:
                return self.unifier.resolve_shape(self.env[col_name])
            return None # Unknown
            
        # Matmul (Custom class or Anonymous)
        is_matmul = False
        a_node, b_node = None, None
        
        if isinstance(node, Matmul):
            is_matmul = True
            a_node, b_node = node.this, node.expression
        elif isinstance(node, exp.Anonymous) and node.this.lower() == 'matmul':
            is_matmul = True
            if len(node.expressions) >= 2:
                a_node, b_node = node.expressions[0], node.expressions[1]
                
        if is_matmul:
            a_shape = self.unifier.resolve_shape(self.resolve_shape(a_node))
            b_shape = self.unifier.resolve_shape(self.resolve_shape(b_node))

            if (a_shape is None or a_shape[-1] is None) and b_shape is not None and len(b_shape) > 1:
                a_rows = self.unifier.resolve(a_shape[0]) if (a_shape is not None and len(a_shape) >= 2) else None
                return (a_rows, self.unifier.resolve(b_shape[-1]))

            if a_shape and b_shape:
                if len(a_shape) >= 1 and len(b_shape) >= 1:
                    a_inner = a_shape[-1]
                    b_inner = b_shape[-2] if len(b_shape) > 1 else b_shape[0]

                    if _is_concrete_int(a_inner) and _is_concrete_int(b_inner):
                        if a_inner != b_inner:
                            l, s, e = get_node_span(node)
                            a_shape_str = f"(*, {a_inner})" if len(a_shape) == 1 else str(a_shape)
                            b_shape_str = f"({b_inner}, *)" if len(b_shape) == 1 else str(b_shape)
                            raise UrsinasCompilerError(
                                f"Inner dimensions must match ({a_inner} != {b_inner}). Left: {a_shape_str}, Right: {b_shape_str}",
                                self.query_str, l, s, e
                            )
                    elif (isinstance(a_inner, DimVar) or isinstance(b_inner, DimVar)) and a_inner is not None and b_inner is not None:
                        self.unifier.unify(
                            a_inner,
                            b_inner,
                            node=node,
                            query_str=self.query_str,
                            context_label="Inner dimensions",
                        )

                    # Compute output shape
                    out_shape = list(a_shape[:-1])
                    if len(b_shape) > 1:
                        out_shape.append(self.unifier.resolve(b_shape[-1]))
                    return tuple(self.unifier.resolve(d) for d in out_shape)
            return None
            
        # Broadcast-aware elementwise binary ops
        _ELEMENTWISE_BINARY_NODES = (
            exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Mod, exp.Pow,
            exp.LT, exp.LTE, exp.GT, exp.GTE, exp.EQ, exp.NEQ, exp.And, exp.Or,
        )
        if isinstance(node, (SoftIf, exp.If)):
            cond_sh = self.resolve_shape(node.this)
            t_sh = self.resolve_shape(node.args.get("true"))
            f_sh = self.resolve_shape(node.args.get("false"))
            out_sh = t_sh if f_sh is None else (f_sh if t_sh is None else self._resolve_broadcast_shape(node, t_sh, f_sh))
            if out_sh is None and cond_sh is not None:
                return (cond_sh[0], 1) if len(cond_sh) >= 1 else cond_sh
            return out_sh

        if isinstance(node, (SoftCase, exp.Case)):
            for w in node.args.get("ifs") or []:
                self.resolve_shape(w.this)
            out_sh = None
            branches = [w.args.get("true") for w in (node.args.get("ifs") or [])]
            if node.args.get("default") is not None:
                branches.append(node.args.get("default"))
            for b in branches:
                b_sh = self.resolve_shape(b)
                if b_sh is not None:
                    out_sh = b_sh if out_sh is None else self._resolve_broadcast_shape(node, out_sh, b_sh)
            return out_sh

        if isinstance(node, _ELEMENTWISE_BINARY_NODES):
            a_shape = self.resolve_shape(node.this)
            b_shape = self.resolve_shape(node.expression)
            return self._resolve_broadcast_shape(node, a_shape, b_shape)

        # Parentheses & unary sign/math ops preserve shape
        _UNARY_SHAPE_PRESERVING = tuple(
            cls for cls in (
                exp.Paren, exp.Neg, exp.Not, exp.Abs, exp.Exp, exp.Ln, exp.Sqrt, exp.Floor, exp.Ceil,
                getattr(exp, "Tanh", None), getattr(exp, "Sign", None), getattr(exp, "Round", None),
                getattr(exp, "Sin", None), getattr(exp, "Cos", None), getattr(exp, "Tan", None),
                getattr(exp, "Sinh", None), getattr(exp, "Cosh", None),
            ) if cls is not None
        )
        if isinstance(node, _UNARY_SHAPE_PRESERVING):
            return self.resolve_shape(node.this)

        if isinstance(node, exp.Log):
            return self.resolve_shape(node.expression or node.this)

        if isinstance(node, exp.Count):
            return (None, 1)

        if type(node).__name__ in ("FuzzyIS", "FuzzyIsNot", "Similar", "Around", "WithPattern", "NotTrue", "NotFalse"):
            return self.resolve_shape(node.this) or (None, 1)

        # Array (List of features) e.g. [x.sl, x.sw, x.pl, x.pw] or [m.ind1, mp.pooled_msg]
        if isinstance(node, exp.Array):
            total_dim = 0
            for e in node.expressions:
                e_shape = self.unifier.resolve_shape(self.resolve_shape(e))
                if e_shape and len(e_shape) >= 2 and e_shape[-1] is not None:
                    if isinstance(e_shape[-1], DimVar):
                        return None
                    total_dim += e_shape[-1]
                elif e_shape and len(e_shape) == 1 and e_shape[0] is not None and not isinstance(e, (exp.Column, exp.Cast)):
                    if isinstance(e_shape[0], DimVar):
                        return None
                    total_dim += e_shape[0]
                else:
                    total_dim += 1
            return (None, total_dim)

        # Elementwise/reduction aggregations: grouped or windowed aggregations preserve feature width;
        # ungrouped scalar reductions (e.g., mean(p.w * p.w) in loss_calc) reduce all elements to (1,).
        _quantile_nodes = (exp.Quantile, exp.ApproxQuantile, exp.PercentileCont, exp.PercentileDisc)
        if hasattr(exp, 'Median'):
            _quantile_nodes = _quantile_nodes + (exp.Median,)
        if isinstance(node, (exp.Avg, exp.Sum)):
            inner_shape = self.resolve_shape(node.this)
            if not self._in_group_by and not isinstance(node.parent, exp.Window):
                return (1,)
            return inner_shape
        if isinstance(node, (exp.Min, exp.Max, exp.Cast, exp.Stddev, exp.StddevPop, exp.StddevSamp, exp.Variance, exp.VariancePop) + _quantile_nodes):
            return self.resolve_shape(node.this)
            
        # Functions: Relu, Sigmoid, etc preserve shape; features returns table shape; loss functions return (1,)
        if isinstance(node, exp.Anonymous):
            fn_l = node.this.lower()
            if fn_l == 'fol_assert_domain':
                return self.resolve_shape(node.expressions[0]) if node.expressions else None
            if fn_l == 'fol_filter_domain':
                sh = self.resolve_shape(node.expressions[0]) if node.expressions else None
                if sh and len(sh) >= 2:
                    return (None, sh[1])
                return sh
            if fn_l == 'fol_domain_hinge':
                return (1,)
            if fn_l == 'fol_tuple_in':
                for arg_n in (node.expressions[1:] if len(node.expressions) > 1 else []):
                    sh = self.resolve_shape(arg_n)
                    if sh and len(sh) >= 1 and sh[0] not in (None, 1):
                        return (sh[0], 1)
                return (None, 1)
            if fn_l == 'fol_exists_cmp':
                for arg_n in (node.expressions[2:] if len(node.expressions) > 2 else []):
                    sh = self.resolve_shape(arg_n)
                    if sh and len(sh) >= 1 and sh[0] not in (None, 1):
                        return (sh[0], 1)
                return (None, 1)
            if fn_l == 'fol_non_empty':
                return (1,)
            if fn_l == 'fol_quant_pairs':
                return (None, None)
            if fn_l in ('fol_quant_agg', 'fol_quant_global'):
                sh = self.resolve_shape(node.expressions[0]) if node.expressions else None
                return (sh[0], 1) if (sh and len(sh) >= 1) else (None, 1)
            if fn_l == 'fol_const_mask':
                sh = self.resolve_shape(node.expressions[0]) if node.expressions else None
                return (sh[0], 1) if (sh and len(sh) >= 1) else (None, 1)
            if fn_l == 'fol_isin':
                sh = self.resolve_shape(node.expressions[0]) if node.expressions else None
                return (sh[0], 1) if (sh and len(sh) >= 1) else (None, 1)
            if fn_l in ('mean', 'avg', 'sum') and len(node.expressions) == 1:
                inner_shape = self.resolve_shape(node.expressions[0])
                if not self._in_group_by and not isinstance(node.parent, exp.Window):
                    return (1,)
                return inner_shape
            if fn_l in (
                'relu', 'sigmoid', 'tanh', 'softmax', 'mean', 'avg', 'sum', 'min', 'max',
                'percentile', 'percentile_cont', 'percentile_disc', 'percentile_approx',
                'quantile', 'approx_quantile', 'median', 'stdev', 'stddev', 'std', 'var',
                'exp', 'log', 'sqrt', 'abs', 'randn_like', 'dropout',
                'entmax', 'entmax15', 'entmax_elastic', 'elastic_entmax',
                'soft_min', 'soft_max', 'l1norm', 'l2norm', 'minmaxnorm', 'lxnorm',
            ):
                return self.resolve_shape(node.expressions[0]) if node.expressions else None
            elif fn_l == 'wtaver':
                if len(node.expressions) >= 2:
                    w_sh = self.resolve_shape(node.expressions[0])
                    f_sh = self.resolve_shape(node.expressions[1])
                    if w_sh and len(w_sh) >= 2:
                        return (w_sh[0], 1)
                    if f_sh and len(f_sh) >= 2:
                        return (f_sh[0], 1)
                    return (1,)
                return None
            elif fn_l in ('one_hot', 'onehot'):
                if len(node.expressions) >= 2 and isinstance(node.expressions[1], exp.Literal) and node.expressions[1].is_number:
                    raw_nc = node.expressions[1].this
                    try:
                        return (None, int(raw_nc))
                    except ValueError:
                        val = float(raw_nc)
                        if val.is_integer() and val > 0:
                            return (None, int(val))
                return None
            elif fn_l == 'features':
                if node.expressions:
                    arg = node.expressions[0]
                    arg_name = str(arg.this if hasattr(arg, 'this') else arg)
                    if arg_name in self.env:
                        return self.unifier.resolve_shape(self.env[arg_name])
                    if arg_name in self.table_aliases:
                        resolved_tbl = self.table_aliases[arg_name]
                        if resolved_tbl in self.env:
                            return self.unifier.resolve_shape(self.env[resolved_tbl])
                return self.unifier.resolve_shape(self.env.get('df_features'))
            elif fn_l in ('scale_val', 'scale_spread', 'unscale_val', 'unscale_spread'):
                if len(node.expressions) != 2:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"{fn_l.upper()}(col, value) requires exactly 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                self.resolve_shape(node.expressions[0])
                val_shape = self.resolve_shape(node.expressions[1])
                return val_shape if val_shape is not None else (1,)
            elif fn_l == 'stop_grad':
                if len(node.expressions) != 1:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"STOP_GRAD(x) requires 1 argument, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                return self.resolve_shape(node.expressions[0])
            elif fn_l == 'grad_reverse':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"GRAD_REVERSE(x[, alpha]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                return self.resolve_shape(node.expressions[0])
            elif fn_l == 'grad':
                if len(node.expressions) != 2:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"GRAD(y, x) requires 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                self.resolve_shape(node.expressions[0])
                return self.resolve_shape(node.expressions[1])
            elif fn_l == 'pinv':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"PINV(A[, rcond]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if len(node.expressions) == 2:
                    self.resolve_shape(node.expressions[1])
                if a_sh is None:
                    return None
                if len(a_sh) == 1:
                    return (1, a_sh[0])
                return (self.unifier.resolve(a_sh[-1]), self.unifier.resolve(a_sh[-2]))
            elif fn_l == 'transpose':
                if len(node.expressions) != 1:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"TRANSPOSE(A) requires 1 argument, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if a_sh is None:
                    return None
                if len(a_sh) == 1:
                    return (1, a_sh[0])
                return (self.unifier.resolve(a_sh[-1]), self.unifier.resolve(a_sh[-2]))
            elif fn_l == 'solve':
                if len(node.expressions) not in (2, 3):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"SOLVE(A, B[, jitter]) requires 2 or 3 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                b_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[1]))
                if len(node.expressions) == 3:
                    self.resolve_shape(node.expressions[2])
                if a_sh and len(a_sh) >= 2 and a_sh[-2] is not None and a_sh[-1] is not None:
                    if _is_concrete_int(a_sh[-2]) and _is_concrete_int(a_sh[-1]):
                        if a_sh[-2] != a_sh[-1]:
                            l, s, e = get_node_span(node)
                            raise UrsinasCompilerError(
                                f"SOLVE(A, B) requires square matrix A, got {a_sh}.",
                                self.query_str, l, s, e,
                            )
                    elif isinstance(a_sh[-2], DimVar) or isinstance(a_sh[-1], DimVar):
                        self.unifier.unify(
                            a_sh[-2], a_sh[-1],
                            node=node, query_str=self.query_str,
                            context_label="SOLVE square matrix dimensions",
                        )
                a_n = a_sh[-1] if (a_sh and len(a_sh) >= 2 and a_sh[-1] is not None) else (a_sh[0] if (a_sh and len(a_sh) >= 1) else None)
                b_r = b_sh[0] if (b_sh and len(b_sh) >= 1) else None
                if a_n is not None and b_r is not None:
                    if _is_concrete_int(a_n) and _is_concrete_int(b_r):
                        if a_n != b_r:
                            l, s, e = get_node_span(node)
                            raise UrsinasCompilerError(
                                f"SOLVE(A, B) dimension mismatch: A is {a_sh}, B is {b_sh}.",
                                self.query_str, l, s, e,
                            )
                    elif isinstance(a_n, DimVar) or isinstance(b_r, DimVar):
                        self.unifier.unify(
                            a_n, b_r,
                            node=node, query_str=self.query_str,
                            context_label="SOLVE RHS rows",
                        )
                out_r = self.unifier.resolve(a_n if a_n is not None else b_r)
                out_c = self.unifier.resolve(b_sh[-1]) if (b_sh is not None and len(b_sh) >= 2) else 1
                return (out_r, out_c)
            elif fn_l == 'cholesky':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"CHOLESKY(A[, jitter]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if len(node.expressions) == 2:
                    self.resolve_shape(node.expressions[1])
                if a_sh and len(a_sh) >= 2 and a_sh[-2] is not None and a_sh[-1] is not None:
                    if _is_concrete_int(a_sh[-2]) and _is_concrete_int(a_sh[-1]):
                        if a_sh[-2] != a_sh[-1]:
                            l, s, e = get_node_span(node)
                            raise UrsinasCompilerError(
                                f"CHOLESKY(A) requires square matrix A, got {a_sh}.",
                                self.query_str, l, s, e,
                            )
                    elif isinstance(a_sh[-2], DimVar) or isinstance(a_sh[-1], DimVar):
                        self.unifier.unify(
                            a_sh[-2], a_sh[-1],
                            node=node, query_str=self.query_str,
                            context_label="CHOLESKY square matrix dimensions",
                        )
                return self.unifier.resolve_shape(a_sh)
            elif fn_l == 'eigh':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"EIGH(A[, jitter]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if len(node.expressions) == 2:
                    self.resolve_shape(node.expressions[1])
                if a_sh is None:
                    return None
                n_dim = a_sh[-1] if (len(a_sh) >= 2 and a_sh[-1] is not None) else a_sh[0]
                if _is_concrete_int(n_dim):
                    return (int(n_dim), int(n_dim) + 1)
                return (self.unifier.resolve(a_sh[0]), None)
            elif fn_l == 'eigh_vals':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"EIGH_VALS(A[, jitter]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if len(node.expressions) == 2:
                    self.resolve_shape(node.expressions[1])
                if a_sh is None:
                    return (None, 1)
                n_dim = a_sh[0] if a_sh[0] is not None else (a_sh[-1] if len(a_sh) >= 2 else None)
                return (self.unifier.resolve(n_dim), 1)
            elif fn_l == 'eigh_vecs':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"EIGH_VECS(A[, jitter]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if len(node.expressions) == 2:
                    self.resolve_shape(node.expressions[1])
                return a_sh
            elif fn_l == 'logdet':
                if len(node.expressions) not in (1, 2):
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"LOGDET(A[, jitter]) requires 1 or 2 arguments, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                for e_arg in node.expressions:
                    self.resolve_shape(e_arg)
                return (1,)
            elif fn_l in ('det', 'trace'):
                if len(node.expressions) != 1:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"{fn_l.upper()}(A) requires 1 argument, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                self.resolve_shape(node.expressions[0])
                return (1,)
            elif fn_l == 'diag':
                if len(node.expressions) != 1:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"DIAG(A) requires 1 argument, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                a_sh = self.unifier.resolve_shape(self.resolve_shape(node.expressions[0]))
                if a_sh is None:
                    return None
                r = a_sh[0] if len(a_sh) >= 1 else None
                c = a_sh[1] if len(a_sh) >= 2 else 1
                if _is_concrete_int(r) and _is_concrete_int(c):
                    if int(r) > 1 and int(c) > 1:
                        return (min(int(r), int(c)), 1)
                    n = int(r) if int(c) == 1 else int(c)
                    return (n, n)
                if r is None and _is_concrete_int(c) and int(c) > 1:
                    return (int(c), 1)
                return None
            elif fn_l == 'eye':
                if len(node.expressions) != 1:
                    l, s, e = get_node_span(node)
                    raise UrsinasCompilerError(
                        f"EYE(n) requires 1 argument, got {len(node.expressions)}.",
                        self.query_str, l, s, e,
                    )
                arg = node.expressions[0]
                if isinstance(arg, exp.Literal) and arg.is_number:
                    try:
                        val = float(arg.this)
                    except (TypeError, ValueError):
                        val = -1.0
                    if not val.is_integer() or int(val) < 1:
                        l, s, e = get_node_span(node)
                        raise UrsinasCompilerError(
                            f"EYE(n) expects a positive integer >= 1, got {arg.this}.",
                            self.query_str, l, s, e,
                        )
                    n = int(val)
                    return (n, n)
                return None
            elif fn_l in ('mse', 'mse_loss', 'mean_squared_error', 'cross_entropy', 'bce', 'bce_loss', 'bce_with_logits_loss', 'binary_cross_entropy', 'binary_cross_entropy_with_logits'):
                return (1,)

        if isinstance(node, exp.Bracket):
            base_sh = self.unifier.resolve_shape(self.resolve_shape(node.this))
            rows = base_sh[0] if (base_sh and len(base_sh) >= 2) else None
            width = base_sh[-1] if base_sh else None
            last_expr = node.expressions[-1] if node.expressions else None
            if isinstance(last_expr, exp.Slice):
                if _is_concrete_int(width):
                    try:
                        s_start = int(last_expr.this.this) if (last_expr.this is not None and isinstance(last_expr.this, exp.Literal) and last_expr.this.is_number) else None
                        s_stop = int(last_expr.expression.this) if (last_expr.expression is not None and isinstance(last_expr.expression, exp.Literal) and last_expr.expression.is_number) else None
                        if (last_expr.this is None or s_start is not None) and (last_expr.expression is None or s_stop is not None):
                            out_w = max(1, len(range(*slice(s_start, s_stop).indices(int(width)))))
                            return (rows, out_w)
                    except (TypeError, ValueError):
                        pass
                return None
            return (rows, 1)

        # Alias: propagate inner shape
        if isinstance(node, exp.Alias):
            shape = self.resolve_shape(node.this)
            if shape:
                self.env[node.alias] = shape
            else:
                self.env.pop(node.alias, None)
            return shape
            
        # Select: Output shape of the CTE
        if isinstance(node, exp.Select):
            saved_aliases = self.table_aliases.copy()
            saved_tables = list(self._current_tables)
            saved_in_group_by = self._in_group_by
            temp_env_keys = []
            saved_temp_env = {}
            self._in_group_by = bool(node.args.get("group"))
            self._current_tables = []
            try:
                for table in self._iter_direct_tables(node):
                    tbl_name = table.this.name if hasattr(table.this, 'name') else str(table.this)
                    if tbl_name not in self._current_tables:
                        self._current_tables.append(tbl_name)
                    if table.alias:
                        self.table_aliases[table.alias] = tbl_name
                        if tbl_name in self.env:
                            self.env[table.alias] = self.env[tbl_name]
                for j in node.args.get("joins") or []:
                    if isinstance(j, SoftJoin):
                        self._process_soft_join(j, temp_env_keys, saved_temp_env)
                    elif isinstance(j, DotJoin):
                        self._process_dot_join(j, temp_env_keys, saved_temp_env)
                shapes = [self.resolve_shape(e) for e in node.expressions]
                if len(shapes) == 1:
                    return shapes[0]
                return (None, len(shapes)) # Simple fallback
            finally:
                for k in temp_env_keys:
                    if k in saved_temp_env:
                        self.env[k] = saved_temp_env[k]
                    else:
                        self.env.pop(k, None)
                self.table_aliases = saved_aliases
                self._current_tables = saved_tables
                self._in_group_by = saved_in_group_by

        return None

    def _process_soft_join(self, join_node: SoftJoin, temp_env_keys: list, saved_temp_env: dict):
        """Unify SoftJoin key dimensions and register optional attention score alias shape."""
        on_node = join_node.args.get("on")
        pairs = []
        if on_node is not None:
            for sub in on_node.walk():
                if isinstance(sub, exp.Anonymous) and sub.this.lower() in ("similarity", "cosine_similarity"):
                    if len(sub.expressions) >= 2:
                        pairs.append((sub.expressions[0], sub.expressions[1]))
                elif isinstance(sub, exp.EQ):
                    pairs.append((sub.this, sub.expression))

        rhs_rows = None
        for lhs, rhs in pairs:
            lhs_sh = self.unifier.resolve_shape(self.resolve_shape(lhs))
            rhs_sh = self.unifier.resolve_shape(self.resolve_shape(rhs))
            if lhs_sh and rhs_sh and len(lhs_sh) >= 1 and len(rhs_sh) >= 1:
                self.unifier.unify(
                    lhs_sh[-1],
                    rhs_sh[-1],
                    node=join_node,
                    query_str=self.query_str,
                    context_label="SoftJoin key dimensions",
                )
            if rhs_sh and len(rhs_sh) >= 2 and rhs_rows is None:
                rhs_rows = self.unifier.resolve(rhs_sh[0])

        score_alias = join_node.args.get("score_alias")
        if score_alias is not None:
            alias_name = score_alias.name if hasattr(score_alias, "name") else str(score_alias)
            if alias_name in self.env and alias_name not in saved_temp_env:
                saved_temp_env[alias_name] = self.env[alias_name]
            if alias_name not in temp_env_keys:
                temp_env_keys.append(alias_name)
            self.env[alias_name] = (None, rhs_rows)

    def _process_dot_join(self, join_node: DotJoin, temp_env_keys: list, saved_temp_env: dict):
        """Unify DotJoin match expression width with ON feature width and register output shape."""
        on_node = join_node.args.get("on")
        match_node = join_node.args.get("match")
        on_exprs = list(on_node.expressions) if (on_node is not None and getattr(on_node, "expressions", None)) else ([on_node] if on_node is not None else [])
        match_exprs = list(match_node.expressions) if (match_node is not None and getattr(match_node, "expressions", None)) else ([match_node] if match_node is not None else [])

        on_w = 0
        on_dim_var = None
        for e in on_exprs:
            e_sh = self.unifier.resolve_shape(self.resolve_shape(e))
            if e_sh and len(e_sh) >= 2 and e_sh[-1] is not None:
                if isinstance(e_sh[-1], DimVar) and len(on_exprs) == 1:
                    on_dim_var = e_sh[-1]
                elif _is_concrete_int(e_sh[-1]):
                    on_w += e_sh[-1]
            elif e_sh and len(e_sh) == 1 and e_sh[0] is not None and not isinstance(e, (exp.Column, exp.Cast)):
                if isinstance(e_sh[0], DimVar) and len(on_exprs) == 1:
                    on_dim_var = e_sh[0]
                elif _is_concrete_int(e_sh[0]):
                    on_w += e_sh[0]
            else:
                on_w += 1
        target_on_w = on_dim_var if on_dim_var is not None else on_w

        out_w = 1
        if len(match_exprs) == 1:
            m_sh = self.unifier.resolve_shape(self.resolve_shape(match_exprs[0]))
            if m_sh and len(m_sh) >= 2:
                self.unifier.unify(
                    m_sh[-1],
                    target_on_w,
                    node=join_node,
                    query_str=self.query_str,
                    context_label="DotJoin match dimensions",
                )
                out_w = self.unifier.resolve(m_sh[0])
            elif m_sh and len(m_sh) == 1:
                self.unifier.unify(
                    m_sh[0],
                    target_on_w,
                    node=join_node,
                    query_str=self.query_str,
                    context_label="DotJoin match dimensions",
                )
                out_w = 1

        alias_node = join_node.args.get("alias")
        if alias_node is not None:
            alias_name = alias_node.name if hasattr(alias_node, "name") else str(alias_node)
            if alias_name in self.env and alias_name not in saved_temp_env:
                saved_temp_env[alias_name] = self.env[alias_name]
            if alias_name not in temp_env_keys:
                temp_env_keys.append(alias_name)
            self.env[alias_name] = (None, out_w)

    def _iter_direct_tables(self, select_node: exp.Select):
        """Returns Table nodes referenced directly in FROM / JOIN of a SELECT."""
        tables = []
        from_node = select_node.args.get("from") or select_node.args.get("from_")
        if from_node and isinstance(from_node.this, exp.Table):
            tables.append(from_node.this)
        for j in select_node.args.get("joins") or []:
            if isinstance(j.this, exp.Table):
                tables.append(j.this)
        return tables

    def _resolve_broadcast_shape(self, node: exp.Expression, a_shape, b_shape):
        """Infers broadcasted output shape for elementwise binary operations."""
        a_shape = self.unifier.resolve_shape(a_shape)
        b_shape = self.unifier.resolve_shape(b_shape)
        if not a_shape:
            return b_shape
        if not b_shape:
            return a_shape

        unify_broadcast_dims(
            self.unifier,
            a_shape,
            b_shape,
            node=node,
            query_str=self.query_str,
        )
        a_shape = self.unifier.resolve_shape(a_shape)
        b_shape = self.unifier.resolve_shape(b_shape)

        def _split_shape(sh):
            if len(sh) >= 2:
                return sh[0], sh[-1]
            if len(sh) == 1:
                return None, sh[0]
            return None, None

        a_rows, da = _split_shape(a_shape)
        b_rows, db = _split_shape(b_shape)

        if _is_concrete_int(da) and _is_concrete_int(db) and da > 1 and db > 1 and da != db:
            l, s, e = get_node_span(node)
            raise UrsinasCompilerError(
                f"Broadcast dimensions must match ({da} != {db}). Left: {a_shape}, Right: {b_shape}",
                self.query_str, l, s, e
            )

        if da is None:
            out_dim = db
        elif db is None:
            out_dim = da
        elif isinstance(da, DimVar):
            out_dim = db if (_is_concrete_int(db) and db > 1) else da
        elif isinstance(db, DimVar):
            out_dim = da if (_is_concrete_int(da) and da > 1) else db
        else:
            out_dim = max(da, db)

        if len(a_shape) == 1 and len(b_shape) == 1:
            return (out_dim,)
        out_rows = a_rows if a_rows is not None else b_rows
        return (out_rows, out_dim)
        
    def walk(self, node: exp.Expression):
        if not node:
            return
            
        # Walk WITH block first, then resolve the SELECT itself so outermost
        # SELECT expressions unify `Tensor(auto, ...)` and validate arity/shapes.
        if isinstance(node, exp.Select):
            with_node = node.args.get("with_") or node.args.get("with")
            if with_node is not None:
                self.walk(with_node)
            self.resolve_shape(node)
            for k, v in node.args.items():
                if k in ("with", "with_", "expressions"):
                    continue
                if isinstance(v, list):
                    for child in v:
                        if isinstance(child, exp.Expression):
                            self.walk(child)
                elif isinstance(v, exp.Expression):
                    self.walk(v)
            return
            
        if isinstance(node, exp.With):
            for cte in node.expressions:
                self.walk(cte)
                
        if isinstance(node, exp.CTE):
            shape = self.resolve_shape(node.this)
            if shape:
                self.env[node.alias] = shape
            if isinstance(node.this, exp.Select):
                saved_aliases = self.table_aliases.copy()
                saved_tables = list(self._current_tables)
                self._current_tables = []
                try:
                    for table in self._iter_direct_tables(node.this):
                        tbl_name = table.this.name if hasattr(table.this, 'name') else str(table.this)
                        if tbl_name not in self._current_tables:
                            self._current_tables.append(tbl_name)
                        if table.alias:
                            self.table_aliases[table.alias] = tbl_name
                    for expr in node.this.expressions:
                        if isinstance(expr, exp.Anonymous) and expr.this.lower() == 'fol_quant_pairs' and len(expr.expressions) >= 4:
                            o_tbl = expr.expressions[0].name if isinstance(expr.expressions[0], exp.Table) else None
                            i_tbl = expr.expressions[1].name if isinstance(expr.expressions[1], exp.Table) else None
                            o_pfx = str(expr.expressions[2].this) if isinstance(expr.expressions[2], exp.Literal) else ""
                            i_pfx = str(expr.expressions[3].this) if isinstance(expr.expressions[3], exp.Literal) else ""
                            for src_tbl, pfx in ((o_tbl, o_pfx), (i_tbl, i_pfx)):
                                if not src_tbl:
                                    continue
                                prefix_dot = f"{src_tbl}."
                                for k_env, v_env in list(self.env.items()):
                                    if k_env.startswith(prefix_dot):
                                        col_sub = k_env[len(prefix_dot):]
                                        prefixed_col = f"{pfx}{col_sub}"
                                        self.env[prefixed_col] = v_env
                                        self.env[f"{node.alias}.{prefixed_col}"] = v_env
                            continue
                        if isinstance(expr, exp.Alias):
                            col_shape = self.env.get(expr.alias)
                            if col_shape:
                                self.env[f"{node.alias}.{expr.alias}"] = col_shape
                        elif isinstance(expr, exp.Column) and expr.name != "*":
                            col_shape = self.resolve_shape(expr)
                            if col_shape:
                                self.env[f"{node.alias}.{expr.name}"] = col_shape
                finally:
                    self.table_aliases = saved_aliases
                    self._current_tables = saved_tables
            return
            
        # Walk children just in case
        for k, v in node.args.items():
            if isinstance(v, list):
                for child in v:
                    if isinstance(child, exp.Expression):
                        self.walk(child)
            elif isinstance(v, exp.Expression):
                self.walk(v)
