import sqlglot
from sqlglot import exp
import textwrap
from .ursinasqlv2 import UrsinaSQL, ConfigBlock, OptimizedTable, WithParameters, ParameterDecl, SingleParameter, DotJoin, Similar, Around, Matmul, OptimizedModifier, FuzzyIS, FuzzyIsNot, Equivalent, Implies, FuzzyAnd, FuzzyOr, XOR, FuzzySetDef, FuzzySetCTE, FuzzySetBinding, FuzzySetItem, GanfisMacro, CronFString
from . import ops
from typing import Dict, Any, Union

__version__ = "0.7.0-beta"

import logging
logger = logging.getLogger(__name__)

_SYMBOLIC_FUNCS = {
    'CROSS_ENTROPY', 'SPARSE_CROSS_ENTROPY', 'ONE_HOT', 'ONEHOT', 'BCE_WITH_LOGITS_LOSS', 'BCE_LOSS', 'MSE_LOSS', 'RELU', 'SIGMOID', 'TANH',
    'SOFTMAX', 'MATMUL', 'MEAN', 'SIMILARITY', 'COSINE_SIMILARITY',
    'L1NORM', 'L2NORM', 'MINMAXNORM', 'LXNORM', 'WTAVER',
    'XAVIER', 'KAIMING', 'ZEROS', 'ONES', 'RANDN',
    'LINEAR', 'CONV2D', 'MAXPOOL2D', 'DROPOUT', 'BATCHNORM1D', 'BATCHNORM2D',
    'MODULE', 'TENSOR', 'PARAMETER', 'MONOTONIC', 'MONOTONICTENSOR', 'MONOTONIC_TENSOR',
    'MSE', 'MEAN_SQUARED_ERROR', 'BCE', 'BINARY_CROSS_ENTROPY', 'BINARY_CROSS_ENTROPY_WITH_LOGITS', 'FEATURES'
}

class SQLGlotPPTranspiler:
    def __init__(self, param_dict: Dict[str, Any]):
        self.param_dict = param_dict
        self._counter = 0
        self.lines = []
        self.cte_names = set()
        self.parameter_names = {} # Map unqualified param names to p.param_name
        self.table_map = {} # Map SQL table/alias to Python variable
        
        
        
        
        self.source_tables = set() # Tables covered by current source_var
        self.current_group_by = None

        self.current_group_by = None

        self.current_group_by = None

        self.current_group_by = None

        self._init_dispatch()

    def _init_dispatch(self):
        self._walk_dispatch = {
            exp.Select: self.walk_select,
            exp.With: self.walk_with,
            exp.From: lambda n, s: self.walk(n.this, s),
            exp.Union: self.walk_union,
            exp.Except: self.walk_except,
            exp.Subquery: self.walk_subquery,
            OptimizedModifier: self.walk_optimized_modifier,
            OptimizedTable: self.walk_optimized_table,
            DotJoin: self.walk_dot_join,
            exp.Join: self.walk_join,
            exp.Table: self.walk_table,
            exp.Column: self.walk_column,
            exp.Star: lambda n, s: s,
            Similar: self.walk_similar,
            Around: self.walk_around,
            FuzzyIS: self.walk_fuzzy_is,
            FuzzyIsNot: self.walk_fuzzy_is_not,
            Equivalent: self.walk_equivalent,
            Implies: self.walk_implies,
            FuzzyAnd: self.walk_fuzzy_and,
            FuzzyOr: self.walk_fuzzy_or,
            FuzzySetDef: self.walk_fuzzysetdef,
            FuzzySetCTE: self.walk_fuzzysetcte,
            FuzzySetBinding: self.walk_fuzzysetbinding,
            GanfisMacro: self.walk_ganfismacro,
            exp.Anonymous: self.walk_anonymous,
            exp.Search: self.walk_search,
            exp.Window: self.walk_window,
            exp.Case: self.walk_case,
            exp.If: self.walk_if,
            exp.In: self.walk_in,
            exp.Between: self.walk_between,
            exp.Bracket: self.walk_bracket,
            exp.Struct: self.walk_struct,
            exp.Tuple: self.walk_tuple,
            exp.Array: self.walk_array,

            exp.Cast: self.walk_cast,
            exp.GT: self.walk_compare,
            exp.LT: self.walk_compare,
            exp.GTE: self.walk_compare,
            exp.LTE: self.walk_compare,
            exp.EQ: self.walk_compare,
            exp.NEQ: self.walk_compare,
            exp.Is: self.walk_is,
            exp.Null: lambda n, s: "None",
            exp.And: self.walk_logical,
            exp.Or: self.walk_logical,
            exp.Not: self.walk_not,
            exp.BitwiseXor: self.walk_bitwise_xor,
            XOR: self.walk_bitwise_xor,
            exp.Add: self.walk_add,
            exp.Sub: self.walk_sub,
            exp.Neg: self.walk_neg,
            exp.Mul: self.walk_mul,
            exp.Div: self.walk_div,
            exp.Mod: self.walk_mod,
            exp.Literal: self.walk_literal,
            exp.Alias: self.walk_alias,
            exp.Dot: self.walk_dot,
            exp.Identifier: lambda n, s: n.this,
            Matmul: self.walk_matmul,
            exp.Array: self.walk_array,
            exp.Bracket: lambda n, s: f"{self.walk(n.this, s)}[{self.walk(n.expressions[0], s)}]",
            exp.Paren: lambda n, s: f"({self.walk(n.this, s)})",
            exp.Sum: self.walk_sum,
            exp.Avg: self.walk_avg,
            exp.Boolean: lambda n, s: str(n.this),
            exp.DPipe: self.walk_dpipe,
            exp.RawString: self.walk_rawstring,
            exp.ByteString: self.walk_bytestring,
        }

        # Dynamic mapping for Math and Aggregate functions
        unary_math = {
            exp.Acos: "torch.acos", exp.Acosh: "torch.acosh", exp.Asin: "torch.asin",
            exp.Asinh: "torch.asinh", exp.Atan: "torch.atan", exp.Atanh: "torch.atanh",
            exp.Cos: "torch.cos", exp.Cosh: "torch.cosh", exp.Sin: "torch.sin",
            exp.Sinh: "torch.sinh", exp.Tan: "torch.tan", exp.Tanh: "torch.tanh",
            exp.Abs: "torch.abs", exp.Cbrt: "torch.sqrt", exp.Ceil: "torch.ceil",
            exp.Exp: "torch.exp", exp.Floor: "torch.floor", exp.Ln: "torch.log",
            exp.Log: "torch.log",
            exp.Round: "torch.round", exp.Sign: "torch.sign", exp.Sqrt: "torch.sqrt",
            exp.Degrees: "torch.rad2deg", exp.Radians: "torch.deg2rad"
        }
        for cls, pt_func in unary_math.items():
            self._walk_dispatch[cls] = lambda n, s, f=pt_func: self.walk_mapped_unary(n, s, f)

        binary_math = {
            exp.Atan2: "torch.atan2", exp.Pow: "torch.pow", exp.SafeAdd: "torch.add",
            exp.SafeDivide: "torch.div", exp.SafeMultiply: "torch.mul", exp.SafeSubtract: "torch.sub",
        }
        for cls, pt_func in binary_math.items():
            self._walk_dispatch[cls] = lambda n, s, f=pt_func: self.walk_mapped_binary(n, s, f)

        # Distances
        self._walk_dispatch[exp.Distance] = lambda n, s: self.walk_mapped_binary(n, s, "torch.dist")
        self._walk_dispatch[exp.CosineDistance] = lambda n, s: self.walk_mapped_binary_custom(n, s, "1 - torch.nn.functional.cosine_similarity({a}, {b}, dim=-1)")
        self._walk_dispatch[exp.EuclideanDistance] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.nn.functional.pairwise_distance({a}, {b}, p=2.0)")
        self._walk_dispatch[exp.ManhattanDistance] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.nn.functional.pairwise_distance({a}, {b}, p=1.0)")
        
        # Stats & Aggs
        self._walk_dispatch[exp.Min] = lambda n, s: self.walk_mapped_method(n, s, "min")
        self._walk_dispatch[exp.Max] = lambda n, s: self.walk_mapped_method(n, s, "max")
        self._walk_dispatch[exp.Stddev] = lambda n, s: self.walk_mapped_method(n, s, "std")
        self._walk_dispatch[exp.StddevPop] = lambda n, s: self.walk_mapped_method(n, s, "std", "unbiased=False")
        self._walk_dispatch[exp.StddevSamp] = lambda n, s: self.walk_mapped_method(n, s, "std")
        self._walk_dispatch[exp.Variance] = lambda n, s: self.walk_mapped_method(n, s, "var")
        self._walk_dispatch[exp.VariancePop] = lambda n, s: self.walk_mapped_method(n, s, "var", "unbiased=False")
        self._walk_dispatch[exp.ArraySum] = lambda n, s: self.walk_mapped_method(n, s, "sum")
        
        # Advanced (No-arg functions)
        self._walk_dispatch[exp.Pi] = lambda n, s: self.walk_mapped_constant("3.141592653589793")
        self._walk_dispatch[exp.Rand] = lambda n, s: self.walk_mapped_constant("torch.rand(1).item()")

        # Quantiles / Percentiles
        self._walk_dispatch[exp.PercentileCont] = lambda n, s: self.walk_mapped_method(n, s, "quantile")
        self._walk_dispatch[exp.Quantile] = lambda n, s: self.walk_mapped_binary_custom(type("MockNode", (), {"this": n.this, "expression": n.args.get("quantile")})(), s, "torch.quantile({a}, {b})")
        self._walk_dispatch[exp.ApproxQuantile] = lambda n, s: self.walk_mapped_binary_custom(type("MockNode", (), {"this": n.this, "expression": n.args.get("quantile")})(), s, "torch.quantile({a}, {b})")

        # Regressions & Covariance
        self._walk_dispatch[exp.Corr] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.corrcoef(torch.stack([{a}, {b}]))[0, 1]")
        self._walk_dispatch[exp.CovarPop] = lambda n, s: self.walk_mapped_binary_custom(n, s, "regr_cov({a}, {b}, correction=0)")
        self._walk_dispatch[exp.CovarSamp] = lambda n, s: self.walk_mapped_binary_custom(n, s, "regr_cov({a}, {b}, correction=1)")        
        # Regression functions expect (y, x)
        self._walk_dispatch[exp.RegrAvgx] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.mean({b})")
        self._walk_dispatch[exp.RegrAvgy] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.mean({a})")
        self._walk_dispatch[exp.RegrCount] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.tensor({a}.shape[0], dtype=torch.float32)")
        self._walk_dispatch[exp.RegrSxx] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.var({b}, unbiased=False) * {b}.shape[0]")
        self._walk_dispatch[exp.RegrSyy] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.var({a}, unbiased=False) * {a}.shape[0]")
        self._walk_dispatch[exp.RegrSxy] = lambda n, s: self.walk_mapped_binary_custom(n, s, "regr_cov({a}, {b}, correction=0) * {a}.shape[0]")
        
        # Slope = Cov(x,y) / Var(x)
        self._walk_dispatch[exp.RegrSlope] = lambda n, s: self.walk_mapped_binary_custom(n, s, "regr_cov({a}, {b}, correction=0) / (torch.var({b}, unbiased=False) + 1e-8)")
        # Intercept = Mean(y) - Slope * Mean(x)
        self._walk_dispatch[exp.RegrIntercept] = lambda n, s: self.walk_mapped_binary_custom(n, s, "torch.mean({a}) - (regr_cov({a}, {b}, correction=0) / (torch.var({b}, unbiased=False) + 1e-8)) * torch.mean({b})")
        
        # R2 = Corr(x,y)^2
        self._walk_dispatch[exp.RegrR2] = lambda n, s: self.walk_mapped_binary_custom(n, s, "(regr_cov({a}, {b}, correction=0) ** 2) / ((torch.var({a}, unbiased=False) * torch.var({b}, unbiased=False)) + 1e-8)")
        self._walk_dispatch[exp.RegrValx] = lambda n, s: self.walk(n.expression, s)
        self._walk_dispatch[exp.RegrValy] = lambda n, s: self.walk(n.this, s)
        
        self._walk_dispatch[exp.Normalize] = lambda n, s: self.walk_mapped_binary_custom(type("MockNode", (), {"this": n.this, "expression": n.this})(), s, "torch.nn.functional.normalize({a}, dim=0)")
        self._walk_dispatch[exp.Like] = self.walk_like
        self._walk_dispatch[exp.ILike] = self.walk_ilike
        self._walk_dispatch[exp.RegexpLike] = self.walk_regexp_like
        self._walk_dispatch[exp.RegexpILike] = self.walk_regexp_ilike
        self._walk_dispatch[exp.Escape] = self.walk_escape

    def walk_mapped_unary(self, node, source_var, func_name):
        inner = self.walk(node.this if hasattr(node, "this") else node, source_var)
        res_var = self.get_unique_id('op')
        self.lines.append(f"{res_var} = {func_name}({inner})")
        return res_var

    def walk_mapped_binary(self, node, source_var, func_name):
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        res_var = self.get_unique_id('op')
        self.lines.append(f"{res_var} = {func_name}({a}, {b})")
        return res_var

    def walk_mapped_binary_custom(self, node, source_var, template_str):
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        res_var = self.get_unique_id('op')
        code = template_str.format(a=a, b=b)
        self.lines.append(f"{res_var} = {code}")
        return res_var

    def walk_mapped_method(self, node, source_var, method_name, extra_args=""):
        inner = self.walk(node.this, source_var)
        res_var = self.get_unique_id('op')
        args_str = f"({extra_args})" if extra_args else "()"
        self.lines.append(f"{res_var} = ({inner}).{method_name}{args_str}")
        return res_var

    def walk_mapped_constant(self, val_str):
        res_var = self.get_unique_id('const')
        self.lines.append(f"{res_var} = {val_str}")
        return res_var

    def walk_sum(self, node: exp.Sum, source_var: str) -> str:
        inner = self.walk(node.this, source_var)
        res = self.get_unique_id('sum')
        if getattr(self, 'current_group_by', None):
             self.lines.append(f"{res} = {inner}.groupby({self.current_group_by}).sum()")
        else:
             self.lines.append(f"{res} = {inner}.sum()")
        return res

    def walk_avg(self, node: exp.Avg, source_var: str) -> str:
        inner = self.walk(node.this, source_var)
        res = self.get_unique_id('avg')
        if getattr(self, 'current_group_by', None):
             self.lines.append(f"{res} = {inner}.groupby({self.current_group_by}).mean()")
        else:
             self.lines.append(f"{res} = {inner}.mean()")
        return res
    def get_unique_id(self, prefix="df_var"):
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def generate(self, sql: str) -> str:
        import re
        sql = re.sub(r'([a-zA-Z0-9_])\^([a-zA-Z0-9_])', r'\1_\2', sql)
        ast_list = sqlglot.parse(sql, dialect=UrsinaSQL)
        if not ast_list:
            return self._build_template("", "None")
            
        ast_root = ast_list[0]

        # PLAN 28: SEMANTIC RESOLUTION & STATIC SHAPE INFERENCE
        from .shape_inference import ShapeInferenceVisitor, SemanticResolutionVisitor
        
        semantic_visitor = SemanticResolutionVisitor(self.param_dict, sql)
        semantic_visitor.validate(ast_root)
        
        shape_visitor = ShapeInferenceVisitor(self.param_dict, sql)
        shape_visitor.infer(ast_root)

        # PLAN 11 AST LINEAGE TRACKING
        from .lineage import ASTLineageTracker
        self.master_cues = ASTLineageTracker().detect_master_cues(ast_root)
        
        # We need an internal visitor to walk the SQLGlot AST and compile it to line-by-line python.
        self.lines = []
        self.cte_names = set() # Reset for each generation
        self.parameter_names = {} # Map alias to p.alias
        
        # Pre-pass to evaluate STRUCT mappings before WHERE and SELECT are walked
        for cast in ast_root.find_all(exp.Cast):
            if cast.to.this == exp.DataType.Type.STRUCT:
                self.walk_cast(cast, source_var=None)
                
        # E.g. Config extracting — store on self so walk_optimized_table can use them
        config_node = None
        self._config_params = {}  # Extracted config block values (lr, epochs, etc.)
        if isinstance(ast_root, ConfigBlock):
            config_node = ast_root
            ast_root = ast_root.args.get("query")
            # Parse config block properties and store them
            for prop in config_node.expressions:
                if getattr(prop, "__class__", None) and prop.__class__.__name__ == "ConfigProperty":
                    k = prop.this.this
                    v = self.walk(prop.expression, None)
                    self._config_params[k] = v
            
        logger.debug("SQLGlotPPTranspiler: ast_root type is %s: %r", type(ast_root), ast_root)
            
        result_var = self.walk(ast_root)
        
        # [Developer Experience / Architecture Note]
        # Auto-Training Generation (model.fit)
        # 
        # If `model_mode = 'train'` is defined in the `config` block, this indicates that the user
        # wants to transpile this query into an auto-trained PyTorch nn.Module.
        #
        # 1. We treat the FINAL selected output (`result_var`) as the primary output of the `forward()` pass.
        # 2. We extract the `loss_var_name` from the config, which instructs `pytorch_compile` to also 
        #    track and compile the CTE representing the loss node (so that it gets minimized during fit).
        # 3. This approach strictly enforces observability: EVERY intermediate step (including loss) 
        #    must be explicitly defined as a standard CTE in the SQL query!
        is_training = self._config_params.get('model_mode') == "'train'"
        if is_training:
            loss_id_str = self._config_params.get('loss_id') or self._config_params.get('loss_var_name')
            
            if not loss_id_str or loss_id_str == 'None':
                raise ValueError("Fatal Error: 'loss_id' is mandatory in the config block when model_mode = 'train'.")
                
            spec_var = self.get_unique_id("spec")
            model_class_var = self.get_unique_id("ModelClass")
            model_instance_var = self.get_unique_id("model")
            
            lr = self._config_params.get('lr', 0.01)
            epochs = self._config_params.get('epochs', 10)
            optimizer = self._config_params.get('optimizer', "'adam'")
            batch_size = self._config_params.get('batch_size', 'None')
            use_fabric_str = self._config_params.get('use_fabric', 'True')
            use_fabric = 'False' if use_fabric_str in ('False', 'false', '0', "'False'", '"False"') else 'True'
            
            # support multi-loss
            if loss_id_str.startswith('[') and loss_id_str.endswith(']'):
                loss_ids = [s.strip().strip("'").strip('"') for s in loss_id_str[1:-1].split(',')]
            elif loss_id_str.startswith('symbolic_cat([') and loss_id_str.endswith('], dim=1)'):
                inner = loss_id_str[14:-9]
                loss_ids = [s.strip().strip("'").strip('"') for s in inner.split(',')]
            else:
                loss_ids = [loss_id_str.strip("'").strip('"')]
            
            loss_fn = self._config_params.get('loss_function', '').strip("'").strip('"')
            target_col = self._config_params.get('target_column', '').strip("'").strip('"')
            output_col = self._config_params.get('output_column', '').strip("'").strip('"')
            
            self.lines.append(f"# Training Configuration: Unified Loss Interface")
            
            loss_ids_code = []
            for i, loss_id in enumerate(loss_ids):
                self.lines.append(f"if '{loss_id}' in {result_var}.cols:")
                if len(loss_ids) == 1:
                    self.lines.append(f"    if '{loss_fn}': raise ValueError(\"Fatal Error: Declarative config provided but loss computed explicitly in final query.\")")
                self.lines.append(f"    {loss_id}_cte = pp.DataFrame(data={{'{loss_id}': {result_var}['{loss_id}']}}, ctx=ctx)")
                self.lines.append(f"    _loss_cte_{i} = {loss_id}_cte")
                
                self.lines.append(f"elif '{loss_id}' in locals() and hasattr(locals()['{loss_id}'], 'cols'):")
                self.lines.append(f"    cte_obj_{i} = locals()['{loss_id}']")
                self.lines.append(f"    if '{loss_id}' not in cte_obj_{i}.cols:")
                self.lines.append(f"        raise ValueError(\"Fatal Error: CTE '{loss_id}' exists but lacks column '{loss_id}'.\")")
                
                if len(loss_ids) == 1:
                    self.lines.append(f"    if getattr(cte_obj_{i}['{loss_id}'], 'is_null_placeholder', False) or cte_obj_{i}['{loss_id}'] is None:")
                    self.lines.append(f"        if not '{loss_fn}': raise ValueError(\"Missing declarative config for NULL loss column.\")")
                    self.lines.append(f"        loss_callable = locals().get('{loss_fn}') or globals().get('{loss_fn}')")
                    self.lines.append(f"        _loss_cte_{i} = pp.DataFrame(data={{'{loss_id}': loss_callable({result_var}['{output_col}'], {result_var}['{target_col}']) }}, ctx=ctx)")
                    self.lines.append(f"    else:")
                    self.lines.append(f"        if '{loss_fn}': raise ValueError(\"Fatal Error: Declarative config provided but CTE loss column is NOT NULL (preventing silent overwrite).\")")
                    self.lines.append(f"        _loss_cte_{i} = pp.DataFrame(data={{'{loss_id}': cte_obj_{i}['{loss_id}']}}, ctx=ctx)")
                else:
                    self.lines.append(f"    _loss_cte_{i} = pp.DataFrame(data={{'{loss_id}': cte_obj_{i}['{loss_id}']}}, ctx=ctx)")
                
                self.lines.append(f"else:")
                if len(loss_ids) == 1:
                    self.lines.append(f"    if not '{loss_fn}': raise ValueError(\"Loss ID '{loss_id}' not found in columns or CTEs, and no declarative config provided.\")")
                    self.lines.append(f"    loss_callable = locals().get('{loss_fn}') or globals().get('{loss_fn}')")
                    self.lines.append(f"    _loss_cte_{i} = pp.DataFrame(data={{'{loss_id}': loss_callable({result_var}['{output_col}'], {result_var}['{target_col}']) }}, ctx=ctx)")
                else:
                    self.lines.append(f"    raise ValueError(\"Loss ID '{loss_id}' not found in columns or CTEs.\")")
                
                loss_ids_code.append(f"_loss_cte_{i}['{loss_id}']")
                
            if len(loss_ids) > 1:
                loss_sum_expr = " + ".join(loss_ids_code)
                self.lines.append(f"combined_loss_cte = pp.DataFrame(data={{'loss': {loss_sum_expr}}}, ctx=ctx)")
                self.lines.append(f"actual_loss_id = combined_loss_cte.id")
            else:
                self.lines.append(f"actual_loss_id = _loss_cte_0.id")
            
            optimizer_args_str = self._config_params.get('optimizer_args', '{}')
            compile_model_val = self._config_params.get('compile_model', None)
            if compile_model_val is not None:
                compile_model = False if str(compile_model_val).lower() in ('false', '0', "'false'", '"false"') else True
                compile_model_arg = f", compile_model={compile_model}"
            else:
                compile_model_arg = ""
            self.lines.append(f"{spec_var} = ps.TrainingSpec(lr={lr}, epochs={epochs}, optimizer={optimizer}, optimizer_args={optimizer_args_str}, batch_size={batch_size}, loss_var_name=actual_loss_id, use_fabric={use_fabric}{compile_model_arg})")
            auto_scale_val = self._config_params.get('auto_scale', None)
            if auto_scale_val is not None:
                auto_scale = False if str(auto_scale_val).lower() in ('false', '0', "'false'", '"false"') else True
                auto_scale_arg = f", auto_scale={auto_scale}"
            else:
                auto_scale_arg = ""
            self.lines.append(f"{model_class_var} = ps.pytorch_compile({result_var}, classtype='classifier', loss_var_name=actual_loss_id{auto_scale_arg})")
            self.lines.append(f"{model_instance_var} = {model_class_var}(init_data=ctx.hash_table, training_spec={spec_var})")
            self.lines.append(f"{model_instance_var}.fit(None, None)")
            
            result_var = model_instance_var
        
        if getattr(self, "master_cues", None):
            self.lines.append(f"_lin.TensorExecutionPlanner.register_master_sync(ctx, {repr(self.master_cues)}, locals(), '{result_var}')")
        
        run_code_str = "\n".join([f"        {line}" for line in self.lines])
        return self._build_template(run_code_str, result_var)

    def walk(self, node, source_var=None):
        if not node: return "None"
        
        handler = self._walk_dispatch.get(type(node))
        if handler:
            return handler(node, source_var)
            
        # Fallback for dynamic/unregistered classes
        if getattr(node, "__class__", None) and node.__class__.__name__ == "OptimizedTable":
            return self.walk_optimized_table(node, source_var)
        elif getattr(node, "__class__", None) and node.__class__.__name__ == "DotJoin":
            return self.walk_dot_join(node, source_var)
            
        raise ValueError(f"Unknown AST node type: {type(node)} ({repr(node)})")

    def walk_tuple(self, node, source_var):
        is_dict = all(getattr(e, "__class__", None) and e.__class__.__name__ == "ConfigProperty" for e in node.expressions)
        if is_dict:
            pairs = []
            for e in node.expressions:
                k = self.walk(e.this, source_var)
                v = self.walk(e.expression, source_var)
                pairs.append(f"{k}: {v}")
            return "{" + ", ".join(pairs) + "}"
        else:
            items = [self.walk(e, source_var) for e in node.expressions]
            return "(" + ", ".join(items) + ")"

    def walk_array(self, node, source_var):
        items = [self.walk(e, source_var) for e in node.expressions]
        return "[" + ", ".join(items) + "]"

    def walk_window(self, node, source_var):
        if isinstance(node.this, exp.Anonymous):
            func_name = node.this.this
            fn_meta = self.param_dict.get(func_name) or self.param_dict.get(func_name.lower()) or self.param_dict.get(func_name.upper())
            if getattr(fn_meta, 'udf_type', None) == 'udwf':
                args = [self.walk(a, source_var) for a in node.this.expressions]
                res = self.get_unique_id('udwf')
                self.lines.append(f"{res} = {func_name}({', '.join(args)})")
                return res
                
        inner = self.walk(node.this, source_var)
        order = node.args.get("order")
        if order and isinstance(node.this, exp.Sum):
            # Fallback for cumulative sum if there's an order by
            return f"torch.cumsum({inner}, dim=0)"
        return inner

    def walk_compare(self, node, source_var):
        op_map = {
            exp.GT: ">", exp.LT: "<", exp.GTE: ">=", exp.LTE: "<=",
            exp.EQ: "==", exp.NEQ: "!="
        }
        op = op_map[type(node)]
        left = self.walk(node.left, source_var)
        right = self.walk(node.right, source_var)
        return f"({left} {op} {right})"

    def walk_is(self, node: exp.Is, source_var=None):
        left = self.walk(node.this, source_var)
        right = self.walk(node.expression, source_var)
        if right == "None":
            return f"({left}.is_null())"
        return f"({left} == {right})"

    def walk_logical(self, node, source_var):
        op = "&" if isinstance(node, exp.And) else "|"
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        if op == "&":
            return f"({a}.fuzzy_and({b}))"
        else:
            return f"({a}.fuzzy_or({b}))"

    def walk_fuzzy_and(self, node, source_var):
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        variant = node.args.get("variant")
        variant_str = f"'{variant.name.upper()}'" if variant else "'DEFAULT'"
        return f"({a}.fuzzy_and({b}, variant={variant_str}))"

    def walk_fuzzy_or(self, node, source_var):
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        variant = node.args.get("variant")
        variant_str = f"'{variant.name.upper()}'" if variant else "'DEFAULT'"
        return f"({a}.fuzzy_or({b}, variant={variant_str}))"

    def walk_not(self, node, source_var):
        inner = node.this
        if isinstance(inner, (exp.Like, exp.ILike, exp.RegexpLike, exp.RegexpILike)):
            this_var = self.walk(inner.this, source_var)
            pattern = self.walk(inner.expression, source_var)
            is_ilike = isinstance(inner, exp.ILike)
            is_regexp = isinstance(inner, exp.RegexpLike)
            is_regexp_ilike = isinstance(inner, exp.RegexpILike)
            
            if is_regexp:
                method = 'not_regexp_like'
            elif is_regexp_ilike:
                method = 'not_regexp_like' # With case_sensitive=False
            else:
                method = 'not_ilike' if is_ilike else 'not_like'
                
            res = self.get_unique_id(method)
            
            if is_regexp_ilike:
                self.lines.append(f"{res} = {this_var}.{method}({pattern}, case_sensitive=False)")
            else:
                self.lines.append(f"{res} = {this_var}.{method}({pattern})")
            return res

        a = self.walk(node.this, source_var)
        if source_var == "lambda": return f"(not {a})"
        res = self.get_unique_id('not')
        self.lines.append(f"{res} = {a}.fuzzy_not()")
        return res
        
    def walk_bitwise_xor(self, node, source_var):
        a = self.walk(node.left if hasattr(node, 'left') else node.this, source_var)
        b = self.walk(node.right if hasattr(node, 'right') else node.expression, source_var)
        if source_var == "lambda": return f"({a} ^ {b})"
        res = self.get_unique_id('xor')
        self.lines.append(f"{res} = {a} ^ {b}")
        return res

    def walk_add(self, node, source_var):
        a = self.walk(node.left, source_var)
        b = self.walk(node.right, source_var)
        if source_var == "lambda": return f"({a} + {b})"
        res = self.get_unique_id('add')
        self.lines.append(f"{res} = {a} + {b}")
        return res

    def walk_sub(self, node, source_var):
        a = self.walk(node.left, source_var)
        b = self.walk(node.right, source_var)
        if source_var == "lambda": return f"({a} - {b})"
        res = self.get_unique_id('sub')
        self.lines.append(f"{res} = {a} - {b}")
        return res

    def walk_neg(self, node, source_var):
        a = self.walk(node.this, source_var)
        if source_var == "lambda": return f"(-{a})"
        res = self.get_unique_id('neg')
        self.lines.append(f"{res} = -{a}")
        return res

    def walk_mul(self, node, source_var):
        a = self.walk(node.left, source_var)
        b = self.walk(node.right, source_var)
        if source_var == "lambda": return f"({a} * {b})"
        res = self.get_unique_id('mul')
        self.lines.append(f"{res} = {a} * {b}")
        return res

    def walk_div(self, node, source_var):
        a = self.walk(node.left, source_var)
        b = self.walk(node.right, source_var)
        if source_var == "lambda": return f"({a} / {b})"
        res = self.get_unique_id('div')
        self.lines.append(f"{res} = {a} / {b}")
        return res

    def walk_mod(self, node, source_var):
        a = self.walk(node.left, source_var)
        b = self.walk(node.right, source_var)
        if source_var == "lambda": return f"({a} % {b})"
        res = self.get_unique_id('mod')
        self.lines.append(f"{res} = {a} % {b}")
        return res

    def walk_literal(self, node, source_var):
        return repr(node.name) if node.is_string else str(node.name)

    def walk_rawstring(self, node, source_var):
        return repr(node.this)

    def walk_bytestring(self, node, source_var):
        return repr(node.this)

    def walk_dpipe(self, node, source_var):
        left = self.walk(node.this, source_var)
        right = self.walk(node.expression, source_var)
        return f"({left} + {right})"

    def walk_array(self, node: exp.Array, source_var: str) -> str:
        """Handles [col1, col2, ...] syntax for multi-column selection or array generation."""
        cols = []
        is_all_columns = True
        for e in node.expressions:
            if isinstance(e, exp.Column):
                cols.append(f"'{e.name}'")
            else:
                is_all_columns = False
                cols.append(self.walk(e, source_var))
            
        if is_all_columns and source_var and source_var not in ["None", "lambda"]:
             return f"{source_var}[[{', '.join(cols)}]]"
        return f"symbolic_cat([{', '.join(cols)}], dim=1)"

    def walk_dot(self, node: exp.Dot, source_var: str) -> str:
        """Handles table.column or p.parameter_call(...) syntax."""
        left = self.walk(node.this, source_var)
        # If the right side is an Anonymous call, we want to walk it without resetting source_var
        # but the left side should be the object we call on. 
        # In SQLGlot, Dot(this=p, expression=fc1(args))
        if isinstance(node.expression, exp.Anonymous):
             func_name = node.expression.this
             args = [self.walk(a, source_var) for a in node.expression.expressions]
             return f"{left}.{func_name}({', '.join(args)})"
        
        right = self.walk(node.expression, source_var)
        # Standard table.column mapping
        if left in self.table_map:
             return f"{self.table_map[left]}['{right}']"
        return f"{left}.{right}"

    def walk_alias(self, node, source_var):
        # We don't append .rename() here because the alias name is handled by walk_select
        # building the data dict: {'AliasName': var}
        return self.walk(node.this, source_var)

    def walk_select(self, node: exp.Select, source_var=None):
        if source_var is None:
            source_var = "None"
            
        with_node = node.args.get("with_")
        if with_node:
             self.walk(with_node, source_var)
             
        from_node = node.args.get("from") or node.args.get("from_")
        if from_node:
             source_var = self.walk(from_node.this, source_var) if from_node else "None"
             if isinstance(from_node.this, exp.Table):
                  self.source_tables.add(from_node.this.name)
                  if from_node.this.alias:
                       self.source_tables.add(from_node.this.alias)
             
        joins = node.args.get("joins", [])
        for join in joins:
             source_var = self.walk(join, source_var)
        
        where = node.args.get("where")
        if where:
             condition = self.walk(where.this, source_var)
             prev_source = source_var
             if prev_source == "None":
                 cols = list(where.this.find_all(exp.Column))
                 if cols:
                     t_name = cols[0].args.get("table").name if cols[0].args.get("table") else cols[0].name
                     if t_name:
                         prev_source = self.table_map.get(t_name, t_name)
                         
             source_var = self.get_unique_id("df")
             self.lines.append(f"{source_var} = {prev_source}[{condition}]")

        group = node.args.get("group")
        prev_group_by = self.current_group_by
        if group:
             group_cols = []
             for expr in group.expressions:
                  group_cols.append(self.walk(expr, source_var))
             self.current_group_by = f"[{', '.join(group_cols)}]"

        col_vars = []
        col_names = []
        for expr in node.expressions:
            col_var = self.walk(expr, source_var)
            col_vars.append(col_var)
            if isinstance(expr, exp.Alias):
                col_names.append(expr.alias)
            elif isinstance(expr, exp.Column):
                col_names.append(expr.name)
            else:
                col_names.append(f"col_{len(col_names)}")
            
        self.current_group_by = prev_group_by

        if len(col_vars) == 1 and col_vars[0] == source_var:
             res_var = source_var
        else:
             res_var = self.get_unique_id("res")
             data_dict_str = ", ".join([f"'{name}': {var}" for name, var in zip(col_names, col_vars)])
             self.lines.append(f"{res_var} = DataFrame(data={{{data_dict_str}}}, ctx=ctx)")

        having = node.args.get("having")
        if having:
             having_cond = self.walk(having.this, res_var)
             new_res_var = self.get_unique_id("res")
             self.lines.append(f"{new_res_var} = {res_var}[{having_cond}]")
             res_var = new_res_var

        order = node.args.get("order")
        if order:
             # In ursina_torch, sorting might not be fully supported but we'll mock it if it's not
             order_cols = []
             desc_flags = []
             for expr in order.expressions:
                 col = self.walk(expr.this, res_var)
                 is_desc = expr.args.get("desc") is True
                 desc_flags.append(is_desc)
                 order_cols.append(col)
             new_res_var = self.get_unique_id("res")
             # Assuming sort isn't gradient-breaking if it just rearranges rows, but ursina_torch might not have sort() on DataFrame
             # Let's check if sort_values exists, else just pass through
             # We just pass ascending=False if the first order col is desc (DataFrame.sort_values supports single ascending bool usually)
             ascending_flag = not desc_flags[0] if desc_flags else True
             self.lines.append(f"{new_res_var} = {res_var}.sort_values([{', '.join(order_cols)}], ascending={ascending_flag}) if hasattr({res_var}, 'sort_values') else {res_var}")
             res_var = new_res_var

        offset = node.args.get("offset")
        if offset:
             off_val = offset.expression.this if hasattr(offset.expression, 'this') else offset.expression
             new_res_var = self.get_unique_id("res")
             self.lines.append(f"{new_res_var} = {res_var}[{off_val}:]")
             res_var = new_res_var
             
        if node.args.get("distinct"):
             distinct_var = self.get_unique_id("df_distinct")
             self.lines.append(f"{distinct_var} = {res_var}.distinct()")
             res_var = distinct_var
             
        chunk_node = node.args.get("chunk")
        if chunk_node:
             chunk_size = chunk_node.this.this
             self.lines.append(f"{res_var}.chunk_size = {chunk_size}")
             
        limit = node.args.get("limit")
        if limit and limit.expression:
             n = limit.expression.this
             prev_res = res_var
             res_var = self.get_unique_id("res")
             self.lines.append(f"{res_var} = {prev_res}.head({n})")
             
        top = node.args.get("top")
        if top:
             n = top.this
             prev_res = res_var
             res_var = self.get_unique_id("res")
             self.lines.append(f"{res_var} = {prev_res}.head({n})")
             
        bottom = node.args.get("bottom")
        if bottom:
             n = bottom.this
             prev_res = res_var
             res_var = self.get_unique_id("res")
             self.lines.append(f"{res_var} = {prev_res}.tail({n})")
             
        return res_var

    def walk_table(self, node: exp.Table, source_var=None):
        tname = node.name
        alias = node.alias
        var_name = self.get_unique_id('df')
        
        if isinstance(node.this, exp.Func):
             func_res = self.walk(node.this, source_var)
             self.lines.append(f"{var_name} = {func_res}")
        elif tname in self.cte_names:
             self.lines.append(f"{var_name} = {tname}")
        else:
             self.lines.append(f"{var_name} = get_table('{tname}')")
        
        # Register mapping
        self.table_map[tname] = var_name
        if alias:
             self.table_map[alias] = var_name
             
        chunk_node = node.args.get("chunk")
        if chunk_node:
            chunk_size = chunk_node.this.this
            self.lines.append(f"{var_name}.chunk_size = {chunk_size}")
            
        return var_name

    def walk_optimized_modifier(self, node, source_var=None):
        inner_val = self.walk(node.this, source_var)
        opt_var = self.get_unique_id("opt")
        inplace_flag = "True" if node.args.get("inplace") else "False"
        
        # Determine what inner_val looks like. If it's a python literal, we can emit code to wrap it.
        # But if it's already an evaluation string like "ursina_torch.ops.xavier(8)", we just wrap it.
        self.lines.append(f"{opt_var} = pp.optimized({inner_val}, inplace={inplace_flag})")
        return opt_var

    def walk_optimized_table(self, node, source_var=None):
        table_name = node.this.name
        res_var = self.get_unique_id('df')
        
        kwargs = []
        for prop in node.expressions:
            if getattr(prop, "__class__", None) and prop.__class__.__name__ == "ConfigProperty":
                k = prop.this.this
                v = self.walk(prop.expression, source_var)
                kwargs.append(f"{k}={v}")
                
        args_str = ", ".join(kwargs)
        self.lines.append(f"{res_var} = pp.optimized(get_table('{table_name}'), {args_str})")
        return res_var

    def walk_matmul(self, node: exp.Binary, source_var: str) -> str:
        """Handles a @ b (Matmul operator)."""
        left = self.walk(node.left, source_var)
        right = self.walk(node.right, source_var)
        return f"matmul({left}, {right})"

    def walk_with(self, node: exp.With, source_var=None):
        params = node.args.get("params", getattr(node, "params", []))
        for param in params:
            if param.__class__.__name__ == "WithParameters":
                 self.walk_with_parameters(param)
            elif param.__class__.__name__ == "SingleParameter":
                 self.walk_single_parameter(param)
                 
        for cte in node.expressions:
            if isinstance(cte, exp.CTE):
                cte_res = self.walk(cte.this, source_var)
                self.lines.append(f"{cte.alias} = {cte_res}")
                self.cte_names.add(cte.alias)

    def walk_single_parameter(self, node: SingleParameter):
        """Transpiles WITH PARAMETER <name> [alias] AS (<query>)."""
        name = node.this.this
        alias = node.args.get("alias")
        alias_name = alias.this if alias else name
        
        # Walk the subquery
        res_var = self.walk(node.expression)
        
        # Register as a CTE so other parts of the query can find it
        self.cte_names.add(alias_name)
        self.lines.append(f"{alias_name} = {res_var}")

    def walk_with_parameters(self, node):
        p_name = node.this.this if node.this else "p"
        for param_decl in node.expressions:
            self.walk_parameter_decl(param_decl, p_name)

    def walk_parameter_decl(self, node, p_name):
        alias = node.args.get("alias").this if node.args.get("alias") else "param"
        
        # Extract flags from ParameterDecl node
        optimized = node.args.get("optimized", False)
        inplace = node.args.get("inplace", False)
        
        tensor_func = node.this
        args = []
        kwargs = {}
        for expr in tensor_func.expressions:
             if isinstance(expr, exp.EQ):
                  k = expr.this.name if hasattr(expr.this, 'name') else expr.this.this.this
                  v = self.walk(expr.expression) # Use walk to handle variable refs like df_optimizable_w
                  kwargs[k] = v
             elif isinstance(expr, exp.Literal):
                  args.append(str(expr.this))
        
        args_str = ", ".join(args)
        
        # Prepare parameters for pp.parameter
        shape_tuple = f"({args_str},)" if len(args) == 1 else f"({args_str})"
        
        if tensor_func.name.upper() == "TENSOR":
            # Original Tensor Logic
            init_kwargs = [f"shape={shape_tuple}"]
            if 'dtype' in kwargs: init_kwargs.append(f"dtype={kwargs['dtype']}")
            if 'init' in kwargs: init_kwargs.append(f"init={kwargs['init']}")
            if 'target' in kwargs: init_kwargs.append(f"target={kwargs['target']}")
            init_kwargs.append(f"optimized={optimized}")
            if inplace: init_kwargs.append(f"inplace=True")
            
            # Link parameter to existing registered table if it exists
            init_val = node.args.get("init_val")
            val_str = None
            if init_val:
                val_str = self.walk(init_val)
            elif 'init_df' in kwargs:
                val_str = kwargs['init_df']
            elif 'init_val' in kwargs:
                val_str = kwargs['init_val']
                
            if val_str:
                raw_val = val_str.strip("'").strip('"')
                if raw_val.startswith("get_table('") and raw_val.endswith("')"):
                    raw_val = raw_val[11:-2]
                elif raw_val.startswith('get_table("') and raw_val.endswith('")'):
                    raw_val = raw_val[11:-2]
                    
                init_kwargs.append(f"init_df='{raw_val}'")
                self.lines.append(f"if '{raw_val}' not in ctx.hash_table:")
                self.lines.append(f"    ctx.hash_table['{raw_val}'] = get_table('{raw_val}')")
            else:
                init_kwargs.append(f"init_df='{alias}' if '{alias}' in param_dict else None")
            
            init_kwargs_str = ", ".join(init_kwargs)
            self.lines.append(f"{p_name}.{alias} = pp.parameter(ctx, '{alias}', {init_kwargs_str})")
        else:
            # Module Logic (e.g., Linear, Conv2d)
            module_name = tensor_func.name
            init_kwargs = [f"'{module_name}'"]
            if args:
                init_kwargs.extend(args)
            for k, v in kwargs.items():
                if k not in ['init_val', 'init_df']:
                    init_kwargs.append(f"{k}={v}")
            init_kwargs.append(f"optimized={optimized}")
            if inplace: init_kwargs.append(f"inplace=True")
            
            # Link parameter to existing registered table if it exists
            init_val = node.args.get("init_val")
            val_str = None
            if init_val:
                val_str = self.walk(init_val)
            elif 'init_df' in kwargs:
                val_str = kwargs['init_df']
            elif 'init_val' in kwargs:
                val_str = kwargs['init_val']
                
            if val_str:
                raw_val = val_str.strip("'").strip('"')
                if raw_val.startswith("get_table('") and raw_val.endswith("')"):
                    raw_val = raw_val[11:-2]
                elif raw_val.startswith('get_table("') and raw_val.endswith('")'):
                    raw_val = raw_val[11:-2]
                    
                init_kwargs.append(f"init_df='{raw_val}'")
                self.lines.append(f"if '{raw_val}' not in ctx.hash_table:")
                self.lines.append(f"    ctx.hash_table['{raw_val}'] = get_table('{raw_val}')")
            else:
                init_kwargs.append(f"init_df='{alias}' if '{alias}' in param_dict else None")
            
            init_kwargs_str = ", ".join(init_kwargs)
            self.lines.append(f"{p_name}.{alias} = pp.module(ctx, '{alias}', {init_kwargs_str})")

        self.parameter_names[alias] = f"{p_name}.{alias}"

    def walk_dot_join(self, node: DotJoin, source_var=None):
        # We assume source_var is the left side of the dot join 
        # (the table it's joined to)
        # e.g. FROM src DOT JOIN weights w ON (a,b) MATCH (wa,wb)
        other_table_name = node.this.name
        res_var = self.get_unique_id('df')
        
        on_left = [f"'{c.name}'" for c in getattr(node.args.get("on"), "expressions", [])]
        on_right = [f"'{c.name}'" for c in getattr(node.args.get("match"), "expressions", [])]
        
        fx_str = "None"
        method_expr = node.args.get("method")
        
        if method_expr:
             # Find all unique columns used inside the method expression
             # to build the lambda arguments, preserving order.
             cols = list(dict.fromkeys(c.name for c in method_expr.find_all(exp.Column)))
             lambda_args = ", ".join(cols) if cols else "x, y"
             
             # Evaluate the method body with "lambda" scope so it outputs column names raw
             body_code = self.walk(method_expr, source_var="lambda")
             fx_str = f"lambda {lambda_args}: {body_code}"
             
        
        args = [
            f"get_table('{other_table_name}')" if other_table_name not in self.cte_names else other_table_name,
            f"fx={fx_str}",
            f"on_left=[{', '.join(on_left)}]",
            f"on_right=[{', '.join(on_right)}]"
        ]
        
        left_source = source_var if source_var and source_var != "lambda" else "None"
        self.lines.append(f"{res_var} = {left_source}.dot_join({', '.join(args)})")
        
        alias = node.args.get("alias")
        if alias:
             alias_name = alias.name
             self.lines.append(f"{res_var} = ({res_var}).rename('{alias_name}')")
             
        return res_var

    def walk_subquery(self, node: exp.Subquery, source_var=None):
        return self.walk(node.this, source_var)

    def walk_union(self, node: exp.Union, source_var=None):
        left_var = self.walk(node.left, source_var)
        right_var = self.walk(node.right, source_var)
        res_var = self.get_unique_id("df_union")
        self.lines.append(f"{res_var} = {left_var}.union({right_var})")
        return res_var

    def walk_except(self, node: exp.Except, source_var=None):
        left_var = self.walk(node.left, source_var)
        right_var = self.walk(node.right, source_var)
        res_var = self.get_unique_id("df_except")
        self.lines.append(f"{res_var} = {left_var}.except_({right_var}, on={left_var}.cols)")
        return res_var

    def walk_join(self, node: exp.Join, source_var=None):
        right_table = node.this
        right_table_var = self.walk(right_table, source_var)
        on_node = node.args.get("on")
        
        left_on = []
        right_on = []
        
        is_pure_eq = True
        if on_node:
             if isinstance(on_node, exp.EQ):
                  pass
             elif isinstance(on_node, exp.And):
                  for part in on_node.expressions:
                       if not isinstance(part, exp.EQ):
                            is_pure_eq = False
                            break
             else:
                  is_pure_eq = False
        else:
             is_pure_eq = False
             
        if is_pure_eq and on_node:
             if isinstance(on_node, exp.EQ):
                  left_on.append(on_node.left.name if hasattr(on_node.left, "name") else self.walk(on_node.left, source_var))
                  right_on.append(on_node.right.name if hasattr(on_node.right, "name") else self.walk(on_node.right, source_var))
             elif isinstance(on_node, exp.And):
                  for part in on_node.find_all(exp.EQ):
                       left_on.append(part.left.name if hasattr(part.left, "name") else self.walk(part.left, source_var))
                       right_on.append(part.right.name if hasattr(part.right, "name") else self.walk(part.right, source_var))
        
        how = (node.args.get("side") or node.args.get("kind") or "inner").lower()
        if how == "full":
            how = "outer"
        res_var = self.get_unique_id("df")
        
        if is_pure_eq and on_node:
             l_on_str = repr(left_on)
             r_on_str = repr(right_on)
             self.lines.append(f"{res_var} = {source_var}.merge({right_table_var}, how='{how}', left_on={l_on_str}, right_on={r_on_str})")
        else:
             self.lines.append(f"{res_var} = {source_var}.merge({right_table_var}, how='{how}', left_on=[], right_on=[])")
             if on_node:
                  condition_var = self.walk(on_node, source_var=res_var)
                  res_var_filtered = self.get_unique_id("df")
                  self.lines.append(f"{res_var_filtered} = {res_var}.filter_rows({condition_var})")
                  res_var = res_var_filtered
        
        # UPDATE SOURCE TABLES
        if isinstance(right_table, exp.Table):
             self.source_tables.add(right_table.name)
             if right_table.alias:
                  self.source_tables.add(right_table.alias)

        alias = node.args.get("alias")
        if alias:
             alias_name = alias.name
             self.lines.append(f"{res_var} = ({res_var}).rename('{alias_name}')")
             self.source_tables.add(alias_name)
             
        return res_var

    def walk_anonymous(self, node: exp.Anonymous, source_var: str) -> str:
        """Transpiles anonymous function calls, delegating to plugin registry if a custom op is registered."""
        func_name = node.this
        args = []
        for a in node.expressions:
            if isinstance(a, exp.EQ):
                k = a.this.name if hasattr(a.this, 'name') else str(a.this)
                v = self.walk(a.expression, source_var)
                args.append(f"{k}={v}")
            elif isinstance(a, exp.Column) and (source_var is None or source_var == "None"):
                args.append(f"get_table('{a.name}')")
            else:
                args.append(self.walk(a, source_var))

        # Phase 9: Handle dynamically registered UDF/UDAF/UDTF
        fn_meta = self.param_dict.get(func_name) or self.param_dict.get(func_name.lower()) or self.param_dict.get(func_name.upper())
        udf_type = getattr(fn_meta, 'udf_type', None)
        if udf_type == 'udtf':
            res = self.get_unique_id('udtf')
            self.lines.append(f"{res} = _udtf_dispatch('{func_name}', {', '.join(args)})")
            return res
        elif udf_type in ('udf', 'udaf'):
            res = self.get_unique_id(udf_type)
            self.lines.append(f"{res} = {func_name}({', '.join(args)})")
            return res

        if func_name.upper() == "IF":
            res = self.get_unique_id('if')
            cond, a, b = args
            self.lines.append(f"{res} = {cond}.case_when([({cond}, {a})], default={b})")
            return res

        if func_name.upper() == "EMBEDOF":
            res = self.get_unique_id('embed')
            self.lines.append(f"{res} = {args[0]}.get_embedding()")
            return res
            
        if func_name.upper() == "INTDICTOF":
            res = self.get_unique_id('intdict')
            self.lines.append(f"{res} = {args[0]}.get_int_tensor()")
            return res

        if func_name.upper() == "FEATURES":
            res = self.get_unique_id('fn')
            arg_str = args[0] if args else (source_var if source_var and source_var not in ["None", "lambda"] else "get_table('df_features')")
            self.lines.append(f"{res} = features({arg_str})")
            return res

        # Symbolic functions provided by the execution template (case-insensitive)
        if func_name.upper() in _SYMBOLIC_FUNCS:
            res = self.get_unique_id('fn')
            self.lines.append(f"{res} = {func_name.lower()}({', '.join(args)})")
            return res

        # Check plugin registry first
        if ops.is_registered(func_name):
            entry = ops.get(func_name)
            res = self.get_unique_id('cop')
            if entry.get('codegen'):
                # Use inline codegen template if provided
                code = entry['codegen'].format(target=res, args=args)
                self.lines.append(code)
            else:
                # Emit a generic custom_op call that the runtime resolves
                args_str = ', '.join(args)
                self.lines.append(f"{res} = {args[0]}.custom_op('{func_name.upper()}', [{args_str}])")
            return res

        # Handle lazy initializers
        if func_name.lower() in ['xavier', 'kaiming', 'zeros', 'ones', 'randn']:
            res = self.get_unique_id('fn')
            self.lines.append(f"{res} = pp.{func_name.lower()}({', '.join(args)})")
            return res

        # Fallback: raw function call emission
        res = self.get_unique_id('fn')
        self.lines.append(f"{res} = {func_name}({', '.join(args)})")
        return res

    def walk_search(self, node: exp.Search, source_var=None):
        target_name = node.this.name if hasattr(node.this, 'name') else str(node.this)
        target_table = f"get_table('{target_name}')"
        args = [target_table]

        for k, v in node.args.items():
            if k == 'this' or v is None:
                continue
            if isinstance(v, exp.EQ):
                key = v.this.name if hasattr(v.this, 'name') else str(v.this)
                val = self.walk(v.expression, source_var)
                args.append(f"{key}={val}")
            elif isinstance(v, exp.Expression):
                args.append(self.walk(v, source_var))

        for e in getattr(node, 'expressions', []):
            if isinstance(e, exp.EQ):
                key = e.this.name if hasattr(e.this, 'name') else str(e.this)
                val = self.walk(e.expression, source_var)
                args.append(f"{key}={val}")
            elif isinstance(e, exp.Expression):
                args.append(self.walk(e, source_var))

        res = self.get_unique_id('search')
        self.lines.append(f"{res} = _udtf_dispatch('search', {', '.join(args)})")
        return res

    def _generate_fuzzy_shape(self, shape_node, learnable, source_var):
        func_name = shape_node.name.upper()
        if func_name in ["TRAPMF", "TRIMF", "GAUSSMF", "GBELL", "SIGMOID"]:
            func_name = f"pp.{func_name}"
        args = []
        for e in shape_node.expressions:
            if isinstance(e, exp.EQ):
                args.append(f"{e.this.name}={self.walk(e.expression, source_var)}")
            else:
                args.append(self.walk(e, source_var))
        if learnable:
            args.append("learnable=True")
        return f"{func_name}({', '.join(args)})"

    def walk_fuzzysetdef(self, node: FuzzySetDef, source_var: str) -> str:
        table_name = node.this.name
        set_name = node.args["name"].name
        learnable = bool(node.args.get("learnable"))
        
        shape_code = self._generate_fuzzy_shape(node.args["shape"], learnable, source_var)
        
        res_var = self.get_unique_id('fuzzyset')
        self.lines.append(f"{res_var} = {shape_code}")
        self.lines.append(f"if not hasattr(param_dict['_sql_ctx'], 'fuzzy_sets'): param_dict['_sql_ctx'].fuzzy_sets = {{}}")
        self.lines.append(f"if '{table_name}' not in param_dict['_sql_ctx'].fuzzy_sets: param_dict['_sql_ctx'].fuzzy_sets['{table_name}'] = {{}}")
        self.lines.append(f"param_dict['_sql_ctx'].fuzzy_sets['{table_name}']['{set_name}'] = {res_var}")
        return res_var

    def walk_ganfismacro(self, node: GanfisMacro, source_var: str) -> str:
        when_exprs = []
        then_exprs = []
        for rule in node.args["rules"]:
            w = self.walk(rule.args["when_expr"], source_var)
            
            # Extract RHS of THEN assignment if it's an EQ node (e.g. risk = high)
            then_expr = rule.args["then_expr"]
            if isinstance(then_expr, exp.EQ):
                t = self.walk(then_expr.expression, source_var)
            else:
                t = self.walk(then_expr, source_var)
                
            when_exprs.append(w)
            then_exprs.append(t)
            
        w_tensor = f"symbolic_cat([{', '.join(when_exprs)}], dim=1)"
        f_tensor = f"symbolic_cat([{', '.join(then_exprs)}], dim=1)"
        
        norm_func = node.args["norm_func"]
        norm_type = norm_func.this.lower()
        kwargs_strs = []
        for k in norm_func.expressions:
            if isinstance(k, exp.EQ) or (hasattr(k, "key") and k.__class__.__name__ == "PropertyEQ"):
                if isinstance(k, exp.EQ):
                    kw_key = k.this.name if hasattr(k.this, "name") else str(k.this)
                    kw_val = self.walk(k.expression, source_var)
                else:
                    kw_key = k.args.get('this').name if hasattr(k.args.get('this'), "name") else str(k.args.get('this'))
                    kw_val = self.walk(k.args.get('expression'), source_var)
                kwargs_strs.append(f"{kw_key}={kw_val}")
            else:
                kwargs_strs.append(self.walk(k, source_var))
        kwargs_joined = ", ".join(kwargs_strs)
        
        if kwargs_joined:
            norm_str = f"{norm_type}({w_tensor}, {kwargs_joined})"
        else:
            norm_str = f"{norm_type}({w_tensor})"
            
        return f"wtaver({norm_str}, {f_tensor})"

    def walk_fuzzysetcte(self, node: FuzzySetCTE, source_var: str) -> str:
        self.lines.append(f"if not hasattr(param_dict['_sql_ctx'], '_local_fuzzy_sets'): param_dict['_sql_ctx']._local_fuzzy_sets = {{}}")
        for item in node.expressions:
            set_name = item.this.name if hasattr(item.this, 'name') else str(item.this).strip("'").strip('"')
            learnable = bool(item.args.get("learnable"))
            shape_code = self._generate_fuzzy_shape(item.args["shape"], learnable, source_var)
            var_name = self.get_unique_id('fuzzyset')
            self.lines.append(f"{var_name} = {shape_code}")
            self.lines.append(f"param_dict['_sql_ctx']._local_fuzzy_sets['{set_name}'] = {var_name}")
        return "None"

    def walk_fuzzysetbinding(self, node: FuzzySetBinding, source_var: str) -> str:
        return "None"

    def _walk_fuzzy_match(self, node: exp.Expression, source_var: str, negate: bool = False, is_similar: bool = False) -> str:
        left = self.walk(node.left if is_similar else node.this, source_var)
        right_expr = node.right if is_similar else node.expression
        set_name = right_expr.name if hasattr(right_expr, "name") else str(right_expr).strip("'").strip('"')
        
        bindings_code = "{}"
        bindings = node.args.get("bindings")
        if bindings:
             bindings_dict = []
             for item in bindings.expressions:
                 sn = item.this.name if hasattr(item.this, 'name') else str(item.this).strip("'").strip('"')
                 sh = self._generate_fuzzy_shape(item.args["shape"], bool(item.args.get("learnable")), source_var)
                 bindings_dict.append(f"'{sn}': {sh}")
             bindings_code = "{" + ", ".join(bindings_dict) + "}"
        
        table_name_code = "None"
        if is_similar:
             if isinstance(node.left, exp.Column) and node.left.args.get("table"):
                 table_name_code = f"'{node.left.args['table'].name}'"
        else:
             if isinstance(node.this, exp.Column) and node.this.args.get("table"):
                 table_name_code = f"'{node.this.args['table'].name}'"
             
        res_var = self.get_unique_id('fuzzy')
        self.lines.append(f"{res_var} = param_dict['_sql_ctx'].evaluate_fuzzy_set({left}, '{set_name}', {table_name_code}, {bindings_code})")
        if negate:
            res_var2 = self.get_unique_id('fuzzy_not')
            self.lines.append(f"{res_var2} = {res_var}.fuzzy_not()")
            return res_var2
        return res_var

    def walk_similar(self, node: exp.Expression, source_var: str) -> str:
        """Transpiles the IS SIMILAR TO AST node into a PyTorch-Pandas .similar() operation."""
        target = self.walk(node.right, source_var)
        base = self.walk(node.left, source_var)
        
        weight_node = node.args.get("weight")
        context_node = node.args.get("context")
        thresh_node = node.args.get("treshold")
        
        kwargs = []
        if weight_node:
            kwargs.append(f"weight={self.walk(weight_node, source_var)}")
        if context_node:
            c_args = []
            lang = context_node.args.get("language")
            if lang: c_args.append(f"language={lang.name}")
            mod = context_node.args.get("model")
            if mod: c_args.append(f"model={mod.name}")
            kwargs.append(f"context='{', '.join(c_args)}'")
        if thresh_node:
            hard = thresh_node.args.get("hard")
            val = self.walk(thresh_node.this, source_var)
            if hard:
                kwargs.append(f"hard_threshold={val}")
            
        kwargs_str = ", ".join(kwargs)
        res_var = self.get_unique_id('sim')
        args_str = f"{target}"
        if kwargs_str:
            args_str += f", {kwargs_str}"
            
        self.lines.append(f"{res_var} = {base}.similar({args_str})")
        return res_var

    def walk_match_recognize(self, node: exp.MatchRecognize, source_var: str) -> str:
        raise NotImplementedError("MATCH_RECOGNIZE is not supported.")

    def walk_around(self, node: exp.Expression, source_var: str) -> str:
        """Transpiles the IS AROUND AST node into a PyTorch-Pandas .around() operation."""
        base = self.walk(node.this, source_var)
        expr = node.expression
        
        if type(expr).__name__ == 'CronFString':
            raw_str = expr.this.name.strip("'").strip('"')
            target = repr(raw_str)
            
            kwargs_pairs = []
            for col in expr.expressions:
                transpiled_col = self.walk(col, source_var)
                kwargs_pairs.append(f"'{col.name}': {transpiled_col}")
                
            kwargs_str = ", ".join(kwargs_pairs)
            res_var = self.get_unique_id('around')
            self.lines.append(f"{res_var} = {base}.around({target}, fstr_kwargs={{{kwargs_str}}})")
        elif isinstance(expr, (exp.Column, exp.Identifier, exp.Literal)):
            raw_str = expr.name.strip("'").strip('"')
            target = repr(raw_str)
            res_var = self.get_unique_id('around')
            self.lines.append(f"{res_var} = {base}.around({target})")
        else:
            target = self.walk(expr, source_var)
            res_var = self.get_unique_id('around')
            self.lines.append(f"{res_var} = {base}.around({target})")
            
        return res_var

    def walk_fuzzy_is(self, node: exp.Expression, source_var: str) -> str:
        return self._walk_fuzzy_match(node, source_var, negate=False)

    def walk_fuzzy_is_not(self, node: exp.Expression, source_var: str) -> str:
        return self._walk_fuzzy_match(node, source_var, negate=True)

    def walk_equivalent(self, node: exp.Expression, source_var: str) -> str:
        target = self.walk(node.expression, source_var)
        base = self.walk(node.this, source_var)
        res_var = self.get_unique_id('equivalent')
        self.lines.append(f"{res_var} = ({base} == {target})")
        return res_var

    def walk_implies(self, node: exp.Expression, source_var: str) -> str:
        target = self.walk(node.expression, source_var)
        base = self.walk(node.this, source_var)
        res_var = self.get_unique_id('implies')
        self.lines.append(f"{res_var} = (~{base} | {target})")
        return res_var

    def walk_column(self, node: exp.Column, source_var: str) -> str:
        # Check for wildcard projection like x.* or *
        if node.name == "*" or isinstance(getattr(node, 'this', None), exp.Star):
            if node.args.get("table"):
                table = node.args["table"].name
                if table in getattr(self, 'table_map', {}):
                    return self.table_map[table]
                if source_var and source_var not in ["None", "lambda"]:
                    return source_var
                return table
            if source_var and source_var not in ["None", "lambda"]:
                return source_var
            return "df_features"

        # Check if it has a table prefix (e.g. users.id)
        if node.args.get("table"):
            table = node.args["table"].name
            
            # Check if this table is actually a struct that has been sliced
            if hasattr(self, 'struct_slices') and table in self.struct_slices:
                if node.name in self.struct_slices[table]:
                    start, end = self.struct_slices[table][node.name]
                    table_var = self.table_map.get(table, table)
                    return f"{table_var}[..., {start}:{end}]"
            
            # If source_var is active (e.g., after JOIN or WHERE), we try to use it 
            # to preserve filtering and joins, but fallback to base table if column missing.
            if source_var and source_var not in ["None", "lambda"]:
                 return f"({source_var}['{node.name}'] if hasattr({source_var}, 'cols') and '{node.name}' in {source_var}.cols else {table}['{node.name}'])"
            
            if table in self.table_map:
                table = self.table_map[table]
            return f"{table}['{node.name}']"
            
        # Check if it's a known parameter
        if node.name in self.parameter_names:
             p_str = self.parameter_names[node.name]
             if "." in p_str:
                 p_name, param_name = p_str.split(".", 1)
                 return f"{p_name}['{param_name}']"
             return p_str

        if node.name in self.param_dict or node.name in getattr(self, 'table_map', {}):
             # If it's the main table we are iterating on, return source_var
             if source_var and source_var not in ["None", "lambda"] and getattr(self, 'table_map', {}).get(node.name) == source_var:
                 return source_var
             # If it's a known table alias/name
             if node.name in getattr(self, 'table_map', {}):
                 return getattr(self, 'table_map')[node.name]
             # Otherwise it's an external parameter, so fetch it directly
             return f"get_table('{node.name}')"

        if source_var and source_var not in ["None", "lambda"]:
             return f"{source_var}['{node.name}']"
             
        if source_var == "lambda":
             return node.name

        # Check if it's a known CTE (unqualified)
        if node.name in self.cte_names or node.name in self.param_dict:
             return node.name

        if source_var and source_var not in ["None", "lambda"]:
             # Unqualified column, use current relation
             return f"{source_var}['{node.name}']"
             
        return f"'{node.name}'"

    def walk_dot(self, node: exp.Dot, source_var=None):
        if isinstance(node.expression, exp.Anonymous):
            caller = self.walk(node.this, source_var)
            func_name = node.expression.this
            
            # Support things like `p.fc1(x.*)` or `p.fc1(x)`
            args = []
            for arg in node.expression.expressions:
                # Check for Star inside Column
                if isinstance(arg, exp.Column) and isinstance(arg.this, exp.Star):
                    # `x.*` means pass the whole DataFrame `x`
                    table_name = arg.table
                    if not table_name:
                        # Fallback to source_var if it's just `.*`
                        table_var = source_var
                    else:
                        table_var = self.table_map.get(table_name, table_name)
                    args.append(table_var)
                else:
                    args.append(self.walk(arg, source_var))
                    
            args_str = ", ".join(args)
            res_var = self.get_unique_id('module_out')
            # Assuming caller (like `p.fc1`) is a ModuleNode mapped to Python function
            self.lines.append(f"{res_var} = {caller}.{func_name}({args_str})")
            return res_var
        
        # Default fallback
        left = self.walk(node.this, source_var)
        right = self.walk(node.expression, source_var)
        
        table_name = getattr(node.this, "name", None)
        if table_name and hasattr(self, 'struct_slices') and table_name in self.struct_slices:
            col_name = getattr(node.expression, "name", right)
            if col_name in self.struct_slices[table_name]:
                start, end = self.struct_slices[table_name][col_name]
                table_var = self.table_map.get(table_name, table_name)
                return f"{table_var}[..., {start}:{end}]"
                
        return f"{left}.{right}"

    def walk_cast(self, node: exp.Cast, source_var=None):
        if node.to.this == exp.DataType.Type.STRUCT:
            target_name = getattr(node.this, "name", None)
            if not target_name:
                target_name = self.walk(node.this, source_var)
            
            if not hasattr(self, 'struct_slices'):
                self.struct_slices = {}
            
            target_var = self.walk(node.this, source_var)
            if target_name in self.struct_slices:
                return target_var
                
            self.struct_slices[target_name] = {}
            
            fields = []
            total_size = 0
                
            for coldef in node.to.expressions:
                name = coldef.name
                size_exprs = coldef.kind.expressions
                size = size_exprs[0].this if size_exprs and len(size_exprs) > 0 else 1
                if hasattr(size, 'name'):
                    size = size.name
                size = int(size)
                
                self.struct_slices[target_name][name] = (total_size, total_size + size)
                total_size += size
                
            # Emit static shape validation code for PyTorch runtime
            self.lines.append(f"# Struct size validation for {target_name}")
            self.lines.append(f"if hasattr({target_var}, 'cols'):")
            self.lines.append(f"    if len({target_var}.cols) != {total_size}:")
            self.lines.append(f"        raise ValueError(f\"Schema validation error: {target_name} has {{len({target_var}.cols)}} features, but STRUCT expects {total_size} features.\")")
            
            return target_var
            
        # Handle basic scalar casting for UrsinaSQL Types
        target_type_str = ""
        if hasattr(node.to, "this") and hasattr(node.to.this, "value"):
            if node.to.this == exp.DataType.Type.USERDEFINED and node.to.args.get("kind"):
                target_type_str = str(node.to.args.get("kind")).upper()
            else:
                target_type_str = str(node.to.this.value).upper()
        elif hasattr(node.to, "name"):
            target_type_str = str(node.to.name).upper()
        
        # Strip @pytorch backend suffix if present
        if target_type_str.endswith("@PYTORCH"):
            target_type_str = target_type_str.replace("@PYTORCH", "")
            
        inner_var = self.walk(node.this, source_var)
        type_mapping = {
            "FLOAT": "torch.float32",
            "FLOAT16": "torch.float16",
            "FLOAT32": "torch.float32",
            "FLOAT64": "torch.float64",
            "INT": "torch.int32",
            "INTEGER": "torch.int32",
            "INT8": "torch.int8",
            "TINYINT": "torch.int8",
            "INT16": "torch.int16",
            "SMALLINT": "torch.int16",
            "INT32": "torch.int32",
            "INT64": "torch.int64",
            "BIGINT": "torch.int64",
            "BOOL": "torch.bool",
            "BOOLEAN": "torch.bool",
            "SHORT": "torch.int16",
            "LONG": "torch.int64",
            "HALF": "torch.float16",
            "DOUBLE": "torch.float64",
            "FLOAT8": "torch.float8_e4m3fn",
            "FLOAT8E4": "torch.float8_e4m3fn",
            "FLOAT8E5": "torch.float8_e5m2",
        }
        if target_type_str in type_mapping:
             res_var = self.get_unique_id("cast")
             mapped_type = type_mapping[target_type_str]
             self.lines.append(f"{res_var} = {inner_var}.cast_to('{mapped_type}') if hasattr({inner_var}, 'cast_to') else {inner_var}")
             return res_var
        elif target_type_str == "FUZZYMV":
             res_var = self.get_unique_id("cast")
             self.lines.append(f"{res_var} = {inner_var}.cast_to('{target_type_str}') if hasattr({inner_var}, 'cast_to') else {inner_var}")
             return res_var

        # fallback
        return self.walk(node.this, source_var)


    def walk_case(self, node: exp.Case, source_var=None):
        cases = []
        for ifs in node.args.get("ifs", []):
            cond = self.walk(ifs.this, source_var)
            true_expr = self.walk(ifs.args.get("true"), source_var)
            cases.append(f"({cond}, {true_expr})")
            
        default_expr = "None"
        if node.args.get("default"):
            default_expr = self.walk(node.args.get("default"), source_var)
            
        res = self.get_unique_id('case')
        cond1 = cases[0].split(',')[0][1:]
        self.lines.append(f"{res} = {cond1}.case_when([{', '.join(cases)}], default={default_expr})")
        return res

    def walk_if(self, node: exp.If, source_var=None):
        cond = self.walk(node.this, source_var)
        true_expr = self.walk(node.args.get("true"), source_var)
        false_expr = self.walk(node.args.get("false"), source_var)
        res = self.get_unique_id('if')
        self.lines.append(f"{res} = {cond}.case_when([({cond}, {true_expr})], default={false_expr})")
        return res

    def walk_in(self, node: exp.In, source_var=None):
        this_var = self.walk(node.this, source_var)
        query = node.args.get("query")
        if query:
            query_var = self.walk(query, source_var)
            res = self.get_unique_id('in')
            self.lines.append(f"{res} = {this_var}.isin({query_var})")
            return res
        exprs = []
        for e in node.expressions:
            exprs.append(self.walk(e, source_var))
        if not exprs:
            return "False"
        res = self.get_unique_id('in')
        
        chained = f"({this_var} == {exprs[0]})"
        for ex in exprs[1:]:
            chained = f"({chained} | ({this_var} == {ex}))"
            
        self.lines.append(f"{res} = {this_var}.isin([{', '.join(exprs)}]) if hasattr({this_var}, 'isin') else {chained}")
        return res

    def walk_between(self, node: exp.Between, source_var=None):
        this_var = self.walk(node.this, source_var)
        lower = self.walk(node.args.get("low"), source_var)
        upper = self.walk(node.args.get("high"), source_var)
        res = self.get_unique_id('between')
        self.lines.append(f"{res} = ({this_var} >= {lower}) & ({this_var} <= {upper})")
        return res

    def walk_bracket(self, node: exp.Bracket, source_var=None):
        this_var = self.walk(node.this, source_var)
        idx = self.walk(node.expressions[0], source_var)
        res = self.get_unique_id('bracket')
        self.lines.append(f"{res} = {this_var}[..., {idx}] if hasattr({this_var}, 'shape') else {this_var}[{idx}]")
        return res

    def walk_struct(self, node: exp.Struct, source_var=None):
        pairs = []
        for e in node.expressions:
            if isinstance(e, exp.PropertyEQ):
                k = e.this.name if hasattr(e.this, 'name') else str(e.this)
                v = self.walk(e.expression, source_var)
                pairs.append(f"'{k}': {v}")
        res = self.get_unique_id('struct')
        self.lines.append(f"{res} = {{{', '.join(pairs)}}}")
        return res

    def walk_like(self, node: exp.Like, source_var=None):
        this_var = self.walk(node.this, source_var)
        pattern = self.walk(node.expression, source_var)
        is_negated = node.args.get("negate", False)
        prefix = 'not_like' if is_negated else 'like'
        res = self.get_unique_id(prefix)
        self.lines.append(f"{res} = {this_var}.{prefix}({pattern})")
        return res

    def walk_ilike(self, node: exp.ILike, source_var=None):
        this_var = self.walk(node.this, source_var)
        pattern = self.walk(node.expression, source_var)
        is_negated = node.args.get("negate", False)
        prefix = 'not_ilike' if is_negated else 'ilike'
        res = self.get_unique_id(prefix)
        self.lines.append(f"{res} = {this_var}.{prefix}({pattern})")
        return res

    def walk_regexp_like(self, node: exp.RegexpLike, source_var=None):
        this_var = self.walk(node.this, source_var)
        pattern = self.walk(node.expression, source_var)
        is_negated = node.args.get("negate", False)
        prefix = 'not_regexp_like' if is_negated else 'regexp_like'
        res = self.get_unique_id(prefix)
        self.lines.append(f"{res} = {this_var}.{prefix}({pattern})")
        return res

    def walk_regexp_ilike(self, node: exp.RegexpILike, source_var=None):
        this_var = self.walk(node.this, source_var)
        pattern = self.walk(node.expression, source_var)
        # ILIKE equivalent for regex
        # Note: regexp_ilike doesn't have a not_regexp_ilike method directly (we just use not_regexp_like with case_sensitive=False)
        is_negated = node.args.get("negate", False)
        if is_negated:
            prefix = 'not_regexp_like'
            res = self.get_unique_id(prefix)
            self.lines.append(f"{res} = {this_var}.{prefix}({pattern}, case_sensitive=False)")
        else:
            prefix = 'regexp_ilike'
            res = self.get_unique_id(prefix)
            self.lines.append(f"{res} = {this_var}.{prefix}({pattern})")
        return res

    def walk_escape(self, node: exp.Escape, source_var=None):
        like_node = node.this
        this_var = self.walk(like_node.this, source_var)
        pattern = self.walk(like_node.expression, source_var)
        escape_char = self.walk(node.expression, source_var)
        res = self.get_unique_id('like_escape')
        self.lines.append(f"{res} = {this_var}.like({pattern}, escape_char={escape_char})")
        return res


    def walk_case(self, node: exp.Case, source_var=None):
        cases = []
        for ifs in node.args.get("ifs", []):
            cond = self.walk(ifs.this, source_var)
            true_expr = self.walk(ifs.args.get("true"), source_var)
            cases.append(f"({cond}, {true_expr})")
            
        default_expr = "None"
        if node.args.get("default"):
            default_expr = self.walk(node.args.get("default"), source_var)
            
        res = self.get_unique_id('case')
        # We need a dataframe to call case_when, so we can use source_var
        # If source_var is None, we assume cases[0][0] has case_when
        cond1 = cases[0].split(',')[0][1:]
        self.lines.append(f"{res} = {cond1}.case_when([{', '.join(cases)}], default={default_expr})")
        return res

    def walk_if(self, node: exp.If, source_var=None):
        cond = self.walk(node.this, source_var)
        true_expr = self.walk(node.args.get("true"), source_var)
        false_expr = self.walk(node.args.get("false"), source_var)
        res = self.get_unique_id('if')
        self.lines.append(f"{res} = {cond}.case_when([({cond}, {true_expr})], default={false_expr})")
        return res

    def walk_in(self, node: exp.In, source_var=None):
        this_var = self.walk(node.this, source_var)
        query = node.args.get("query")
        if query:
            # Subquery IN
            query_var = self.walk(query, source_var)
            res = self.get_unique_id('in')
            self.lines.append(f"{res} = {this_var}.isin({query_var})")
            return res
        exprs = []
        for e in node.expressions:
            exprs.append(self.walk(e, source_var))
        if not exprs:
            return "False"
        res = self.get_unique_id('in')
        
        # We need to wrap strings in quotes if they are raw variables.
        # But wait, self.walk(e) for literals returns the unquoted string if I didn't fix walk_literal.
        # So we should ensure walk_literal returns quoted strings for strings!
        
        chained = f"({this_var} == {exprs[0]})"
        for ex in exprs[1:]:
            chained = f"({chained} | ({this_var} == {ex}))"
            
        self.lines.append(f"{res} = {this_var}.isin([{', '.join(exprs)}]) if hasattr({this_var}, 'isin') else {chained}")
        return res

    def walk_between(self, node: exp.Between, source_var=None):
        this_var = self.walk(node.this, source_var)
        lower = self.walk(node.args.get("low"), source_var)
        upper = self.walk(node.args.get("high"), source_var)
        res = self.get_unique_id('between')
        self.lines.append(f"{res} = ({this_var} >= {lower}) & ({this_var} <= {upper})")
        return res

    def _build_template(self, run_code_str, result_var):
        import jinja2
        import os
        template_dir = os.path.join(os.path.dirname(__file__), "ursinasql_templates")
        loaders = []
        if os.path.isdir(template_dir):
            loaders.append(jinja2.FileSystemLoader(template_dir))
        try:
            loaders.append(jinja2.PackageLoader("ursina_sql", "ursinasql_templates"))
        except Exception:
            pass
        loader = jinja2.ChoiceLoader(loaders) if loaders else jinja2.FileSystemLoader(template_dir)
        env = jinja2.Environment(loader=loader)
        template = env.get_template("execute_template.py.j2")
        return template.render(
            body_lines=run_code_str,
            result_var=result_var
        )
