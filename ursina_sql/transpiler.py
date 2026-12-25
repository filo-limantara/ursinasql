from __future__ import annotations
import sqlglot
from sqlglot import exp
import textwrap
from .ursinasqlv2 import UrsinaSQL, ConfigBlock, OptimizedTable, WithParameters, ParameterDecl, SingleParameter, DotJoin, SoftJoin, SoftWhere, SoftIf, SoftCase, Similar, Around, Matmul, OptimizedModifier, FuzzyIS, FuzzyIsNot, Equivalent, Iff, Implies, FuzzyAnd, FuzzyOr, XOR, FuzzySetDef, FuzzySetCTE, FuzzySetBinding, FuzzySetItem, GanfisMacro, CronFString, WithPattern, NotTrue, NotFalse
from . import ops
from .fol_types import parse_logic_mode
from typing import Dict, Any, Union

__version__ = "0.7.0-beta"

import logging
logger = logging.getLogger(__name__)

_SYMBOLIC_FUNCS = {
    'CROSS_ENTROPY', 'SPARSE_CROSS_ENTROPY', 'ONE_HOT', 'ONEHOT', 'BCE_WITH_LOGITS_LOSS', 'BCE_LOSS', 'MSE_LOSS', 'RELU', 'SIGMOID', 'TANH',
    'SOFTMAX', 'ENTMAX', 'ENTMAX15', 'ENTMAX_ELASTIC', 'ELASTIC_ENTMAX', 'SOFT_IF', 'SOFT_CASE', 'SOFT_IF_BLEND', 'SOFT_CASE_BLEND',
    'SOFT_MIN', 'SOFT_MAX', 'MATMUL', 'MEAN', 'SIMILARITY', 'COSINE_SIMILARITY',
    'STOP_GRAD', 'GRAD_REVERSE', 'GRAD',
    'PINV', 'SOLVE', 'CHOLESKY', 'EIGH', 'EIGH_VALS', 'EIGH_VECS',
    'LOGDET', 'DET', 'TRANSPOSE', 'TRACE', 'DIAG', 'EYE',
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
        self.resolved_param_shapes = {}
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
            exp.Intersect: self.walk_intersect,
            exp.Subquery: self.walk_subquery,
            OptimizedModifier: self.walk_optimized_modifier,
            OptimizedTable: self.walk_optimized_table,
            DotJoin: self.walk_dot_join,
            SoftJoin: self.walk_soft_join,
            SoftIf: self.walk_soft_if,
            SoftCase: self.walk_soft_case,
            exp.Join: self.walk_join,
            exp.Table: self.walk_table,
            exp.Column: self.walk_column,
            exp.Star: lambda n, s: s,
            Similar: self.walk_similar,
            Around: self.walk_around,
            FuzzyIS: self.walk_fuzzy_is,
            FuzzyIsNot: self.walk_fuzzy_is_not,
            Equivalent: self.walk_equivalent,
            Iff: self.walk_equivalent,
            Implies: self.walk_implies,
            FuzzyAnd: self.walk_fuzzy_and,
            FuzzyOr: self.walk_fuzzy_or,
            FuzzySetDef: self.walk_fuzzysetdef,
            FuzzySetCTE: self.walk_fuzzysetcte,
            FuzzySetBinding: self.walk_fuzzysetbinding,
            GanfisMacro: self.walk_ganfismacro,
            WithPattern: self.walk_with_pattern,
            exp.Anonymous: self.walk_anonymous,
            exp.Window: self.walk_window,
            exp.Case: self.walk_case,
            exp.If: self.walk_if,
            exp.In: self.walk_in,
            exp.Between: self.walk_between,
            exp.Bracket: self.walk_bracket,
            exp.Slice: self.walk_slice,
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
            NotTrue: self.walk_not_true,
            NotFalse: self.walk_not_false,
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
            exp.Paren: lambda n, s: f"({self.walk(n.this, s)})",
            exp.Sum: lambda n, s: self.walk_group_agg(n, s, "sum", prefix="sum"),
            exp.Avg: lambda n, s: self.walk_group_agg(n, s, "mean", prefix="avg"),
            exp.Boolean: lambda n, s: str(n.this),
            exp.DPipe: self.walk_dpipe,
            exp.RawString: self.walk_rawstring,
            exp.ByteString: self.walk_bytestring,
        }
        if hasattr(exp, "Search"):
            self._walk_dispatch[exp.Search] = self.walk_search

        # Dynamic mapping for Math and Aggregate functions
        unary_math = {
            exp.Acos: "torch.acos", exp.Acosh: "torch.acosh", exp.Asin: "torch.asin",
            exp.Asinh: "torch.asinh", exp.Atan: "torch.atan", exp.Atanh: "torch.atanh",
            exp.Cos: "torch.cos", exp.Cosh: "torch.cosh", exp.Sin: "torch.sin",
            exp.Sinh: "torch.sinh", exp.Tan: "torch.tan", exp.Tanh: "tanh",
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
        self._walk_dispatch[exp.Min] = lambda n, s: self.walk_group_agg(n, s, "min", prefix="min")
        self._walk_dispatch[exp.Max] = lambda n, s: self.walk_group_agg(n, s, "max", prefix="max")
        self._walk_dispatch[exp.Count] = lambda n, s: self.walk_group_agg(n, s, "count", prefix="cnt")
        self._walk_dispatch[exp.Stddev] = lambda n, s: self.walk_group_agg(n, s, "std", prefix="std")
        self._walk_dispatch[exp.StddevPop] = lambda n, s: self.walk_group_agg(n, s, "std", extra_args="unbiased=False", prefix="std")
        self._walk_dispatch[exp.StddevSamp] = lambda n, s: self.walk_group_agg(n, s, "std", prefix="std")
        self._walk_dispatch[exp.Variance] = lambda n, s: self.walk_mapped_method(n, s, "var")
        self._walk_dispatch[exp.VariancePop] = lambda n, s: self.walk_mapped_method(n, s, "var", "unbiased=False")
        self._walk_dispatch[exp.ArraySum] = lambda n, s: self.walk_mapped_method(n, s, "sum")
        
        # Advanced (No-arg functions)
        self._walk_dispatch[exp.Pi] = lambda n, s: self.walk_mapped_constant("3.141592653589793")
        self._walk_dispatch[exp.Rand] = lambda n, s: self.walk_mapped_constant("torch.rand(1).item()")

        # Quantiles / Percentiles / Median
        self._walk_dispatch[exp.PercentileCont] = lambda n, s: self.walk_quantile_agg(n.this, n.args.get("expression"), s)
        self._walk_dispatch[exp.PercentileDisc] = lambda n, s: self.walk_quantile_agg(n.this, n.args.get("expression"), s)
        self._walk_dispatch[exp.Quantile] = lambda n, s: self.walk_quantile_agg(n.this, n.args.get("quantile"), s)
        self._walk_dispatch[exp.ApproxQuantile] = lambda n, s: self.walk_quantile_agg(n.this, n.args.get("quantile"), s)
        if hasattr(exp, "Median"):
            self._walk_dispatch[exp.Median] = lambda n, s: self.walk_quantile_agg(n.this, None, s)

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
        if source_var == "lambda":
            if func_name == "torch.abs":
                return f"abs({inner})"
            if func_name == "tanh":
                return f"torch.tanh({inner})"
            return f"{func_name}({inner})"
        res_var = self.get_unique_id('op')
        self.lines.append(f"{res_var} = {func_name}({inner})")
        return res_var

    def walk_mapped_binary(self, node, source_var, func_name):
        a = self.walk(node.this, source_var)
        b = self.walk(node.expression, source_var)
        if source_var == "lambda":
            if func_name == "torch.pow":
                return f"({a} ** {b})"
            return f"{func_name}({a}, {b})"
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

    def walk_group_agg(self, node: exp.Expression, source_var: str, method_name: str, extra_args: str = "", prefix: str = "agg") -> str:
        """Emit grouped or ungrouped aggregation calls consistently."""
        if method_name == "count" and (node.this is None or isinstance(node.this, (exp.Star, exp.Literal))):
            inner = f"{source_var}[[{source_var}.cols[0]]]"
        else:
            inner = self.walk(node.this, source_var)
        res = self.get_unique_id(prefix)
        if getattr(self, 'current_group_by', None):
            self.lines.append(f"{res} = {inner}.groupby({self.current_group_by}).{method_name}()")
        else:
            args_str = f"({extra_args})" if extra_args else "()"
            self.lines.append(f"{res} = ({inner}).{method_name}{args_str}")
        return res

    def walk_quantile_agg(self, target_node: exp.Expression, q_node: exp.Expression, source_var: str) -> str:
        """Emit grouped or ungrouped quantile/percentile/median calls consistently."""
        inner = self.walk(target_node, source_var)
        q_str = self.walk(q_node, source_var) if q_node is not None else "0.5"
        res = self.get_unique_id("qtl")
        if getattr(self, 'current_group_by', None):
            self.lines.append(f"{res} = {inner}.groupby({self.current_group_by}).quantile({q_str})")
        else:
            self.lines.append(f"{res} = ({inner}).quantile({q_str})")
        return res

    def walk_sum(self, node: exp.Sum, source_var: str) -> str:
        return self.walk_group_agg(node, source_var, "sum", prefix="sum")

    def walk_avg(self, node: exp.Avg, source_var: str) -> str:
        return self.walk_group_agg(node, source_var, "mean", prefix="avg")
    def get_unique_id(self, prefix="df_var"):
        self._counter += 1
        return f"{prefix}_{self._counter}"

    def generate(self, sql: str) -> str:
        import re
        _q_parts = re.split(r"('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", sql)
        for _qi in range(0, len(_q_parts), 2):
            _q_parts[_qi] = re.sub(r'([a-zA-Z0-9_])\^([a-zA-Z0-9_])', r'\1_\2', _q_parts[_qi])
        sql = "".join(_q_parts)
        ast_list = sqlglot.parse(sql, dialect=UrsinaSQL)
        if not ast_list:
            return self._build_template("", "None")
            
        ast_root = ast_list[0]

        # Phase 2c: Total-Core Lowering (Pure Differentiable Macros & Bounded Recursion)
        from .total_core_lowering import lower_total_core
        ast_root = lower_total_core(ast_root, query_str=sql)

        # SEMANTIC RESOLUTION & STATIC SHAPE INFERENCE
        from .shape_inference import ShapeInferenceVisitor, SemanticResolutionVisitor
        
        semantic_visitor = SemanticResolutionVisitor(self.param_dict, sql)
        semantic_visitor.validate(ast_root)
        
        shape_visitor = ShapeInferenceVisitor(self.param_dict, sql)
        shape_visitor.infer(ast_root)
        self.resolved_param_shapes = shape_visitor.resolved_param_shapes

        # AST LINEAGE TRACKING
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
        _mode_early = str(self._config_params.get('model_mode', '')).strip().strip("'\"").lower()
        self._is_train_or_param_query = (
            _mode_early in ('train', 'compile')
            or any(isinstance(_n, (WithParameters, OptimizedTable, SoftJoin, SoftWhere)) for _n in ast_root.walk())
        )
            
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
        mode_raw = str(self._config_params.get('model_mode', '')).strip().strip("'\"").lower()
        is_training = mode_raw == 'train'
        is_compile_only = mode_raw == 'compile'
        if is_training or is_compile_only:
            loss_id_str = self._config_params.get('loss_id') or self._config_params.get('loss_var_name')
            
            if not loss_id_str or loss_id_str == 'None':
                raise ValueError("Fatal Error: 'loss_id' is mandatory in the config block when model_mode is 'train' or 'compile'.")
                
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
            opt_lower = str(optimizer).strip().strip("'\"").lower()
            weight_decay_val = self._config_params.get('weight_decay', None)
            if weight_decay_val is not None:
                weight_decay_arg = f", weight_decay={weight_decay_val}"
            elif opt_lower == 'adamw' and 'weight_decay' not in str(optimizer_args_str):
                weight_decay_arg = ", weight_decay=1e-4"
            else:
                weight_decay_arg = ""

            extra_spec_args = []
            grad_clip_val = self._config_params.get('grad_clip', None)
            if grad_clip_val is not None:
                gc_token = str(grad_clip_val).strip().strip("'\"").lower()
                if gc_token in ('none', 'null', 'false', 'off', ''):
                    extra_spec_args.append(", grad_clip=None")
                else:
                    gc_float = float(gc_token)
                    if not (0.0 <= gc_float < float('inf')):
                        raise ValueError(f"Invalid grad_clip config value: {grad_clip_val!r}")
                    extra_spec_args.append(f", grad_clip={gc_float}")

            lr_scheduler_val = self._config_params.get('lr_scheduler', None)
            if lr_scheduler_val is not None:
                sched_token = str(lr_scheduler_val).strip().strip("'\"").lower()
                extra_spec_args.append(f", lr_scheduler={sched_token!r}")

            auto_minibatch_val = self._config_params.get('auto_minibatch', None)
            if auto_minibatch_val is not None:
                if isinstance(auto_minibatch_val, bool):
                    amb_flag = auto_minibatch_val
                else:
                    amb_flag = str(auto_minibatch_val).strip().strip("'\"").lower() in ('true', '1', 'yes', 'on')
                extra_spec_args.append(f", auto_minibatch={amb_flag}")

            extra_spec_str = "".join(extra_spec_args)
            self.lines.append(f"{spec_var} = ps.TrainingSpec(lr={lr}, epochs={epochs}, optimizer={optimizer}, optimizer_args={optimizer_args_str}, batch_size={batch_size}, loss_var_name=actual_loss_id, use_fabric={use_fabric}{compile_model_arg}{weight_decay_arg}{extra_spec_str})")
            auto_scale_val = self._config_params.get('auto_scale', None)
            if auto_scale_val is not None:
                auto_scale = False if str(auto_scale_val).lower() in ('false', '0', "'false'", '"false"') else True
                auto_scale_arg = f", auto_scale={auto_scale}"
            else:
                auto_scale_arg = ""
            weight_norm_val = self._config_params.get('weight_norm', None)
            if weight_norm_val is not None:
                weight_norm = False if str(weight_norm_val).lower() in ('false', '0', "'false'", '"false"') else True
                weight_norm_arg = f", weight_norm={weight_norm}"
            elif opt_lower == 'adamw':
                weight_norm_arg = ", weight_norm=False"
            else:
                weight_norm_arg = ""
            class_weight_val = self._config_params.get('class_weight', None)
            if class_weight_val is not None:
                cw_str = str(class_weight_val).strip().strip("'\"").lower()
                class_weight_arg = f", class_weight={cw_str!r}"
            else:
                class_weight_arg = ""
            self.lines.append(f"{model_class_var} = ps.pytorch_compile({result_var}, classtype='classifier', loss_var_name=actual_loss_id{auto_scale_arg}{weight_norm_arg}{class_weight_arg})")
            self.lines.append(f"{model_instance_var} = {model_class_var}(init_data=ctx.hash_table, training_spec={spec_var})")
            if is_training:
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
        elif getattr(node, "__class__", None) and node.__class__.__name__ == "SoftJoin":
            return self.walk_soft_join(node, source_var)
        elif getattr(node, "__class__", None) and node.__class__.__name__ == "SoftIf":
            return self.walk_soft_if(node, source_var)
        elif getattr(node, "__class__", None) and node.__class__.__name__ == "SoftCase":
            return self.walk_soft_case(node, source_var)
            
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
            raw_func_name = node.this.this
            resolved_func_name = None
            for k in (raw_func_name, str(raw_func_name).lower(), str(raw_func_name).upper()):
                if k in self.param_dict:
                    resolved_func_name = k
                    break
            if not resolved_func_name and hasattr(self.param_dict.get('_sql_ctx'), 'functions'):
                ctx_funcs = self.param_dict['_sql_ctx'].functions
                for k in (raw_func_name, str(raw_func_name).lower(), str(raw_func_name).upper()):
                    if k in ctx_funcs:
                        resolved_func_name = k
                        break
            effective_func = resolved_func_name if resolved_func_name else raw_func_name
            fn_meta = self.param_dict.get(effective_func)
            if fn_meta is None and hasattr(self.param_dict.get('_sql_ctx'), 'functions'):
                fn_meta = self.param_dict['_sql_ctx'].functions.get(effective_func)
            if getattr(fn_meta, 'udf_type', None) == 'udwf':
                args = [self.walk(a, source_var) for a in node.this.expressions]
                res = self.get_unique_id('udwf')
                self.lines.append(f"{res} = {effective_func}({', '.join(args)})")
                return res
                
        inner_node = node.this
        partition_by = node.args.get("partition_by") or []
        order_node = node.args.get("order")
        is_supported_win = isinstance(
            inner_node,
            (exp.RowNumber, exp.Rank, exp.DenseRank, exp.Lag, exp.Lead,
             exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Count, exp.Stddev, exp.Variance),
        )
        if is_supported_win:
            part_vars = [self.walk(p, source_var) for p in partition_by]
            order_vars = []
            order_asc = []
            if order_node is not None:
                for oe in order_node.expressions:
                    order_vars.append(self.walk(oe.this, source_var))
                    order_asc.append(not (oe.args.get("desc") is True))
            res = self.get_unique_id("win")
            win_chain = f"{source_var}.partition_by([{', '.join(part_vars)}])" if part_vars else f"{source_var}.partition_by([])"
            if order_vars:
                win_chain = f"{win_chain}.order_by([{', '.join(order_vars)}], ascending={order_asc})"
            if isinstance(inner_node, exp.RowNumber):
                self.lines.append(f"{res} = {win_chain}.row_number()")
            elif isinstance(inner_node, exp.Rank):
                self.lines.append(f"{res} = {win_chain}.rank()")
            elif isinstance(inner_node, exp.DenseRank):
                self.lines.append(f"{res} = {win_chain}.dense_rank()")
            elif isinstance(inner_node, (exp.Lag, exp.Lead)):
                tgt = self.walk(inner_node.this, source_var)
                off_n = inner_node.args.get("offset")
                off_val = int(off_n.this) if (off_n is not None and hasattr(off_n, "this")) else 1
                def_n = inner_node.args.get("default")
                fv_str = self.walk(def_n, source_var) if def_n is not None else "float('nan')"
                meth = "lag" if isinstance(inner_node, exp.Lag) else "lead"
                self.lines.append(f"{res} = {win_chain}.{meth}({tgt}, offset={off_val}, fill_value={fv_str})")
            elif isinstance(inner_node, exp.Count):
                if inner_node.this is None or isinstance(inner_node.this, (exp.Star, exp.Literal)):
                    self.lines.append(f"{res} = {win_chain}.count()")
                else:
                    tgt = self.walk(inner_node.this, source_var)
                    self.lines.append(f"{res} = {win_chain}.count({tgt})")
            else:
                tgt = self.walk(inner_node.this, source_var)
                meth_map = {
                    exp.Sum: "sum", exp.Avg: "mean", exp.Min: "min",
                    exp.Max: "max", exp.Stddev: "std", exp.Variance: "var",
                }
                self.lines.append(f"{res} = {win_chain}.{meth_map[type(inner_node)]}({tgt})")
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
        mode = (
            self._get_fol_logic_mode()
            if "logic_mode" in getattr(self, "_config_params", {})
            else "GODEL"
        )
        op_name = f"FOL_AND_{mode}" if op == "&" else f"FOL_OR_{mode}"
        res = self.get_unique_id("and" if op == "&" else "or")
        self.lines.append(f"{res} = _ops.dispatch_fol_binary('{op_name}', {a}, {b})")
        return res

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
        if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
            this_var = self.walk(inner.this, source_var)
            res = self.get_unique_id('is_not_null')
            self.lines.append(f"{res} = {this_var}.is_not_null()")
            return res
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
        self.lines.append(f"{res} = _ops.dispatch_fol_unary('FOL_NOT', {a})")
        return res

    def _is_three_valued_null(self) -> bool:
        raw = str(getattr(self, "_config_params", {}).get("three_valued_null", "False")).strip().strip("'\"").lower()
        return raw in ("true", "1", "yes", "on")

    def walk_not_true(self, node: NotTrue, source_var=None):
        a = self.walk(node.this, source_var)
        if source_var == "lambda":
            return f"(not {a})"
        tvl = self._is_three_valued_null()
        res = self.get_unique_id('nt')
        self.lines.append(f"{res} = _ops.dispatch_fol_not_true({a}, three_valued_null={tvl})")
        return res

    def walk_not_false(self, node: NotFalse, source_var=None):
        a = self.walk(node.this, source_var)
        if source_var == "lambda":
            return f"({a})"
        tvl = self._is_three_valued_null()
        res = self.get_unique_id('nf')
        self.lines.append(f"{res} = _ops.dispatch_fol_not_false({a}, three_valued_null={tvl})")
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
        if isinstance(node.this, exp.Literal) and node.this.is_number:
            return f"(-{node.this.name})"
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
        is_all_unqualified_columns = all(
            isinstance(e, exp.Column) and not e.args.get("table")
            for e in node.expressions
        )
        if is_all_unqualified_columns and source_var and source_var not in ["None", "lambda"]:
            cols = [f"'{e.name}'" for e in node.expressions]
            return f"{source_var}[[{', '.join(cols)}]]"

        cols = [self.walk(e, source_var) for e in node.expressions]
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
             
        prev_select_node = getattr(self, '_active_select_node', None)
        self._active_select_node = node
        joins = node.args.get("joins", [])
        try:
            for join in joins:
                 source_var = self.walk(join, source_var)
        finally:
            self._active_select_node = prev_select_node
        
        prev_soft_weight_var = getattr(self, 'soft_weight_var', None)
        where = node.args.get("where")
        if where:
             prev_source = source_var
             if prev_source == "None":
                 cols = list(where.this.find_all(exp.Column))
                 if cols:
                     t_name = cols[0].args.get("table").name if cols[0].args.get("table") else cols[0].name
                     if t_name:
                         prev_source = self.table_map.get(t_name, t_name)
             if isinstance(where, SoftWhere) or (getattr(where, "__class__", None) and where.__class__.__name__ == "SoftWhere"):
                 gate_var = self._to_soft_prob(where.this, prev_source if source_var == "None" else source_var)
                 self.soft_weight_var = gate_var
                 grp_node = node.args.get("group")
                 preserve_cols = sorted({c.name for c in grp_node.find_all(exp.Column)}) if grp_node else []
                 preserve_arg = f", preserve_cols={repr(preserve_cols)}" if preserve_cols else ""
                 if prev_source != "None":
                     source_var = self.get_unique_id("df")
                     self.lines.append(f"{source_var} = {prev_source}.soft_filter({gate_var}{preserve_arg})")
             else:
                 condition = self.walk(where.this, source_var)
                 source_var = self.get_unique_id("df")
                 _is_diff_where = bool(where.this.find(Around))
                 if not getattr(self, '_is_train_or_param_query', False) and not _is_diff_where and prev_source != "None":
                     self.lines.append(f"{source_var} = {prev_source}.filter_rows({condition})")
                 else:
                     self.lines.append(f"{source_var} = {prev_source}[{condition}]")

        group = node.args.get("group")
        prev_group_by = self.current_group_by
        group_cols = []
        if group:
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

        is_passthrough_domain_op = (
            len(node.expressions) == 1
            and isinstance(node.expressions[0], exp.Anonymous)
            and str(node.expressions[0].this).strip().upper() in ("FOL_ASSERT_DOMAIN", "FOL_FILTER_DOMAIN", "FOL_QUANT_PAIRS")
        )
        if len(col_vars) == 1 and (col_vars[0] == source_var or is_passthrough_domain_op):
             res_var = col_vars[0]
        else:
             res_var = self.get_unique_id("res")
             data_dict_str = ", ".join([f"'{name}': {var}" for name, var in zip(col_names, col_vars)])
             self.lines.append(f"{res_var} = build_select_df({{{data_dict_str}}}, ctx)")

        having = node.args.get("having")
        having_cond = None
        if having:
             has_agg_in_having = bool(list(having.this.find_all(exp.AggFunc)))
             if has_agg_in_having and group:
                 having_cond = self.walk(having.this, source_var)
             else:
                 having_cond = self.walk(having.this, res_var)
             new_res_var = self.get_unique_id("res")
             if not getattr(self, '_is_train_or_param_query', False):
                 self.lines.append(f"{new_res_var} = {res_var}.filter_rows({having_cond})")
             else:
                 self.lines.append(f"{new_res_var} = {res_var}[{having_cond}]")
             res_var = new_res_var

        self.current_group_by = prev_group_by

        if group and not getattr(self, '_is_train_or_param_query', False):
             if having_cond is not None:
                 filt_keys = []
                 for gk in group_cols:
                     fgk = self.get_unique_id("gk")
                     self.lines.append(f"{fgk} = {gk}.filter_rows({having_cond})")
                     filt_keys.append(fgk)
                 keys_expr = f"[{', '.join(filt_keys)}]"
             else:
                 keys_expr = f"[{', '.join(group_cols)}]"
             col_res_var = self.get_unique_id("res")
             self.lines.append(f"{col_res_var} = {res_var}.collapse_by_keys({keys_expr})")
             res_var = col_res_var

        order = node.args.get("order")
        if order:
             order_cols = []
             desc_flags = []
             for expr in order.expressions:
                 target_expr = expr.this
                 if isinstance(target_expr, exp.Column) and target_expr.name in col_names:
                     c_name = target_expr.name
                     c_idx = col_names.index(c_name)
                     order_cols.append(
                         f"({repr(c_name)} if hasattr({res_var}, 'cols') and {repr(c_name)} in {res_var}.cols "
                         f"else ({res_var}.cols[{c_idx}] if hasattr({res_var}, 'cols') and {c_idx} < len({res_var}.cols) else {repr(c_name)}))"
                     )
                 else:
                     order_cols.append(self.walk(target_expr, res_var))
                 is_desc = expr.args.get("desc") is True
                 desc_flags.append(is_desc)
             new_res_var = self.get_unique_id("res")
             asc_list = [not d for d in desc_flags]
             self.lines.append(f"{new_res_var} = {res_var}.sort_values([{', '.join(order_cols)}], ascending={asc_list}) if hasattr({res_var}, 'sort_values') else {res_var}")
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
             
        self.soft_weight_var = prev_soft_weight_var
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
            elif param.__class__.__name__ == "FuzzySetCTE":
                 self.walk_fuzzysetcte(param, source_var)
                 
        for cte in node.expressions:
            if isinstance(cte, exp.CTE):
                cte_res = self.walk(cte.this, source_var)
                self.lines.append(f"{cte.alias} = {cte_res}")
                self.cte_names.add(cte.alias)
                self.table_map[cte.alias] = cte.alias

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
        
        from .auto_shape import is_auto_dim_expr
        from .shape_inference import UrsinasCompilerError, get_node_span

        resolved_shape = self.resolved_param_shapes.get((p_name, alias))
        if resolved_shape is None:
            resolved_shape = self.resolved_param_shapes.get(("p", alias))

        tensor_func = node.this
        args = []
        kwargs = {}
        dim_idx = 0
        for expr in tensor_func.expressions:
             if isinstance(expr, exp.EQ):
                  k = expr.this.name if hasattr(expr.this, 'name') else expr.this.this.this
                  v = self.walk(expr.expression) # Use walk to handle variable refs like df_optimizable_w
                  kwargs[k] = v
             elif isinstance(expr, exp.Literal):
                  args.append(str(expr.this))
                  dim_idx += 1
             elif is_auto_dim_expr(expr):
                  if resolved_shape is None or dim_idx >= len(resolved_shape):
                      l, s, e = get_node_span(node)
                      raise UrsinasCompilerError(
                          f"Cannot infer 'auto' dimension {dim_idx} of parameter '{p_name}.{alias}'.",
                          None, l, s, e
                      )
                  args.append(str(resolved_shape[dim_idx]))
                  dim_idx += 1
        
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
        saved_table_map = dict(self.table_map)
        try:
            return self.walk(node.this, source_var)
        finally:
            self.table_map = saved_table_map

    def walk_union(self, node: exp.Union, source_var=None):
        left_var = self.walk(node.left, source_var)
        right_var = self.walk(node.right, source_var)
        res_var = self.get_unique_id("df_union")
        if node.args.get("distinct", False):
            self.lines.append(f"{res_var} = {left_var}.union({right_var}).distinct()")
        else:
            self.lines.append(f"{res_var} = {left_var}.union({right_var})")
        return res_var

    def walk_except(self, node: exp.Except, source_var=None):
        left_var = self.walk(node.left, source_var)
        right_var = self.walk(node.right, source_var)
        res_var = self.get_unique_id("df_except")
        self.lines.append(f"{res_var} = {left_var}.except_({right_var}, on={left_var}.cols)")
        return res_var

    def walk_intersect(self, node: exp.Intersect, source_var=None):
        left_var = self.walk(node.left, source_var)
        right_var = self.walk(node.right, source_var)
        res_var = self.get_unique_id("df_intersect")
        self.lines.append(f"{res_var} = {left_var}.intersect({right_var})")
        return res_var

    def walk_join(self, node: exp.Join, source_var=None):
        right_table = node.this
        right_table_var = self.walk(right_table, source_var)
        on_node = node.args.get("on")

        def _collect_eq_conjuncts(expr):
            while isinstance(expr, exp.Paren):
                expr = expr.this
            if isinstance(expr, exp.EQ):
                return [expr]
            if isinstance(expr, exp.And):
                lhs = _collect_eq_conjuncts(expr.left)
                rhs = _collect_eq_conjuncts(expr.right)
                if lhs is None or rhs is None:
                    return None
                return lhs + rhs
            return None

        eq_parts = _collect_eq_conjuncts(on_node) if on_node is not None else None
        is_pure_eq = bool(eq_parts)

        method = (node.args.get("method") or "").upper()
        if method in ("ANTI_OUTER", "EXCLUSIVE"):
            how = "anti_outer"
        else:
            side = (node.args.get("side") or "").lower()
            kind = (node.args.get("kind") or "").lower()
            if kind == "outer" and not side:
                raise ValueError(
                    "Bare OUTER JOIN is ambiguous; use LEFT OUTER JOIN, RIGHT OUTER JOIN, FULL OUTER JOIN, ANTI OUTER JOIN, or EXCLUSIVE JOIN."
                )
            how = side or kind or "inner"
            if how == "full":
                how = "outer"
        right_alias = ""
        if isinstance(right_table, exp.Table):
            right_alias = right_table.alias or right_table.name
        elif node.args.get("alias"):
            right_alias = node.args["alias"].name

        right_ref_names = set()
        if right_alias:
            right_ref_names.add(right_alias)
        if isinstance(right_table, exp.Table) and right_table.name and not right_table.alias:
            right_ref_names.add(right_table.name)

        def _refs_right(expr):
            tbls = {c.table for c in expr.find_all(exp.Column) if c.table}
            return bool(tbls) and bool(right_ref_names) and tbls.issubset(right_ref_names)

        suffix_arg = f", suffixes=('', '_{right_alias}')" if right_alias else ""
        res_var = self.get_unique_id("df")

        if how == "inner" and is_pure_eq and on_node is not None and bool(node.args.get("fol_exact_m2m")):
            l_key_exprs = []
            r_key_exprs = []
            for part in eq_parts:
                if _refs_right(part.left) and not _refs_right(part.right):
                    l_expr, r_expr = part.right, part.left
                else:
                    l_expr, r_expr = part.left, part.right
                l_key_exprs.append(self.walk(l_expr, source_var))
                r_key_exprs.append(self.walk(r_expr, right_table_var))
            keys_arg = ", ".join(l_key_exprs + r_key_exprs)
            self.lines.append(
                f"{res_var} = _ops.dispatch_fol_inner_join({source_var}, {right_table_var}, {repr(right_alias)}, {keys_arg})"
            )
        elif is_pure_eq and on_node is not None:
            left_on = []
            right_on = []
            for part in eq_parts:
                if _refs_right(part.left) and not _refs_right(part.right):
                    l_expr, r_expr = part.right, part.left
                else:
                    l_expr, r_expr = part.left, part.right
                left_on.append(l_expr.name if hasattr(l_expr, "name") else self.walk(l_expr, source_var))
                right_on.append(r_expr.name if hasattr(r_expr, "name") else self.walk(r_expr, right_table_var))
            l_on_str = repr(left_on)
            r_on_str = repr(right_on)
            self.lines.append(f"{res_var} = {source_var}.merge({right_table_var}, how='{how}', left_on={l_on_str}, right_on={r_on_str}{suffix_arg})")
        else:
            self.lines.append(f"{res_var} = {source_var}.merge({right_table_var}, how='{how}', left_on=[], right_on=[]{suffix_arg})")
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

    @staticmethod
    def _is_static_num_literal(n) -> bool:
        while isinstance(n, (exp.Paren, exp.Neg)):
            n = n.this
        return isinstance(n, exp.Literal) and not n.is_string

    def _extract_soft_norm_args(self, node, source_var=None):
        raw_norm = node.args.get("norm")
        raw_str = (raw_norm.name if hasattr(raw_norm, "name") else str(raw_norm or "entmax15")).lower()
        norm_map = {
            "1.5entmax": "entmax15",
            "entmax": "entmax15",
            "entmax15": "entmax15",
            "softmax": "softmax",
            "quadratic_attention": "softmax",
            "elastic": "entmax_elastic",
            "entmax_elastic": "entmax_elastic",
            "elastic_entmax": "entmax_elastic",
        }
        norm_name = norm_map.get(raw_str, raw_str)
        coeff_node = node.args.get("coeff")
        if coeff_node is None:
            return norm_name, "None", "False"
        is_theta = "False" if self._is_static_num_literal(coeff_node) else "True"
        alpha_expr = self.walk(coeff_node, source_var)
        return norm_name, alpha_expr, is_theta

    def _to_soft_margin(self, expr, source_var=None) -> str:
        while isinstance(expr, exp.Paren):
            expr = expr.this
        if isinstance(expr, (exp.GT, exp.GTE)):
            l_v = self.walk(expr.this, source_var)
            r_v = self.walk(expr.expression, source_var)
            return f"({l_v} - {r_v})"
        if isinstance(expr, (exp.LT, exp.LTE)):
            l_v = self.walk(expr.this, source_var)
            r_v = self.walk(expr.expression, source_var)
            return f"({r_v} - {l_v})"
        if isinstance(expr, (exp.EQ, exp.NEQ)):
            l_v = self.walk(expr.this, source_var)
            r_v = self.walk(expr.expression, source_var)
            d_var = self.get_unique_id("sdiff")
            self.lines.append(f"{d_var} = ({l_v} - {r_v})")
            if isinstance(expr, exp.EQ):
                return f"(0.0 - ({d_var} * {d_var}))"
            return f"({d_var} * {d_var})"
        if isinstance(expr, exp.And):
            l_m = self._to_soft_margin(expr.this, source_var)
            r_m = self._to_soft_margin(expr.expression, source_var)
            return f"soft_min({l_m}, {r_m})"
        if isinstance(expr, exp.Or):
            l_m = self._to_soft_margin(expr.this, source_var)
            r_m = self._to_soft_margin(expr.expression, source_var)
            return f"soft_max({l_m}, {r_m})"
        if isinstance(expr, exp.Not):
            inner_m = self._to_soft_margin(expr.this, source_var)
            return f"(0.0 - ({inner_m}))"
        if isinstance(expr, exp.Boolean):
            return "10.0" if expr.this else "-10.0"
        return self.walk(expr, source_var)

    def _to_soft_prob(self, expr, source_var=None) -> str:
        while isinstance(expr, exp.Paren):
            expr = expr.this
        if isinstance(expr, exp.And):
            l_p = self._to_soft_prob(expr.this, source_var)
            r_p = self._to_soft_prob(expr.expression, source_var)
            return f"(({l_p}) * ({r_p}))"
        if isinstance(expr, exp.Or):
            pl = self.get_unique_id("sprob_l")
            pr = self.get_unique_id("sprob_r")
            self.lines.append(f"{pl} = {self._to_soft_prob(expr.this, source_var)}")
            self.lines.append(f"{pr} = {self._to_soft_prob(expr.expression, source_var)}")
            return f"(({pl}) + ({pr}) - (({pl}) * ({pr})))"
        if isinstance(expr, exp.Not):
            inner_p = self._to_soft_prob(expr.this, source_var)
            return f"(1.0 - ({inner_p}))"
        if isinstance(expr, exp.Boolean):
            return "1.0" if expr.this else "0.0"
        margin_v = self._to_soft_margin(expr, source_var)
        return f"sigmoid({margin_v})"

    def walk_soft_join(self, node: SoftJoin, source_var=None):
        norm_name, alpha_expr, is_theta_flag = self._extract_soft_norm_args(node, source_var)
        right_table = node.this
        right_table_var = self.walk(right_table, source_var)
        right_alias = ""
        right_names = set()
        if isinstance(right_table, exp.Table):
            right_alias = right_table.alias or right_table.name
            if right_table.alias:
                right_names.add(right_table.alias.lower())
            elif right_table.name:
                right_names.add(right_table.name.lower())
        elif node.args.get("alias"):
            right_alias = node.args["alias"].name
            right_names.add(right_alias.lower())

        def _refs_right_only(sub_expr) -> bool:
            cols = list(sub_expr.find_all(exp.Column))
            if not cols or not right_names:
                return False
            return all(
                bool(c.args.get("table")) and c.args["table"].name.lower() in right_names
                for c in cols
            )

        on_node = node.args.get("on")
        if on_node is None:
            raise ValueError(
                "SOFT JOIN requires an ON condition (e.g., ON a.emb = b.emb, ON similarity(a.emb, b.emb), or ON cosine_similarity(a.emb, b.emb))."
            )
        while isinstance(on_node, exp.Paren):
            on_node = on_node.this

        flat_on = list(on_node.flatten()) if isinstance(on_node, exp.And) else [on_node]
        if all(isinstance(part, exp.EQ) for part in flat_on):
            l_vars = []
            r_vars = []
            for part in flat_on:
                l_n, r_n = part.this, part.expression
                if _refs_right_only(l_n) and not _refs_right_only(r_n):
                    l_n, r_n = r_n, l_n
                l_vars.append(self.walk(l_n, source_var))
                r_vars.append(self.walk(r_n, right_table_var))
            l_keys_var = l_vars[0] if len(l_vars) == 1 else f"symbolic_cat([{', '.join(l_vars)}], dim=1)"
            r_keys_var = r_vars[0] if len(r_vars) == 1 else f"symbolic_cat([{', '.join(r_vars)}], dim=1)"
            metric = "neg_l2_sq"
        elif isinstance(on_node, exp.Anonymous) and on_node.this.lower() in ("similarity", "cosine_similarity"):
            fn_args = list(on_node.expressions or [])
            if len(fn_args) != 2:
                raise ValueError(f"SOFT JOIN ON {on_node.this}(...) expects 2 arguments, got {len(fn_args)}")
            l_n, r_n = fn_args[0], fn_args[1]
            if _refs_right_only(l_n) and not _refs_right_only(r_n):
                l_n, r_n = r_n, l_n
            l_keys_var = self.walk(l_n, source_var)
            r_keys_var = self.walk(r_n, right_table_var)
            metric = "dot" if on_node.this.lower() == "similarity" else "cosine"
        else:
            l_keys_var = self.walk(on_node, source_var)
            r_keys_var = "None"
            metric = "precomputed"

        raw_norm = node.args.get("norm")
        raw_norm_str = (raw_norm.name if hasattr(raw_norm, "name") else str(raw_norm or "entmax15")).lower()
        scale_by_dk = (raw_norm_str == "quadratic_attention")
        select_node = getattr(self, "_active_select_node", None)
        score_alias_node = node.args.get("score_alias")
        score_col_name = score_alias_node.name if score_alias_node is not None else None
        expose_score = score_col_name is not None
        blend_right = not expose_score
        if not expose_score and select_node is not None:
            proj_nodes = list(select_node.expressions or [])
            for extra_key in ("where", "group", "having", "order"):
                extra_n = select_node.args.get(extra_key)
                if extra_n is not None:
                    proj_nodes.append(extra_n)
            expose_score = any(
                c.name.lower() == "__score__"
                for pn in proj_nodes
                for c in pn.find_all(exp.Column)
            )
            if expose_score:
                score_col_name = "__score__"
                blend_right = False

        res_var = self.get_unique_id("df")
        alias_repr = repr(right_alias) if right_alias else "None"
        score_col_repr = repr(score_col_name) if score_col_name else "None"
        self.lines.append(
            f"{res_var} = {source_var}.soft_merge({right_table_var}, {l_keys_var}, right_keys={r_keys_var}, metric='{metric}', norm='{norm_name}', alpha={alpha_expr}, is_theta={is_theta_flag}, right_alias={alias_repr}, scale_by_dk={scale_by_dk}, expose_score={expose_score}, blend_right={blend_right}, score_col={score_col_repr})"
        )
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

    def walk_soft_if(self, node: SoftIf, source_var=None):
        prob_var = self._to_soft_prob(node.this, source_var)
        t_var = self.walk(node.args.get("true"), source_var)
        f_node = node.args.get("false")
        f_var = self.walk(f_node, source_var) if f_node is not None else "0.0"
        res_var = self.get_unique_id("sif")
        self.lines.append(f"{res_var} = soft_if_blend({prob_var}, {t_var}, {f_var}, is_margin=False)")
        return res_var

    def walk_soft_case(self, node: SoftCase, source_var=None):
        norm_name, alpha_expr, is_theta_flag = self._extract_soft_norm_args(node, source_var)
        cond_vars = []
        val_vars = []
        for w in node.args.get("ifs") or []:
            cond_vars.append(self._to_soft_margin(w.this, source_var))
            val_vars.append(self.walk(w.args.get("true"), source_var))
        default_node = node.args.get("default")
        if default_node is not None:
            cond_vars.append("0.0")
            val_vars.append(self.walk(default_node, source_var))
        elif len(cond_vars) == 1:
            cond_vars.append("0.0")
            val_vars.append("0.0")
        res_var = self.get_unique_id("scase")
        self.lines.append(
            f"{res_var} = soft_case_blend([{', '.join(cond_vars)}], [{', '.join(val_vars)}], norm='{norm_name}', alpha={alpha_expr}, is_theta={is_theta_flag})"
        )
        return res_var

    def walk_anonymous(self, node: exp.Anonymous, source_var: str) -> str:
        """Transpiles anonymous function calls, delegating to plugin registry if a custom op is registered."""
        func_name = node.this
        if str(func_name).upper() in (
            "FOL_TUPLE_IN",
            "FOL_EXISTS_CMP",
            "FOL_NON_EMPTY",
            "FOL_QUANT_PAIRS",
            "FOL_QUANT_AGG",
            "FOL_QUANT_GLOBAL",
            "FOL_CONST_MASK",
        ):
            fn_u = str(func_name).upper()

            def _resolve_tbl_arg(arg_n):
                if isinstance(arg_n, exp.Table):
                    if arg_n.name in self.cte_names:
                        return arg_n.name
                    if arg_n.name in self.table_map:
                        return self.table_map[arg_n.name]
                    return f"get_table('{arg_n.name}')"
                if arg_n is None or isinstance(arg_n, exp.Star):
                    return source_var
                return self.walk(arg_n, source_var)

            arg0 = node.expressions[0] if node.expressions else None
            rel_var = _resolve_tbl_arg(arg0)
            if fn_u == "FOL_NON_EMPTY":
                res = self.get_unique_id('nonempty')
                self.lines.append(f"{res} = _ops.dispatch_fol_non_empty({rel_var})")
                return res
            if fn_u == "FOL_CONST_MASK":
                flag_arg = self.walk(node.expressions[1], source_var)
                res = self.get_unique_id('qmask')
                self.lines.append(f"{res} = _ops.dispatch_fol_const_mask({rel_var}, {flag_arg})")
                return res
            if fn_u == "FOL_QUANT_PAIRS":
                outer_var = rel_var
                inner_var = _resolve_tbl_arg(node.expressions[1])
                o_pfx = self.walk(node.expressions[2], source_var)
                i_pfx = self.walk(node.expressions[3], source_var)
                ops_spec = self.walk(node.expressions[4], source_var)
                key_nodes = list(node.expressions[5:] if len(node.expressions) > 5 else [])
                half = len(key_nodes) // 2
                o_keys = [self.walk(kn, outer_var) for kn in key_nodes[:half]]
                i_keys = [self.walk(kn, inner_var) for kn in key_nodes[half:]]
                all_keys_str = ", ".join(o_keys + i_keys)
                res = self.get_unique_id('qpairs')
                if all_keys_str:
                    self.lines.append(
                        f"{res} = _ops.dispatch_fol_quant_pairs({outer_var}, {inner_var}, {o_pfx}, {i_pfx}, {ops_spec}, {all_keys_str})"
                    )
                else:
                    self.lines.append(
                        f"{res} = _ops.dispatch_fol_quant_pairs({outer_var}, {inner_var}, {o_pfx}, {i_pfx}, {ops_spec})"
                    )
                return res
            if fn_u in ("FOL_QUANT_AGG", "FOL_QUANT_GLOBAL"):
                outer_var = rel_var
                eval_var = _resolve_tbl_arg(node.expressions[1])
                rest_args = [self.walk(a, source_var) for a in node.expressions[2:]]
                disp = "dispatch_fol_quant_agg" if fn_u == "FOL_QUANT_AGG" else "dispatch_fol_quant_global"
                res = self.get_unique_id('qagg' if fn_u == "FOL_QUANT_AGG" else 'qglob')
                self.lines.append(f"{res} = _ops.{disp}({outer_var}, {eval_var}, {', '.join(rest_args)})")
                return res
            if fn_u == "FOL_EXISTS_CMP":
                ops_lit = self.walk(node.expressions[1], source_var)
                cmp_args = [self.walk(a, source_var) for a in node.expressions[2:]]
                res = self.get_unique_id('excmp')
                self.lines.append(f"{res} = _ops.dispatch_fol_exists_cmp({rel_var}, {ops_lit}, {', '.join(cmp_args)})")
                return res
            rel_args = [self.walk(a, source_var) for a in (node.expressions[1:] if len(node.expressions) > 1 else [])]
            res = self.get_unique_id('relin')
            self.lines.append(f"{res} = _ops.dispatch_fol_tuple_in({rel_var}, {', '.join(rel_args)})")
            return res

        _no_kwarg_eq = str(func_name).upper() in ("FOL_FILTER_DOMAIN", "FOL_ASSERT_DOMAIN", "FOL_DOMAIN_HINGE", "IF")
        args = []
        for a in node.expressions:
            if isinstance(a, exp.EQ) and not _no_kwarg_eq:
                k = a.this.name if hasattr(a.this, 'name') else str(a.this)
                v = self.walk(a.expression, source_var)
                args.append(f"{k}={v}")
            elif isinstance(a, exp.Column) and not a.args.get("table") and (source_var is None or source_var == "None"):
                args.append(f"get_table('{a.name}')")
            else:
                args.append(self.walk(a, source_var))

        # Phase 9: Handle dynamically registered UDF/UDAF/UDTF
        resolved_name = None
        for k in (func_name, str(func_name).lower(), str(func_name).upper()):
            if k in self.param_dict:
                resolved_name = k
                break
        if not resolved_name and hasattr(self.param_dict.get('_sql_ctx'), 'functions'):
            ctx_funcs = self.param_dict['_sql_ctx'].functions
            for k in (func_name, str(func_name).lower(), str(func_name).upper()):
                if k in ctx_funcs:
                    resolved_name = k
                    break
        effective_func = resolved_name if resolved_name else func_name
        fn_meta = self.param_dict.get(effective_func)
        if fn_meta is None and hasattr(self.param_dict.get('_sql_ctx'), 'functions'):
            fn_meta = self.param_dict['_sql_ctx'].functions.get(effective_func)
        udf_type = getattr(fn_meta, 'udf_type', None)
        if udf_type == 'udtf':
            res = self.get_unique_id('udtf')
            self.lines.append(f"{res} = _udtf_dispatch('{effective_func}', {', '.join(args)})")
            return res
        elif udf_type in ('udf', 'udaf'):
            res = self.get_unique_id(udf_type)
            self.lines.append(f"{res} = {effective_func}({', '.join(args)})")
            return res

        if func_name.upper() in ("PERCENTILE", "QUANTILE", "PERCENTILE_CONT", "PERCENTILE_DISC", "PERCENTILE_APPROX", "APPROX_QUANTILE"):
            target_arg = node.expressions[0] if node.expressions else None
            q_arg = node.expressions[1] if len(node.expressions) > 1 else None
            return self.walk_quantile_agg(target_arg, q_arg, source_var)

        if func_name.upper() == "MEDIAN":
            target_arg = node.expressions[0] if node.expressions else None
            return self.walk_quantile_agg(target_arg, None, source_var)

        if func_name.upper() == "SEARCH":
            return self.walk_search(node, source_var)

        if func_name.upper() == "IF":
            res = self.get_unique_id('if')
            cond, a, b = args
            cond_var = self.get_unique_id('cond')
            self.lines.append(f"{cond_var} = {cond}")
            self.lines.append(f"{res} = _ops.dispatch_fol_if({cond_var}, {a}, {b})")
            return res

        if func_name.upper() == "EMBEDOF":
            res = self.get_unique_id('embed')
            self.lines.append(f"{res} = {args[0]}.get_embedding()")
            return res
            
        if func_name.upper() == "INTDICTOF":
            res = self.get_unique_id('intdict')
            self.lines.append(f"{res} = {args[0]}.get_int_tensor()")
            return res

        if func_name.upper() in ("SCALE_VAL", "SCALE_SPREAD", "UNSCALE_VAL", "UNSCALE_SPREAD"):
            if len(args) != 2:
                raise ValueError(f"{func_name.upper()}(col, value) requires exactly 2 arguments, got {len(args)}")
            res = self.get_unique_id('st')
            self.lines.append(f"{res} = {args[0]}.scale_transform('{func_name.lower()}', {args[1]})")
            return res

        if func_name.upper() == "FEATURES":
            res = self.get_unique_id('fn')
            arg_str = args[0] if args else (source_var if source_var and source_var not in ["None", "lambda"] else "get_table('df_features')")
            self.lines.append(f"{res} = features({arg_str})")
            return res

        if func_name.upper() == "FOL_ASSERT_DOMAIN":
            res = self.get_unique_id('domchk')
            self.lines.append(
                f"{res} = _ops.dispatch_fol_assert_domain({args[0]}, {args[1]}, {args[2]}, {args[3]}, {args[4]})"
            )
            return res

        if func_name.upper() == "FOL_FILTER_DOMAIN":
            res = self.get_unique_id('domflt')
            self.lines.append(f"{res} = {args[0]}.filter_rows({args[1]})")
            return res

        if func_name.upper() == "FOL_DOMAIN_HINGE":
            res = self.get_unique_id('hinge')
            w_arg = args[3] if len(args) > 3 else "1.0"
            self.lines.append(f"{res} = _ops.dispatch_fol_domain_hinge({args[0]}, {args[1]}, {args[2]}, {w_arg})")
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

    def walk_search(self, node: "exp.Expression", source_var=None):
        if isinstance(node, exp.Anonymous):
            extra_exprs = list(getattr(node, 'expressions', []) or [])
            if not extra_exprs:
                raise ValueError("SEARCH() requires a target table argument")
            target_node = extra_exprs[0]
            extra_exprs = extra_exprs[1:]
        else:
            target_node = node.this
            extra_exprs = list(getattr(node, 'expressions', []) or [])

        target_name = target_node.name if hasattr(target_node, 'name') else str(target_node)
        target_table = f"get_table('{target_name}')"
        args = [target_table]

        for k, v in node.args.items():
            if k in ('this', 'expressions') or v is None:
                continue
            if isinstance(v, exp.EQ):
                key = v.this.name if hasattr(v.this, 'name') else str(v.this)
                val = self.walk(v.expression, source_var)
                args.append(f"{key}={val}")
            elif isinstance(v, exp.Expression):
                args.append(self.walk(v, source_var))

        for e in extra_exprs:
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
        args = []
        for e in shape_node.expressions:
            if isinstance(e, exp.EQ):
                args.append(f"{e.this.name}={self.walk(e.expression, source_var)}")
            else:
                args.append(self.walk(e, source_var))
        if func_name in ["TRAPMF", "TRIMF", "GAUSSMF", "GBELL", "SIGMOID"]:
            arg_str = ", ".join(args)
            if arg_str:
                return f"param_dict['_sql_ctx'].build_fuzzy_shape('{func_name}', {arg_str})"
            return f"param_dict['_sql_ctx'].build_fuzzy_shape('{func_name}')"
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
            self.lines.append(f"{res_var2} = _ops.dispatch_fol_unary('FOL_NOT', {res_var})")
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

    def _get_fol_logic_mode(self) -> str:
        raw = self._config_params.get("logic_mode")
        return parse_logic_mode(raw).value.upper()

    def walk_equivalent(self, node: exp.Expression, source_var: str) -> str:
        target = self.walk(node.expression, source_var)
        base = self.walk(node.this, source_var)
        op_name = f"FOL_IFF_{self._get_fol_logic_mode()}"
        res_var = self.get_unique_id('equivalent')
        self.lines.append(f"{res_var} = _ops.dispatch_fol_binary('{op_name}', {base}, {target})")
        return res_var

    def walk_implies(self, node: exp.Expression, source_var: str) -> str:
        target = self.walk(node.expression, source_var)
        base = self.walk(node.this, source_var)
        op_name = f"FOL_IMPLIES_{self._get_fol_logic_mode()}"
        res_var = self.get_unique_id('implies')
        self.lines.append(f"{res_var} = _ops.dispatch_fol_binary('{op_name}', {base}, {target})")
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
            # to preserve filtering and joins, checking alias-suffixed columns first
            # to disambiguate self-joins, and fallback to base table if column missing.
            if table in getattr(self, 'table_map', {}):
                table_var = self.table_map[table]
            elif table in getattr(self, 'param_dict', {}):
                table_var = f"get_table('{table}')"
            else:
                table_var = table
            if source_var and source_var not in ["None", "lambda"]:
                 tbl_suffix = table.lstrip("_") if table.startswith("_fol_") else table
                 suffixed = f"{node.name}_{tbl_suffix}"
                 return (
                     f"({source_var}['{suffixed}'] if hasattr({source_var}, 'cols') and '{suffixed}' in {source_var}.cols "
                     f"else ({source_var}['{node.name}'] if hasattr({source_var}, 'cols') and '{node.name}' in {source_var}.cols "
                     f"else {table_var}['{node.name}']))"
                 )
            
            return f"{table_var}['{node.name}']"
            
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

        if node.name.lower() == 'soft_weight' and getattr(self, 'soft_weight_var', None):
             sw_var = self.soft_weight_var
             if source_var and source_var not in ["None", "lambda"]:
                  return f"({source_var}['{node.name}'] if hasattr({source_var}, 'cols') and '{node.name}' in {source_var}.cols else {sw_var})"
             return sw_var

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

        fol_param = node.to.args.get("fol_param") if hasattr(node.to, "args") else None
        smooth_cmp_map = {
            exp.GT: "FOL_SMOOTH_GT",
            exp.GTE: "FOL_SMOOTH_GTE",
            exp.LT: "FOL_SMOOTH_LT",
            exp.LTE: "FOL_SMOOTH_LTE",
            exp.EQ: "FOL_SMOOTH_EQ",
            exp.NEQ: "FOL_SMOOTH_NEQ",
        }

        if target_type_str in ("FUZZY", "FUZZYMV") and fol_param is not None:
            expr_inner = node.this
            while isinstance(expr_inner, exp.Paren):
                expr_inner = expr_inner.this
            cmp_op = smooth_cmp_map.get(type(expr_inner))
            if cmp_op is not None:
                tau_val = float(fol_param)
                if tau_val <= 0.0:
                    raise ValueError(f"Smooth comparison temperature tau must be > 0, got {fol_param!r}.")
                lhs_var = self.walk(expr_inner.left, source_var)
                rhs_var = self.walk(expr_inner.right, source_var)
                res_var = self.get_unique_id("cast_smooth")
                self.lines.append(f"{res_var} = _ops.dispatch_fol_smooth_cmp('{cmp_op}', {lhs_var}, {rhs_var}, {tau_val})")
                return res_var

        inner_var = self.walk(node.this, source_var)
        if target_type_str == "FUZZY":
            res_var = self.get_unique_id("cast_fuzzy")
            self.lines.append(f"{res_var} = _ops.dispatch_fol_cast_fuzzy({inner_var})")
            return res_var
        elif target_type_str in ("BOOL", "BOOLEAN"):
            thr_arg = "None"
            if fol_param is not None:
                thr_arg = repr(float(fol_param))
            res_var = self.get_unique_id("cast_bool")
            self.lines.append(f"{res_var} = _ops.dispatch_fol_cast_bool({inner_var}, {thr_arg})")
            return res_var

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

        # Fallback: already walked once into inner_var (prevents double-walk!)
        return inner_var


    def walk_slice(self, node: exp.Slice, source_var=None):
        start = self.walk(node.this, source_var) if node.this is not None else ""
        stop = self.walk(node.expression, source_var) if node.expression is not None else ""
        step_node = node.args.get("step")
        step = self.walk(step_node, source_var) if step_node is not None else ""
        return f"{start}:{stop}:{step}" if step else f"{start}:{stop}"

    def walk_bracket(self, node: exp.Bracket, source_var=None):
        this_var = self.walk(node.this, source_var)
        exprs = node.expressions or []
        idx_parts = [self.walk(e, source_var) for e in exprs]
        idx_str = ", ".join(idx_parts)
        is_single_slice = len(exprs) == 1 and isinstance(exprs[0], exp.Slice)
        target_idx = f"..., {idx_str}" if is_single_slice else idx_str
        if source_var == "lambda":
            return f"{this_var}[{target_idx}]"
        res = self.get_unique_id('bracket')
        self.lines.append(f"{res} = {this_var}[{target_idx}]")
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

    def walk_with_pattern(self, node: WithPattern, source_var=None):
        from .fol_domains import validate_safe_regex
        pat_node = node.expression
        if isinstance(pat_node, exp.Literal) and pat_node.is_string:
            validate_safe_regex(str(pat_node.this))
        this_var = self.walk(node.this, source_var)
        pattern = self.walk(pat_node, source_var)
        raw_sens = node.args.get("sensitivity")
        sens_txt = raw_sens.this if isinstance(raw_sens, exp.Literal) else (raw_sens or "SENSITIVE")
        sens = str(sens_txt).strip().strip("'\"").upper()
        case_flag = "False" if sens == "INSENSITIVE" else "True"
        res = self.get_unique_id('wpat')
        self.lines.append(f"{res} = {this_var}.regexp_like({pattern}, case_sensitive={case_flag})")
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
        first_cond_var = None
        for ifs in node.args.get("ifs", []):
            cond = self.walk(ifs.this, source_var)
            cond_var = self.get_unique_id('cond')
            self.lines.append(f"{cond_var} = {cond}")
            if first_cond_var is None:
                first_cond_var = cond_var
            true_expr = self.walk(ifs.args.get("true"), source_var)
            cases.append(f"({cond_var}, {true_expr})")
            
        default_expr = "None"
        if node.args.get("default") is not None:
            default_expr = self.walk(node.args.get("default"), source_var)
            
        res = self.get_unique_id('case')
        self.lines.append(f"{res} = {first_cond_var}.case_when([{', '.join(cases)}], default={default_expr})")
        return res

    def walk_if(self, node: exp.If, source_var=None):
        cond = self.walk(node.this, source_var)
        cond_var = self.get_unique_id('cond')
        self.lines.append(f"{cond_var} = {cond}")
        true_expr = self.walk(node.args.get("true"), source_var)
        false_n = node.args.get("false")
        false_expr = self.walk(false_n, source_var) if false_n is not None else "0.0"
        res = self.get_unique_id('if')
        self.lines.append(f"{res} = _ops.dispatch_fol_if({cond_var}, {true_expr}, {false_expr})")
        return res

    def walk_in(self, node: exp.In, source_var=None):
        this_var = self.walk(node.this, source_var)
        query = node.args.get("query")
        if query:
            # Subquery IN
            query_var = self.walk(query, source_var)
            res = self.get_unique_id('in')
            self.lines.append(f"{res} = _ops.dispatch_fol_isin({this_var}, {query_var})")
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
