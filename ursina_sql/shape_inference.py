import sqlglot
from sqlglot import exp
from .ursinasqlv2 import UrsinaSQL, ParameterDecl, Matmul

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
            'cast', 'coalesce', 'if', 'concat', 'abs', 'round', 'floor', 'ceil',
            'tensor', 'embedof', 'intdictof'
        }
        # Add any custom functions registered in the full_context (executor)
        for k in self.context.keys():
            if callable(self.context[k]):
                self.allowed_functions.add(k.lower())
                
        # Add PyTorch natively transpiled symbolic functions
        _SYMBOLIC_FUNCS = {
            'CROSS_ENTROPY', 'SPARSE_CROSS_ENTROPY', 'ONE_HOT', 'ONEHOT', 'BCE_WITH_LOGITS_LOSS', 'BCE_LOSS', 'MSE_LOSS', 'RELU', 'SIGMOID', 'TANH',
            'SOFTMAX', 'MATMUL', 'MEAN', 'SIMILARITY', 'COSINE_SIMILARITY',
            'L1NORM', 'L2NORM', 'MINMAXNORM', 'LXNORM', 'WTAVER',
            'XAVIER', 'KAIMING', 'ZEROS', 'ONES', 'RANDN',
            'LINEAR', 'CONV2D', 'MAXPOOL2D', 'DROPOUT', 'BATCHNORM1D', 'BATCHNORM2D',
            'MODULE', 'TENSOR', 'PARAMETER', 'MONOTONIC', 'MONOTONICTENSOR', 'MONOTONIC_TENSOR',
            'GAUSSMF', 'TRIMF', 'GBELL', 'TRAPMF',
            'MSE', 'MEAN_SQUARED_ERROR', 'BCE', 'BINARY_CROSS_ENTROPY', 'BINARY_CROSS_ENTROPY_WITH_LOGITS', 'FEATURES'
        }
        for k in _SYMBOLIC_FUNCS:
            self.allowed_functions.add(k.lower())
            
        # Add user-registered custom compiler plugins
        from ursina_sql import ops
        for k in ops._OP_REGISTRY.keys():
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
        
    def infer(self, ast_root: exp.Expression):
        # 1. Seed environment with parameters
        for param in ast_root.find_all(ParameterDecl):
            shape = []
            if hasattr(param.this, 'expressions'):
                for dim in param.this.expressions:
                    if isinstance(dim, exp.Literal):
                        shape.append(int(dim.this))
            if shape:
                self.env[f"p.{param.alias}"] = tuple(shape)
                self.env[param.alias] = tuple(shape)
                
        # 2. Seed environment with tables
        for name, val in self.context.items():
            if hasattr(val, 'shape'):
                self.env[name] = tuple(val.shape)
            elif hasattr(val, 'columns'):
                self.env[name] = (None, len(val.columns))

        # 2b. Map table aliases from FROM/JOIN clauses
        for table in ast_root.find_all(exp.Table):
            tbl_name = table.this.name if hasattr(table.this, 'name') else str(table.this)
            alias = table.alias
            if alias and tbl_name in self.env:
                self.env[alias] = self.env[tbl_name]

        # 3. Walk execution DAG
        self.walk(ast_root)
        
    def resolve_shape(self, node: exp.Expression):
        if not node:
            return None
            
        # Identifier lookups (Variables, tables)
        if isinstance(node, exp.Identifier):
            return self.env.get(node.this)
            
        if isinstance(node, exp.Column):
            # Check for star wildcard like x.*
            if node.name == "*" or isinstance(getattr(node, 'this', None), exp.Star):
                tbl = node.table if node.table else "df_features"
                return self.env.get(tbl, self.env.get("df_features"))

            # E.g. h1 or p.w2
            if node.table:
                name = f"{node.table}.{node.this.this}"
            else:
                name = node.this.this
                
            if name in self.env:
                return self.env[name]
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
            a_shape = self.resolve_shape(a_node)
            b_shape = self.resolve_shape(b_node)
            
            if a_shape and b_shape:
                if len(a_shape) >= 1 and len(b_shape) >= 1:
                    a_inner = a_shape[-1]
                    b_inner = b_shape[-2] if len(b_shape) > 1 else b_shape[0]
                    
                    if a_inner != b_inner and a_inner is not None and b_inner is not None:
                        l, s, e = get_node_span(node)
                        a_shape_str = f"(*, {a_inner})" if len(a_shape) == 1 else str(a_shape)
                        b_shape_str = f"({b_inner}, *)" if len(b_shape) == 1 else str(b_shape)
                        raise UrsinasCompilerError(
                            f"Inner dimensions must match ({a_inner} != {b_inner}). Left: {a_shape_str}, Right: {b_shape_str}",
                            self.query_str, l, s, e
                        )
                    
                    # Compute output shape
                    out_shape = list(a_shape[:-1])
                    if len(b_shape) > 1:
                        out_shape.append(b_shape[-1])
                    return tuple(out_shape)
            return None
            
        # Add (Broadcasting)
        if isinstance(node, exp.Add):
            a_shape = self.resolve_shape(node.this)
            b_shape = self.resolve_shape(node.expression)
            # For simplicity, assume output takes shape of A (or broadcasted)
            return a_shape or b_shape
            
        # Array (List of features) e.g. [x.sl, x.sw, x.pl, x.pw]
        if isinstance(node, exp.Array):
            return (None, len(node.expressions))
            
        # Functions: Relu, Sigmoid, etc preserve shape; features returns table shape; loss functions return (1,)
        if isinstance(node, exp.Anonymous):
            fn_l = node.this.lower()
            if fn_l in ('relu', 'sigmoid', 'tanh', 'softmax'):
                return self.resolve_shape(node.expressions[0]) if node.expressions else None
            elif fn_l == 'features':
                if node.expressions:
                    arg = node.expressions[0]
                    arg_name = str(arg.this if hasattr(arg, 'this') else arg)
                    if arg_name in self.env:
                        return self.env[arg_name]
                return self.env.get('df_features')
            elif fn_l in ('mse', 'mse_loss', 'mean_squared_error', 'cross_entropy', 'bce', 'bce_loss', 'bce_with_logits_loss', 'binary_cross_entropy', 'binary_cross_entropy_with_logits'):
                return (1,)

        # Alias: propagate inner shape
        if isinstance(node, exp.Alias):
            shape = self.resolve_shape(node.this)
            if shape:
                self.env[node.alias] = shape
            return shape
            
        # Select: Output shape of the CTE
        if isinstance(node, exp.Select):
            if len(node.expressions) == 1:
                return self.resolve_shape(node.expressions[0])
            return (None, len(node.expressions)) # Simple fallback

        return None
        
    def walk(self, node: exp.Expression):
        if not node:
            return
            
        # First walk WITH block
        if isinstance(node, exp.Select) and node.args.get("with"):
            self.walk(node.args.get("with"))
            
        if isinstance(node, exp.With):
            for cte in node.expressions:
                self.walk(cte)
                
        if isinstance(node, exp.CTE):
            shape = self.resolve_shape(node.this)
            if shape:
                self.env[node.alias] = shape
            return
            
        # Walk children just in case
        for k, v in node.args.items():
            if isinstance(v, list):
                for child in v:
                    if isinstance(child, exp.Expression):
                        self.walk(child)
            elif isinstance(v, exp.Expression):
                self.walk(v)
