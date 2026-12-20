from . import ursinasqllib as ulb
from . import language as ul

from typing import Dict, Any, Union
import logging
import ast

__version__ = "0.7.0-beta"
__all__ = ["URSINASQLContext", "URSINASQLConnection", "URSINASQLResult"]
logger = logging.getLogger(__name__)

# --- SEC-2: AST Validation for Generated Code ---
import ast

# Node types the transpiler is known to generate
_ALLOWED_AST_NODES = frozenset({
    # Module structure
    ast.Module, ast.Interactive, ast.Expression,
    # Statements — Import/FunctionDef/ClassDef allowed here because the
    # TEMPLATE uses them. User-generated BODY code is separately validated
    # by _validate_body_lines() which blocks these.
    ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef,
    ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return,
    ast.For, ast.While, ast.If, ast.With, ast.Raise,
    ast.Try, ast.ExceptHandler,
    ast.Pass, ast.Break, ast.Continue,
    ast.Expr, ast.Global, ast.Nonlocal,
    # Expressions
    ast.Call, ast.Attribute, ast.Subscript, ast.Name, ast.Starred,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare,
    ast.IfExp, ast.Lambda, ast.ListComp, ast.GeneratorExp,
    ast.Dict, ast.Set, ast.List, ast.Tuple,
    ast.Constant, ast.JoinedStr, ast.FormattedValue,
    ast.Slice, ast.Index,
    # Operators & contexts
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.LShift, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd,
    ast.And, ast.Or, ast.Not, ast.Invert, ast.UAdd, ast.USub,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn,
    ast.Load, ast.Store, ast.Del,
    # Comprehensions
    ast.comprehension,
    # Arguments
    ast.arguments, ast.arg, ast.keyword,
    # Aliases (kept for template-level imports only, NOT for generated body)
    ast.alias,
})

# Functions that must NEVER appear in generated code
_BLACKLISTED_CALLS = frozenset({
    "eval", "exec", "compile", "__import__",
    "os.system", "os.popen", "os.execvp", "os.execv",
    "subprocess.run", "subprocess.call", "subprocess.Popen", "subprocess.check_output",
    "open",  # Block file I/O in generated code
    "shutil.rmtree", "shutil.move",
    "exit", "quit",
})

def _validate_generated_code(code: str) -> None:
    """Parse and validate generated code AST before exec().
    
    Raises ValueError if the code contains disallowed constructs.
    
    Note: This validates the FULL code (template + body). The template contains
    trusted imports/classdefs/functiondefs. For additional safety, use
    _validate_body_lines() on the transpiler output before template rendering.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ValueError(f"Generated code has syntax error: {e}") from e
    
    for node in ast.walk(tree):
        # 1. Check node type whitelist
        if type(node) not in _ALLOWED_AST_NODES:
            raise ValueError(
                f"SEC-2: Generated code contains disallowed AST node: {type(node).__name__} "
                f"at line {getattr(node, 'lineno', '?')}"
            )
        
        # 2. Check function call blacklist
        if isinstance(node, ast.Call):
            call_name = _get_call_name(node)
            if call_name and call_name in _BLACKLISTED_CALLS:
                raise ValueError(
                    f"SEC-2: Generated code calls blacklisted function: '{call_name}' "
                    f"at line {getattr(node, 'lineno', '?')}"
                )
        
        # NOTE: Dunder attribute check is NOT applied here because the trusted
        # template uses __init__, __bases__, __name__ etc. The strict dunder
        # check is in _validate_body_lines() which runs on user code only.


def _validate_body_lines(body_code: str) -> None:
    """Validate ONLY the transpiler-generated body lines (not the template).
    
    This applies stricter rules: no imports, no class/function definitions,
    no dunder access. The template is trusted; the body is user-influenced.
    """
    try:
        tree = ast.parse(body_code)
    except SyntaxError as e:
        raise ValueError(f"Generated body has syntax error: {e}") from e
    
    for node in ast.walk(tree):
        # Block imports in user-generated body
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError(
                f"SEC-2: Generated body contains import at line {getattr(node, 'lineno', '?')}. "
                "User-generated code must not import modules."
            )
        
        # Block class/function definitions in user-generated body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            raise ValueError(
                f"SEC-2: Generated body defines {type(node).__name__} at line {getattr(node, 'lineno', '?')}. "
                "User-generated code must not define classes or functions."
            )
        
        # Block dunder attribute access
        if isinstance(node, ast.Attribute) and node.attr.startswith('__') and node.attr.endswith('__'):
            raise ValueError(
                f"SEC-2: Generated body accesses dunder attribute: '{node.attr}' "
                f"at line {getattr(node, 'lineno', '?')}."
            )
        
        # Block blacklisted calls
        if isinstance(node, ast.Call):
            call_name = _get_call_name(node)
            if call_name and call_name in _BLACKLISTED_CALLS:
                raise ValueError(
                    f"SEC-2: Generated body calls blacklisted function: '{call_name}' "
                    f"at line {getattr(node, 'lineno', '?')}"
                )

def _get_call_name(node: ast.Call) -> str:
    """Extract dotted function name from a Call node, e.g. 'os.system'."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts = []
        current = func
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))
    return None


class URSINASQLWrapper:
    def __init__(self, ctx, model, layers=None):
        self.ctx = ctx
        self.model = model
        self.p = model # Alias for parameters access
        self.layers = layers or {} # Store materialized values if any
        
    def __getattr__(self, name):
        # 1. Check Model Parameters (e.g. p.fc1)
        # Note: 'p' is already aliased to 'model'. 
        
        # 2. Check Symbolic Nodes (layer1)
        if name in self.ctx.hash_table:
            return self.ctx.hash_table[name] # Returns pp.DataFrame node
            
        # 3. Check materialized layers
        if name in self.layers:
            return self.layers[name]

        # 4. Fallback to model attributes (e.g. forward hooks if any)
        if hasattr(self.model, name):
            return getattr(self.model, name)
            
        raise AttributeError(f"'{name}' not found in UrSqlContext, Model, or Layers.")

class URSINASQLResult:
    def __init__(self, locals_dict, alias_map, result_var_name:str=None, generated_sql_code:str=None, last_optimized_query:Any=None):
        self._locals = locals_dict
        self._alias_map = alias_map
        self._result_var_name = result_var_name
        self._generated_sql_code = generated_sql_code
        self._last_optimized_query = last_optimized_query

    @property
    def last_optimized_query(self):
        """Returns the simplified, constant-folded SQL query executed by UrsinaSQL."""
        return self._last_optimized_query

    def get_model_code(self):
        """Returns the internal PyTorch neural network script generated for this execution."""
        df = self.fetchdf()
        if hasattr(df, '_generated_code'):
            return df._generated_code
        if hasattr(df, 'func') and hasattr(df.func, '_generated_code'):
            return df.func._generated_code
        for v in self._locals.values():
            if hasattr(v, '_generated_code'):
                return v._generated_code
            if hasattr(v, 'func') and hasattr(v.func, '_generated_code'):
                return v.func._generated_code
        return None

    def get_sql_code(self):
        """Returns the transpiled Python SQL wrapper script."""
        return self._generated_sql_code

    def dump_script(self, file_path: str = "dump_iris_script_internal.py", target: str = "model") -> str:
        """
        Dumps the internal generated script to disk for inspection and debugging.
        
        Capabilities:
        -------------
        - `target="model"` (default): Dumps the internal PyTorch neural network definition
          compiled from the SSA graph (equivalent to `dump_iris_script_internal.py`).
        - `target="sql"`: Dumps the outer transpiled Python execution wrapper script containing
          data loading, parameter initialization, and training orchestration logic.
        
        Args:
            file_path (str): Destination path for the saved file. Defaults to 'dump_iris_script_internal.py'.
            target (str): Script category to dump: 'model' (default) or 'sql'.
            
        Returns:
            str: Path to the saved script file.
            
        Raises:
            ValueError: If no generated code is available in the result scope.
        """
        code = self.get_model_code() if target == "model" else self.get_sql_code()
        if not code:
            code = self.get_sql_code()
        if not code:
            raise ValueError("No generated code available to dump.")
        import io
        with io.open(file_path, "w", encoding="utf-8") as f:
            f.write(code)
        return file_path

    def eval(self):
        for v in self._locals.values():
            if isinstance(v, torch.nn.Module): v.eval()
            
    def train(self, mode=True):
        for v in self._locals.values():
            if isinstance(v, torch.nn.Module): v.train(mode)
            
    def parameters(self, recurse=True):
        for v in self._locals.values():
            if isinstance(v, torch.nn.Module):
                yield from v.parameters(recurse)

    def to(self, *args, **kwargs):
        for v in self._locals.values():
            if isinstance(v, torch.nn.Module): v.to(*args, **kwargs)
        return self
        
    def state_dict(self, *args, **kwargs):
        # Flatten state dicts? Keyed by var name?
        # V1 probably doesn't verify structure deeply, likely saves it.
        sd = {}
        for k, v in self._locals.items():
            if isinstance(v, torch.nn.Module):
                sub_sd = v.state_dict(*args, **kwargs)
                for sub_k, sub_v in sub_sd.items():
                     sd[f"{k}.{sub_k}"] = sub_v
        return sd
            
    def fetchdf(self):
        if self._result_var_name and self._result_var_name in self._locals:
            val = self._locals[self._result_var_name]
            # Handle cases where result is wrapped in a dict like {'*': df_iris} (from select_with_source)
            if isinstance(val, dict):
                # Try to get '*' or the first valid dataframe value
                if '*' in val:
                    val = val['*']
                else:
                    for k, v in val.items():
                        # Duck typing check for DataFrame
                        if hasattr(v, 'cols') and hasattr(v, 'types'):
                            val = v
                            break
            return val
        return self

    def get_dataframe(self):
        df = self.fetchdf()
        if hasattr(df, 'quantize'):
            return df.quantize()
        return df

    def get_dataframe_with_mask(self):
        return self.fetchdf()

    def to_pandas(self):
        df = self.fetchdf()
        if hasattr(df, 'to_pandas'):
            try:
                return df.to_pandas()
            except ValueError as exc:
                from .fol_domains import DomainViolationError

                if isinstance(exc.__cause__, DomainViolationError):
                    raise exc.__cause__ from None
                raise
        import pandas as pd
        if isinstance(df, pd.DataFrame):
            return df
        raise AttributeError(f"Result object '{type(df).__name__}' has no to_pandas method.")

    def __call__(self, *args, **kwargs):
        # Heuristic: if there is a 'forward' function or object in locals, call it?
        # Or if we have a default result?
        # In V1, 'model' seems to be treated as the forward pass container.
        # But 'ur.execute' ran it imperatively.
        # We cannot re-run without re-executing script with new inputs.
        print("WARNING: ScriptResult called as function. Logic re-execution not linked.")
        return None
        
    def __getattr__(self, name):
        # 1. Exact match in alias map (leaf node)
        if name in self._alias_map:
            var_name = self._alias_map[name]
            if var_name in self._locals:
                return self._locals[var_name]
            return var_name 
            
        # 2. Prefix match (intermediate node)
        prefix = name + "."
        sub_map = {k[len(prefix):]: v for k, v in self._alias_map.items() if k.startswith(prefix)}
        if sub_map:
            return URSINASQLResult(self._locals, sub_map)
        
        # 3. Locals fallback
        if name in self._locals:
             return self._locals[name]

        raise AttributeError(f"'{name}' not found in ScriptResult.")

    def __setattr__(self, name, value):
        if name.startswith('_'):
            object.__setattr__(self, name, value)
            return

        if name in self._locals:
            self._locals[name] = value
        else:
            raise AttributeError(f"'{name}' not found in ScriptResult.")

    def __delattr__(self, name):
        if name in self._locals:
            del self._locals[name]
        else:
            raise AttributeError(f"'{name}' not found in ScriptResult.")

    def __contains__(self, name):
        return name in self._locals

    def __len__(self):
        return len(self._locals)

    def __iter__(self):
        return iter(self._locals)

    def __reversed__(self):
        return reversed(self._locals)

    def __str__(self):
        return str(self._locals)

    def __repr__(self):
        return repr(self._locals)

# this class is to store the data context like how in memory DuckDB works
class URSINASQLContext:
    def __init__(self, data_context: Dict[str, Any] = None, verbose: bool = False, catalog=None, engine=None):
        self.data_context = data_context
        self.data_frames = {} # store engine native DF objects
        self.modules = {} # store ML models
        self.functions = {} # store PyTorch/Python functions
        self.verbose = verbose
        self.catalog = catalog  # Optional dsql_storage.Catalog

        if engine is None:
            # Fallback for backward compatibility
            try:
                from ursina_torch.engine import TorchEngine
                self.engine = TorchEngine()
            except ImportError:
                raise ValueError("No engine provided and default TorchEngine could not be loaded.")
        else:
            self.engine = engine
            
        from ursina_torch.ssa import CTX
        self.ctx = CTX()

        # Register default ML functions so they are recognized by Semantic checks
        import torch.nn.functional as F
        import torch.nn as nn
        import torch
        self.functions['cross_entropy'] = F.cross_entropy
        self.functions['sparse_cross_entropy'] = F.cross_entropy
        self.functions['one_hot'] = F.one_hot
        self.functions['onehot'] = F.one_hot
        self.functions['bce_with_logits_loss'] = F.binary_cross_entropy_with_logits
        self.functions['bce_loss'] = F.binary_cross_entropy
        self.functions['mse_loss'] = F.mse_loss
        self.functions['linear'] = nn.Linear
        self.functions['l1norm'] = torch.linalg.norm # dummy placeholder for semantic check
        self.functions['l2norm'] = torch.linalg.norm
        self.functions['minmaxnorm'] = torch.linalg.norm
        self.functions['lxnorm'] = torch.linalg.norm
        self.functions['wtaver'] = torch.sum
        self.functions['cosine_similarity'] = F.cosine_similarity
        self.functions['entmax'] = F.softmax
        self.functions['entmax15'] = F.softmax
        self.functions['entmax_elastic'] = F.softmax
        self.functions['elastic_entmax'] = F.softmax
        self.functions['dropout'] = F.dropout
        self.functions['conv2d'] = F.conv2d
        self.functions['maxpool2d'] = F.max_pool2d
        
        # Initializers
        def _xavier(*shape):
            t = torch.empty(shape)
            if len(shape) < 2:
                return torch.nn.init.normal_(t)
            return torch.nn.init.xavier_uniform_(t)
            
        def _kaiming(*shape):
            t = torch.empty(shape)
            if len(shape) < 2:
                return torch.nn.init.normal_(t)
            return torch.nn.init.kaiming_uniform_(t)
            
        self.functions['xavier'] = _xavier
        self.functions['kaiming'] = _kaiming
        self.functions['zeros'] = lambda *shape: torch.zeros(shape)
        self.functions['ones'] = lambda *shape: torch.ones(shape)
        self.functions['randn'] = lambda *shape: torch.randn(shape)

        # Attach DataFrame search methods and run relational tensor contract check
        try:
            from ursinas_core.retrieval.engine import attach_dataframe_search_method
            attach_dataframe_search_method()
            from ursinas_core.decorators import check_relational_tensor_contract
            from ursina_torch.dataframe import DataFrame as _TorchDF
            check_relational_tensor_contract(_TorchDF)
        except Exception as e:
            logger.debug("Relational contract check or search attach skipped: %s", e)

        # Auto-register Table-Valued Functions (UDTFs) for relational tensor methods
        def _make_relational_udtf(method_name):
            def udtf_wrapper(target_table, *args, **kwargs):
                if hasattr(target_table, method_name):
                    res = getattr(target_table, method_name)(*args, **kwargs)
                elif hasattr(target_table, 'search') and method_name == 'search':
                    res = target_table.search(*args, **kwargs)
                else:
                    raise AttributeError(f"Table '{target_table}' has no relational tensor method '{method_name}'")
                from ursinas_core.decorators import validate_relational_tensor_output
                return validate_relational_tensor_output(res, func_name=method_name)
            udtf_wrapper.udf_type = 'udtf'
            udtf_wrapper._is_relational_tensor = True
            return udtf_wrapper

        for m_name in ('search', 'head', 'tail', 'sample'):
            self.register_udtf(m_name, _make_relational_udtf(m_name))

        if self.data_context is not None:
            for table_name, df in self.data_context.items():
                self.register(table_name, df) # automatic cast to required type

    def register(self, table_name, x: Any, obj_type: str = "auto"):
        # We try to use the engine to convert standard formats into the backend DF
        import pandas as pd
        import numpy as np
        
        if obj_type == "auto":
            # Check if x is already a DF native to the engine (we duck type by checking ctx)
            if hasattr(x, 'ctx'):
                if x.ctx != self.ctx:
                    print(f"CONTEXT MISMATCH DETECTED: x.ctx = {id(x.ctx)} ({type(x.ctx)}), self.ctx = {id(self.ctx)} ({type(self.ctx)})")
                    raise AssertionError("Context mismatch")
                self.data_frames[table_name] = x
            elif isinstance(x, pd.DataFrame):
                self.data_frames[table_name] = self.engine.from_pandas(x, self.ctx, id=table_name)
            # Check for Tensor, Parameter, or numpy
            elif type(x).__name__ in ('Tensor', 'Parameter') or isinstance(x, np.ndarray):
                self.data_frames[table_name] = self.engine.from_tensor(x, self.ctx, id=table_name)
            # Check for torch.nn.Module or similar native model structure
            elif hasattr(x, 'parameters'):
                self.modules[table_name] = x
            elif callable(x):
                self.register_udf(table_name, x)
            else:
                raise ValueError(f"Unsupported type: {type(x)}. Provide explicit obj_type flag.")
        elif obj_type == "table":
            if hasattr(x, 'ctx'):
                assert x.ctx == self.ctx, "Context mismatch"
                self.data_frames[table_name] = x
            elif isinstance(x, pd.DataFrame):
                self.data_frames[table_name] = self.engine.from_pandas(x, self.ctx, id=table_name)
            elif type(x).__name__ in ('Tensor', 'Parameter') or isinstance(x, np.ndarray):
                self.data_frames[table_name] = self.engine.from_tensor(x, self.ctx, id=table_name)
            else:
                raise ValueError(f"Cannot register {type(x)} as table.")
        elif obj_type == "module":
            self.modules[table_name] = x
        elif obj_type == "function":
            self.register_udf(table_name, x)
        else:
            raise ValueError(f"Unknown obj_type: {obj_type}")

    # def __getattr__(self, name):
    #     if name in self.data_frames:
    #         return self.data_frames[name]
    #     elif name in self.modules:
    #         return self.modules[name]
    #     raise AttributeError(f"'{name}' not found in SQLContext.")

    # def __setattr__(self, name, value):
    #     if name in self.data_frames:
    #         self.data_frames[name] = value
    #     elif name in self.modules:
    #         self.modules[name] = value
    #     else:
    #         raise AttributeError(f"'{name}' not found in SQLContext.")

    # def __delattr__(self, name):
    #     if name in self.data_frames:
    #         del self.data_frames[name]
    #     elif name in self.modules:
    #         del self.modules[name]
    #     else:
    #         raise AttributeError(f"'{name}' not found in SQLContext.")

    def register_udf(self, name: str, fn: callable):
        if not hasattr(fn, 'udf_type'): setattr(fn, 'udf_type', 'udf')
        self.functions[name] = fn

    def register_udaf(self, name: str, fn: callable):
        if not hasattr(fn, 'udf_type'): setattr(fn, 'udf_type', 'udaf')
        self.functions[name] = fn

    def register_udwf(self, name: str, fn: callable):
        if not hasattr(fn, 'udf_type'): setattr(fn, 'udf_type', 'udwf')
        self.functions[name] = fn

    def register_udtf(self, name: str, fn: callable):
        if not hasattr(fn, 'udf_type'): setattr(fn, 'udf_type', 'udtf')
        self.functions[name] = fn

    def register_relational_tensor(self, name: str, fn: callable):
        from ursinas_core.decorators import check_relational_tensor_contract
        check_relational_tensor_contract(fn)
        fn.udf_type = 'udtf'
        fn._is_relational_tensor = True
        self.functions[name] = fn

    def __contains__(self, name):
        return name in self.data_frames or name in self.modules or name in self.functions

    def __len__(self):
        return len(self.data_frames) + len(self.modules) + len(self.functions)

    def build_fuzzy_shape(self, shape_name: str, *args, **kwargs):
        """Construct a fuzzy membership callable supporting both static scalars and WITH PARAMETERS tensors."""
        import ursina_torch as pp

        name = shape_name.upper()
        has_sym = any(hasattr(v, "ctx") for v in (*args, *kwargs.values()))
        if not has_sym:
            return getattr(pp, name)(*args, **kwargs)

        def _extract_params(param_names):
            resolved = {}
            for idx, pname in enumerate(param_names):
                if idx < len(args):
                    resolved[pname] = args[idx]
                elif pname in kwargs:
                    resolved[pname] = kwargs[pname]
                else:
                    raise ValueError(f"{name} missing required fuzzy shape argument '{pname}'.")
            return resolved

        import torch

        if name == "GAUSSMF":
            p = _extract_params(("sigma", "c"))
            sigma, c = p["sigma"], p["c"]

            def _eval_gauss(x):
                z = (x - c) / (sigma + 1e-8)
                return torch.exp(-0.5 * (z * z))

            return _eval_gauss

        if name == "SIGMOID":
            p = _extract_params(("a", "c"))
            a, c = p["a"], p["c"]
            return lambda x: torch.sigmoid(a * (x - c))

        if name == "GBELL":
            p = _extract_params(("a", "b", "c"))
            a, b, c = p["a"], p["b"], p["c"]

            def _eval_gbell(x):
                val = torch.abs((x - c) / (a + 1e-8))
                return 1.0 / (1.0 + torch.pow(val, 2.0 * b))

            return _eval_gbell

        if name == "TRIMF":
            p = _extract_params(("a", "b", "c"))
            a, b, c = p["a"], p["b"], p["c"]

            def _eval_tri(x):
                left = (x - a) / (b - a + 1e-8)
                right = (c - x) / (c - b + 1e-8)
                return torch.clamp(torch.minimum(left, right), min=0.0, max=1.0)

            return _eval_tri

        if name == "TRAPMF":
            p = _extract_params(("a", "b", "c", "d"))
            a, b, c, d = p["a"], p["b"], p["c"], p["d"]

            def _eval_trap(x):
                left = (x - a) / (b - a + 1e-8)
                right = (d - x) / (d - c + 1e-8)
                return torch.clamp(torch.minimum(torch.minimum(left, 1.0), right), min=0.0, max=1.0)

            return _eval_trap

        raise ValueError(f"Unsupported symbolic fuzzy shape '{shape_name}'.")

    def evaluate_fuzzy_set(self, column, set_name: str, table_name: str = None, inline_bindings: dict = None):
        """Evaluates a fuzzy set on a given column."""
        fismf = None
        # 1. Check inline bindings
        if inline_bindings and set_name in inline_bindings:
            fismf = inline_bindings[set_name]
            
        # 2. Check CTE (_local_fuzzy_sets)
        elif hasattr(self, '_local_fuzzy_sets') and set_name in self._local_fuzzy_sets:
            fismf = self._local_fuzzy_sets[set_name]
            
        # 3. Check Catalog (fuzzy_sets)
        elif hasattr(self, 'fuzzy_sets'):
            if table_name and table_name in self.fuzzy_sets and set_name in self.fuzzy_sets[table_name]:
                fismf = self.fuzzy_sets[table_name][set_name]
            
            if fismf is None:
                # If table_name is not provided or not found, try to find it globally
                found_fismf = None
                for t_name, t_sets in self.fuzzy_sets.items():
                    if set_name in t_sets:
                        if found_fismf is not None:
                            raise ValueError(f"Ambiguous fuzzy set '{set_name}'. Found in multiple tables.")
                        found_fismf = t_sets[set_name]
                if found_fismf is not None:
                    fismf = found_fismf
        
        if fismf is not None:
            res = fismf(column)
            if hasattr(res, '__class__') and ('DataFrame' in res.__class__.__name__ or 'DF' in res.__class__.__name__ or 'Series' in res.__class__.__name__):
                if not hasattr(res, 'metadata'): res.metadata = {}
                res.metadata.setdefault("original_dtypes", {})[res.cols[0]] = "FUZZYMV"
            return res
        
        # Fallback for old .is_similar() behavior if set_name is actually a registered table/tensor
        if hasattr(self, 'hash_table') and set_name in self.hash_table:
            return column.similarity(self.hash_table[set_name])
            
        if hasattr(self, 'data_frames') and set_name in self.data_frames:
            return column.is_similar(self.data_frames[set_name])
            
        raise ValueError(f"Fuzzy set '{set_name}' not found.")

    @property
    def last_optimized_query(self):
        """Returns the simplified, constant-folded SQL query executed by UrsinaSQL."""
        if hasattr(self, '_inner_connection') and hasattr(self._inner_connection, 'last_optimized_query'):
            return self._inner_connection.last_optimized_query
        return None

    def connect(self):
        return URSINASQLConnection(self)

_QUERY_PLAN_CACHE = {}

def _compute_schema_signature(context_dict: dict) -> tuple:
    """
    Computes a canonical schema signature for all registered dataframes/tensors
    in the execution context. Ignores batch size / row counts.
    """
    sig = []
    for k in sorted(context_dict.keys()):
        if k.startswith('_'):
            continue
        v = context_dict[k]
        if hasattr(v, 'cols'):
            shape = getattr(v, 'shape', ())
            sig.append((k, 'udf', tuple(v.cols), tuple(shape[1:]) if len(shape) > 1 else None))
        elif hasattr(v, 'columns'):
            shape = getattr(v, 'shape', ())
            sig.append((k, 'pdf', tuple(v.columns), tuple(shape[1:]) if len(shape) > 1 else None))
        elif hasattr(v, 'shape'):
            shape = getattr(v, 'shape', ())
            sig.append((k, 'arr', tuple(shape[1:]) if len(shape) > 1 else None))
    return tuple(sig)

# this class is to execute the query
class URSINASQLConnection:
    def __init__(self, context: URSINASQLContext):
        """
        Args:
            context: URSINASQLContext object
        """
        self.context = context
        self._last_query = None
        self._last_optimized_query = None
        self._inference_plan_cache = {}
        self._gpu_tensor_cache = {}

    @property
    def last_optimized_query(self):
        """Returns the simplified, constant-folded SQL query executed by UrsinaSQL."""
        return self._last_optimized_query

    def get_last_optimized_query(self):
        """Returns the simplified, constant-folded SQL query executed by UrsinaSQL."""
        return self._last_optimized_query

    def _is_inference_cache_eligible(self, query: str, full_context: dict) -> bool:
        if self.context.catalog is not None:
            return False
        q_up = query.upper()
        for bad_kw in ("RAND(", "RANDOM(", "CONFIG", "WITH PARAMETERS", "OPTIMIZED", "SOFT ", "SEARCH(", "DEFINE ", "LET "):
            if bad_kw in q_up:
                return False
        from .optimizer import _object_requires_grad
        for k, v in full_context.items():
            if k.startswith("_"):
                continue
            if _object_requires_grad(v):
                return False
        # Skip if any user UDF/UDAF/UDWF name appears in query
        for fn_name in getattr(self.context, "functions", {}):
            if fn_name and fn_name.upper() in q_up:
                return False
        return True

    def _prune_transient_ir(self, full_context: dict) -> None:
        ctx = getattr(self.context, "ctx", None)
        if ctx is None or not hasattr(ctx, "ops_log"):
            return
        if len(ctx.ops_log) <= 64:
            return
        from .optimizer import _object_requires_grad
        if any(_object_requires_grad(v) for k, v in full_context.items() if not k.startswith("_")):
            return
        keep_ids = set()
        for df_obj in self.context.data_frames.values():
            uid = getattr(df_obj, "id", None)
            if uid is not None:
                keep_ids.add(uid)
            dbn = getattr(df_obj, "db_name", None)
            if dbn is not None:
                keep_ids.add(dbn)
        for uid in list(ctx.ops_log.keys()):
            if uid not in keep_ids:
                del ctx.ops_log[uid]
        if hasattr(ctx, "hash_table"):
            for uid in list(ctx.hash_table.keys()):
                if uid not in keep_ids:
                    del ctx.hash_table[uid]
        if hasattr(ctx, "exec_locals"):
            keep_names = set(self.context.data_frames.keys()) | keep_ids
            for uid in list(ctx.exec_locals.keys()):
                if uid not in keep_names:
                    del ctx.exec_locals[uid]

    def _run_cached_inference_plan(self, entry: dict):
        import torch
        from ursina_torch.dataframe.core import DataFrame as PPDataFrame
        model = entry["compiled_model"]
        forward_kwargs = {}
        for kw_name, kind, ref in entry["input_binding_specs"]:
            if kind == "table":
                df_live = self.context.data_frames.get(ref)
                if df_live is None:
                    return None
                t = getattr(df_live, "_data_tensor", None)
                if t is None:
                    return None
                # Invalidate if table was re-registered (new DataFrame/tensor object or shape)
                exp_meta = entry["table_fingerprints"].get(ref)
                if exp_meta is None or id(df_live) != exp_meta[0] or tuple(t.shape) != exp_meta[1]:
                    return None
                forward_kwargs[kw_name] = t
                if ref not in forward_kwargs:
                    forward_kwargs[ref] = t
            else:
                forward_kwargs[kw_name] = ref
        with torch.no_grad():
            out_tensor = model(**forward_kwargs)
        mat_df = PPDataFrame(
            ctx=self.context.ctx,
            cols=list(entry["cols"]),
            types=list(entry["types"]),
            shape=tuple(out_tensor.shape),
            db_name="_cached_plan_out",
            id=self.context.ctx.get_next_id("cplan_"),
        )
        mat_df._data_tensor = out_tensor
        mat_df.metadata = dict(entry["metadata_copy"])
        mat_df._col_meta = dict(entry["col_meta_copy"])
        mat_df._col_widths = dict(entry["col_widths_copy"])
        mat_df._mask_tensor = None
        res_name = "_cached_plan_out"
        self._last_optimized_query = entry["last_optimized_query"]
        return URSINASQLResult(
            {res_name: mat_df},
            {},
            result_var_name=res_name,
            generated_sql_code=entry["generated_sql_code"],
            last_optimized_query=entry["last_optimized_query"],
        )

    def _maybe_cache_inference_plan(self, cache_key, result, code: str, full_context: dict) -> None:
        try:
            if len(self._inference_plan_cache) >= 128:
                return
            import torch
            from ursina_torch.dataframe.core import DataFrame as PPDataFrame
            df_obj = result.fetchdf()
            if not isinstance(df_obj, PPDataFrame):
                return
            if getattr(df_obj, "prev_ops", None) is None:
                return
            if getattr(df_obj.prev_ops, "op_type", None) == "external_tensor":
                return
            if getattr(df_obj, "_mask_tensor", None) is not None:
                return
            # Also reject any query whose generated plan eagerly materialized distinct/union/intersect
            if any(tok in code for tok in (".distinct(", ".union(", ".intersect(")):
                return
            meta = getattr(df_obj, "metadata", {}) or {}
            if meta.get("discrete_literals"):
                return
            # Compile once & materialize via live model (no duplicate forward pass)
            model = df_obj.get_model()
            model.eval()
            raw_init = getattr(df_obj, "_temp_init_data", {}) or {}
            if hasattr(df_obj.ctx, "inputs") and df_obj.ctx.inputs:
                fwd_keys = sorted(df_obj.ctx.inputs.keys())
            else:
                fwd_keys = [k for k, v in raw_init.items() if isinstance(v, torch.Tensor)]
            # Skip if model holds any trainable parameters
            if any(p.requires_grad for p in model.parameters()):
                return
            # Build lookup from registered df.id / db_name -> live table name
            id_to_table = {}
            for tname, tdf in self.context.data_frames.items():
                if getattr(tdf, "id", None) is not None:
                    id_to_table[tdf.id] = tname
                if getattr(tdf, "db_name", None) is not None:
                    id_to_table[tdf.db_name] = tname
                id_to_table[tname] = tname
            binding_specs = []
            fwd_kwargs = {}
            table_fingerprints = {}
            for kw in fwd_keys:
                if kw in id_to_table:
                    tname = id_to_table[kw]
                    df_live = self.context.data_frames[tname]
                    t_live = getattr(df_live, "_data_tensor", None)
                    if t_live is None:
                        return
                    binding_specs.append((kw, "table", tname))
                    table_fingerprints[tname] = (id(df_live), tuple(t_live.shape))
                    fwd_kwargs[kw] = t_live
                    if tname not in fwd_kwargs:
                        fwd_kwargs[tname] = t_live
                else:
                    return  # Never cache plans with frozen non-table constant tensors
            with torch.no_grad():
                out_tensor = model(**fwd_kwargs)
            df_obj._data_tensor = out_tensor
            df_obj.shape = tuple(out_tensor.shape)
            if hasattr(df_obj, "_temp_init_data"):
                del df_obj._temp_init_data
            # Cache compiled nn.Module plan with live table bindings (never output rows)
            self._inference_plan_cache[cache_key] = {
                "compiled_model": model,
                "input_binding_specs": binding_specs,
                "table_fingerprints": table_fingerprints,
                "cols": list(getattr(df_obj, "cols", []) or []),
                "types": list(getattr(df_obj, "types", []) or []),
                "metadata_copy": dict(meta),
                "col_meta_copy": dict(getattr(df_obj, "_col_meta", {}) or {}),
                "col_widths_copy": dict(getattr(df_obj, "_col_widths", {}) or {}),
                "last_optimized_query": self._last_optimized_query,
                "generated_sql_code": code,
            }
        except Exception as cache_err:
            logger.debug("Inference plan cache skipped: %s", cache_err)

    def execute(self, query:str, skip_lark: bool = False):
        try:
            self._last_query = query

            # Combine all context sources first so lossless query optimization
            # can inspect registered tensors, parameters, DataFrames, and modules
            # and never short-circuit any identifier with requires_grad=True.
            full_context = {}
            if self.context.data_context:
                full_context.update(self.context.data_context)
            full_context.update(self.context.data_frames)
            full_context.update(self.context.modules)
            full_context.update(self.context.functions)
            for fn_k, fn_v in list(self.context.functions.items()):
                if fn_k.lower() not in full_context:
                    full_context[fn_k.lower()] = fn_v
                if fn_k.upper() not in full_context:
                    full_context[fn_k.upper()] = fn_v

            # BRIDGE-1: Inject catalog for lazy table resolution in get_table()
            if self.context.catalog is not None:
                full_context['_catalog'] = self.context.catalog
            
            full_context['_sql_ctx'] = self.context

            # Fast compiled inference plan cache (caches nn.Module plan, NEVER output rows!)
            schema_sig = _compute_schema_signature(full_context)
            raw_plan_key = (query.strip(), schema_sig)
            cache_eligible = self._is_inference_cache_eligible(query, full_context)
            if cache_eligible and raw_plan_key in self._inference_plan_cache:
                cached_res = self._run_cached_inference_plan(self._inference_plan_cache[raw_plan_key])
                if cached_res is not None:
                    return cached_res

            # Bound transient IR growth on long-lived discrete inference connections
            self._prune_transient_ir(full_context)

            effective_query = query
            try:
                from .optimizer import optimize_query_sql
                opt_res = optimize_query_sql(query, context=full_context)
                self._last_optimized_query = opt_res
                effective_query = str(opt_res)
            except Exception as opt_err:
                logger.debug("UrsinaSQL query optimization skipped: %s", opt_err)
                self._last_optimized_query = query
                effective_query = query

            # Plan Cache Lookup (Option B)
            plan_cache_key = (effective_query.strip(), schema_sig)

            if plan_cache_key in _QUERY_PLAN_CACHE:
                cached_item = _QUERY_PLAN_CACHE[plan_cache_key]
                if isinstance(cached_item, tuple):
                    compiled_code_obj, cached_code = cached_item
                else:
                    compiled_code_obj, cached_code = cached_item, ""
                exec_globals = {'UrSqlWrapper': URSINASQLWrapper}
                exec_globals.update(full_context)
                exec(compiled_code_obj, exec_globals)
                if 'execute_script' in exec_globals:
                    result_locals = exec_globals['execute_script'](full_context)
                    result_var_name = result_locals.get('__result_var_name__')
                    res_obj = URSINASQLResult(result_locals, full_context, result_var_name=result_var_name, generated_sql_code=cached_code, last_optimized_query=self._last_optimized_query)
                    if cache_eligible:
                        self._maybe_cache_inference_plan(raw_plan_key, res_obj, cached_code, full_context)
                    return res_obj
                else:
                    return None

            # 0. Validate with Lark (Triggers Grammar Coverage Logging on raw user SQL)
            if not skip_lark:
                import ursina_sql.language as ul
                try:
                    ul.parse_sql(query, registry=self.context.functions)
                except Exception as e:
                    import sys
                    if isinstance(e, SystemExit):
                        raise # Propagate Fail-Fast exits from coverage logger
                    print(f"LARK PARSE ERROR: {e}")
                    # Otherwise, let sqlglot handle syntax errors natively to avoid breaking tests
                    pass
                
            # 1. Transpile
            from .transpiler import SQLGlotPPTranspiler
            transpiler = SQLGlotPPTranspiler(full_context)
            code = transpiler.generate(effective_query)
            
            if self.context.verbose:
                logger.info("--- Generated Code ---")
                logger.info(code)
                logger.info("----------------------")
            
            # 2. Validate generated code (SEC-2: AST safety check)
            _validate_generated_code(code)
            
            # 2b. SEC-2: Strict body-only validation (no imports/classes/dunders)
            code_lines = code.split('\n')
            body_start = None
            body_end = None
            for i, line in enumerate(code_lines):
                if '__result_var_name__' in line:
                    body_end = i
                    break
            if body_end is not None:
                for i in range(body_end - 1, -1, -1):
                    if code_lines[i].strip() == 'try:':
                        body_start = i + 1
                        break
            if body_start is not None and body_end is not None and body_start < body_end:
                import textwrap
                body_code = textwrap.dedent('\n'.join(code_lines[body_start:body_end]))
                if body_code.strip():
                    _validate_body_lines(body_code)
            
            # 3. Compile and Cache Bytecode
            compiled_code_obj = compile(code, '<ursinasql_transpiled>', 'exec')
            if len(_QUERY_PLAN_CACHE) < 512:
                _QUERY_PLAN_CACHE[plan_cache_key] = (compiled_code_obj, code)

            # 4. Execute
            exec_globals = {}
            exec_globals['UrSqlWrapper'] = URSINASQLWrapper
            exec_globals.update(full_context)
            
            exec(compiled_code_obj, exec_globals)
            
            if 'execute_script' in exec_globals:
                try:
                    result_locals = exec_globals['execute_script'](full_context)
                except Exception as inner_e:
                    import traceback
                    print("--- Inner script traceback ---")
                    traceback.print_exc()
                    print("----------------------------")
                    raise inner_e
                result_var_name = result_locals.get('__result_var_name__')
                res_obj = URSINASQLResult(result_locals, full_context, result_var_name=result_var_name, generated_sql_code=code, last_optimized_query=self._last_optimized_query)
                if cache_eligible:
                    self._maybe_cache_inference_plan(raw_plan_key, res_obj, code, full_context)
                return res_obj
            else:
                return None

        except Exception as e:
            from .shape_inference import UrsinasCompilerError
            if isinstance(e, UrsinasCompilerError):
                import sys
                print(str(e), file=sys.stderr)
                raise SystemExit(str(e))
                
            from sqlglot.errors import ParseError
            if isinstance(e, ParseError):
                import sys
                line = e.errors[0].get('line') if getattr(e, 'errors', None) else 1
                col = e.errors[0].get('col') if getattr(e, 'errors', None) else 1
                err = UrsinasCompilerError(f"Syntax Error: {str(e)}", query=effective_query, line=line, col=col)
                print(str(err), file=sys.stderr)
                raise SystemExit(str(err))
                
            print("================= TRANSPILED SCRIPT ERROR =================")
            import traceback
            traceback.print_exc()
            raise e
    
    def register(self, table_name, x: Any):
        self.context.register(table_name, x)

    def close(self):
        self.context = None
        # just dummy
