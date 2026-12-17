"""
ursinasqlv2.py
UrsinaSQL dialect for sqlglot -- custom extensions beyond standard SQL.

Supported custom syntax:
  - config { key = value, ... } query
  - SELECT BOTTOM n / SELECT TOP n ...
  - SELECT ... FROM table BATCH SIZE n
  - FROM optimized <table> ( key = value, ... )
  - Optimized [Inplace] <entity> -- modifier on columns/parameters

Usage:
    from .ursinasqlv2 import UrsinaSQL, config_node_to_dict
    ast = sqlglot.parse(sql, dialect=UrsinaSQL)[0]
"""
import ursina_torch as pp
from .executor import URSINASQLContext, URSINASQLConnection
import ursina_torch.ssa as ps
import pandas as pd
import torch
from typing import Dict, Any, Union, Optional

# ==============================================
# Default Memory Engine
# ==============================================

__URSINASQL_MEMDB__ = URSINASQLContext()

def connect(database: str = ":memory:", context: Optional[Any] = None) -> URSINASQLConnection:
    from ursinas_core.context import get_default_context, UrsinasContext
    kernel_ctx = context if (context is not None and isinstance(context, UrsinasContext)) else get_default_context()
    conn = __URSINASQL_MEMDB__.connect()
    conn._kernel_context = kernel_ctx
    return conn

def ppsqldfx(
        query:str, 
        dfs:Dict[str, Union[pd.DataFrame, pp.DataFrame, torch.nn.Module]]={}, 
        fx:Dict[str, Any]={}, 
        con:URSINASQLConnection=None,
        verbose:bool=False,
        debug:bool=False
    ) -> tuple[pp.DataFrame, URSINASQLContext]:

    """
    Queries multiple Pytorch-Pandas DataFrames or torch.nn.Modules using SQL with URSINASQL.

    Parameters:
        query (str): The SQL query to execute.
        dfs (dict): A dictionary where keys are table names and values are nn.Module or Pandas or Pytorch-Pandas DataFrames.
        fx (function): Custom functions to execute.
        con (URSINASQLConnection): An optional URSINASQLConnection object to use for the query.
        verbose (bool): Whether to print verbose output.
        debug (bool): Whether to run in debug mode.
    Returns:
        pp.DataFrame: A ursina_torch DataFrame with the query results.
    """
    
    ps.patch_torch_ops() # Ensure compatibility patches are applied
    close_connection = False
    if con is None:
        close_connection = True
        # Create an in-memory URSINASQL connection
        con = connect()

        # Disable the progress bar
        # con.execute("PRAGMA disable_progress_bar")

        # Register each DataFrame as a virtual table in URSINASQL
        for table_name, df in dfs.items():
            con.register(table_name, df)

        ## The function has no parameters and returns a VARCHAR from fx
        # con.create_function("random_name", generate_random_name, [], VARCHAR, side_effects=True)

    # Execute the SQL query and fetch the result as a DataFrame
    result_context = con.execute(query)   
    result = result_context.fetchdf() # fetch output as a pp.DataFrame

    # Close the connection if it was created by us
    if(close_connection): con.close()

    return result, result_context

import re
import typing as t
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.tokens import TokenType, Tokenizer
from sqlglot.parser import Parser
from sqlglot.generator import Generator

# ==============================================
# Custom AST Expression Nodes
# ==============================================

# -- Config --
class ConfigProperty(exp.Expression):
    """A single key = value pair inside a config block."""
    arg_types = {"this": True, "expression": True}

class ConfigBlock(exp.Expression):
    """config { ... } block, optionally followed by a query."""
    arg_types = {"expressions": True, "query": False}

# -- Phase 1: BATCH SIZE, BOTTOM --
from sqlglot.helper import seq_get

class UrsinaSQLCustomExpression:
    """Base for custom AST nodes so they don't break transpiler traversing"""
    @property
    def hashable_args(self) -> tuple:
        return (self.__class__.__name__,)
    
    @property
    def is_string(self) -> bool:
        return False
        
    def is_leaf(self) -> bool:
        return not bool(self.args)

    """Mixin for custom AST nodes. Provides overrides for abstract methods
    that sqlglot 30.x requires but 28.x had as concrete defaults."""

    @property
    def type(self):
        return None

    @type.setter
    def type(self, value):
        pass

    @property
    def is_data_type(self):
        return False

    def iter_expressions(self, reverse=False):
        """Yields child expression nodes from self.args, compatible with sqlglot 28.x and 30.x."""
        for vs in (reversed(list(self.args.values())) if reverse else self.args.values()):
            if type(vs) is list:
                for v in (reversed(vs) if reverse else vs):
                    if hasattr(v, "parent"):
                        yield v
            elif hasattr(vs, "parent"):
                yield vs

    def walk(self, bfs=True):
        """Yields all nodes in the tree, compatible with sqlglot 30.x"""
        yield self
        for node in self.iter_expressions():
            if hasattr(node, 'walk'):
                for child in node.walk(bfs=bfs):
                    yield child

    def find_all(self, *expression_types, bfs=True):
        """Yields all nodes matching the given types"""
        for expression in self.walk(bfs=bfs):
            if isinstance(expression, expression_types):
                yield expression

    def find(self, *expression_types, bfs=True):
        """Returns the first node matching the given types"""
        return next(self.find_all(*expression_types, bfs=bfs), None)

    # sqlglot 30.x makes these abstract properties; override to delegate to self.args
    @property
    def this(self):
        return self.args.get("this")

    @property
    def expression(self):
        return self.args.get("expression")

    @property
    def left(self):
        return self.args.get("this")

    @property
    def right(self):
        return self.args.get("expression")

    def _set_parent(self, arg_key: str, value: t.Any, index: t.Optional[int] = None) -> None:
        if hasattr(value, "parent"):
            value.parent = self
            value.arg_key = arg_key
            value.index = index
        elif type(value) is list:
            for i, v in enumerate(value):
                if hasattr(v, "parent"):
                    v.parent = self
                    v.arg_key = arg_key
                    v.index = i



    def set(self, arg_key: str, value: t.Any, index: t.Optional[int] = None, overwrite: bool = True) -> None:
        expression: t.Optional[exp.Expression] = self

        while expression and expression._hash is not None:
            expression._hash = None
            expression = expression.parent

        if index is not None:
            expressions = self.args.get(arg_key) or []
            
            # pad expressions if index is out of bounds
            while len(expressions) <= index:
                expressions.append(None)
                
            if seq_get(expressions, index) is None and value is None:
                return
            if value is None:
                expressions.pop(index)
                for v in expressions[index:]:
                    if hasattr(v, "index") and v.index is not None:
                        v.index = v.index - 1
                return

            if isinstance(value, list):
                expressions.pop(index)
                expressions[index:index] = value
            elif overwrite:
                expressions[index] = value
            else:
                expressions.insert(index, value)

            value = expressions
        elif value is None:
            self.args.pop(arg_key, None)
            return

        self.args[arg_key] = value
        self._set_parent(arg_key, value, index)

class ChunkClause(UrsinaSQLCustomExpression, exp.Expression):
    """CHUNK SIZE <n> clause attached to a table or query."""
    arg_types = {"this": True}  # this = size (Literal)

class Top(UrsinaSQLCustomExpression, exp.Expression):
    """TOP <n> -- selects first N rows."""
    arg_types = {"this": True}  # this = count (Literal)

class Bottom(UrsinaSQLCustomExpression, exp.Expression):
    """BOTTOM <n> -- like TOP but selects last N rows."""
    arg_types = {"this": True}  # this = count (Literal)

# -- Phase 2: OPTIMIZED --
class OptimizedTable(UrsinaSQLCustomExpression, exp.Expression):
    """FROM optimized <table> ( key=val, ... )
    Wraps a table source with training/optimization config.
    - this: the inner table reference (exp.Table or exp.Column)
    - expressions: list of ConfigProperty (optional config args)
    """
    arg_types = {"this": True, "expressions": False}

class OptimizedModifier(UrsinaSQLCustomExpression, exp.Expression):
    """Optimized [Inplace] <entity>
    Marks a column/parameter declaration as optimizable.
    - this: the inner expression being modified
    - inplace: boolean flag for 'Inplace' variant
    """
    arg_types = {"this": True, "inplace": False}

# -- Phase 3: WITH PARAMETERS --
class ParameterDecl(UrsinaSQLCustomExpression, exp.Expression):
    """A single parameter declaration inside WITH PARAMETERS.
    e.g. Linear(4, 16, bias=True) fc1
         Optimized Linear(16, 8, bias=True) fc2
    - this: the type expression (Anonymous function call)
    - alias: the parameter name (Identifier)
    - optimized: boolean (Optimized modifier present)
    - inplace: boolean (Inplace modifier present)
    - init_val: expression (Optional initialization value, e.g. w_tensor)
    """
    arg_types = {"this": True, "alias": True, "optimized": False, "inplace": False, "init_val": False}

class WithParameters(UrsinaSQLCustomExpression, exp.Expression):
    """WITH PARAMETERS <alias> AS (param_decl, ...)
    - this: alias identifier (e.g. 'p')
    - expressions: list of ParameterDecl
    """
    arg_types = {"this": True, "expressions": True}

# -- Phase 4: DOT JOIN and Singular PARAMETER --
class SingleParameter(UrsinaSQLCustomExpression, exp.Expression):
    """WITH PARAMETER <name> [<alias>] AS (<query>)
    - this: parameter name (Identifier)
    - alias: parameter alias (Identifier, optional)
    - expression: the subquery (Select)
    """
    arg_types = {"this": True, "alias": False, "expression": True}

class DotJoin(exp.Join):
    """DOT JOIN <table> ON (<cols>) MATCH (<cols>) USING (<op>) AS <alias>
    - this: the table source (Table)
    - on: column list for left side
    - match: column list for right side
    - method: the operation in 'using', e.g. (i*j)
    - alias: result column name
    """
    arg_types = {"this": True, "on": True, "match": True, "method": True, "alias": True}

class SoftJoin(exp.Join):
    """SOFT / SOFTMAX / QUADRATIC ATTENTION / ELASTIC(coeff) JOIN <table> ON <expr> [AS <score_alias>]
    - this: right table source (Table)
    - on: join affinity condition (EQ, And of EQs, similarity(...), cosine_similarity(...))
    - norm: normalizer string ('entmax15', 'softmax', 'quadratic_attention', 'elastic')
    - coeff: learnable tensor or static scalar literal when norm == 'elastic'
    - score_alias: optional alias identifier for the exposed normalized score tensor
    """
    arg_types = {"this": True, "on": False, "norm": False, "coeff": False, "score_alias": False}

class SoftWhere(exp.Where):
    """SOFT WHERE <condition> (replaces boolean row filtering with smooth sigmoid weighting)"""
    arg_types = {"this": True}

class SoftIf(UrsinaSQLCustomExpression, exp.Expression):
    """SOFT IF <cond> THEN <true_expr> [ELSE <false_expr>] END"""
    arg_types = {"this": True, "true": True, "false": False}

class SoftCase(UrsinaSQLCustomExpression, exp.Expression):
    """SOFT / SOFTMAX / ELASTIC(coeff) CASE WHEN c1 THEN v1 ... [ELSE d] END"""
    arg_types = {"ifs": True, "default": False, "norm": False, "coeff": False}

# -- Phase 5: Fuzzy / LLM Matching --
class FuzzyIS(UrsinaSQLCustomExpression, exp.Binary):
    """Fuzzy equality operator: expr1 IS expr2"""
    arg_types = {"this": True, "expression": True, "bindings": False}

class FuzzyIsNot(UrsinaSQLCustomExpression, exp.Binary):
    """Fuzzy inequality operator: expr1 IS NOT expr2"""
    arg_types = {"this": True, "expression": True, "bindings": False}

class Similar(UrsinaSQLCustomExpression, exp.Binary):
    """LLM Similarity matching: expr1 IS SIMILAR TO expr2 [WEIGHT w] `[llm_ctx]` [treshold]
    - this: left expression
    - expression: right expression
    - weight: optional weight literal
    - context: optional LLMContext node
    - treshold: optional Treshold node
    - bindings: optional FuzzySetBinding node
    """
    arg_types = {"this": True, "expression": True, "weight": False, "context": False, "treshold": False, "bindings": False}

class LLMContext(UrsinaSQLCustomExpression, exp.Expression):
    """USING LANGUAGE ... CONTEXT ... MODEL ..."""
    arg_types = {"language": False, "context": False, "model": False}

class Treshold(UrsinaSQLCustomExpression, exp.Expression):
    """WITH [HARD] TRESHOLD val"""
    arg_types = {"this": True, "hard": False}

class Around(UrsinaSQLCustomExpression, exp.Binary):
    """Approximate datetime matching: ts AROUND '...'"""
    arg_types = {"this": True, "expression": True}

class CronFString(UrsinaSQLCustomExpression, exp.Expression):
    """f'*/{step_min} {start_hour}-{end_hour} {date_start},{date_end} * *'"""
    arg_types = {"this": True, "expressions": True}

class FuzzySetItem(UrsinaSQLCustomExpression, exp.Expression):
    """<name> AS [LEARNABLE] <SHAPE>(params)"""
    arg_types = {"this": True, "shape": True, "learnable": False}

class FuzzySetDef(UrsinaSQLCustomExpression, exp.Expression):
    """ALTER TABLE <table> ADD FUZZY SET <name> = [LEARNABLE] <SHAPE>(params)"""
    arg_types = {"this": True, "name": True, "shape": True, "learnable": False}

class FuzzySetCTE(UrsinaSQLCustomExpression, exp.Expression):
    """WITH FUZZY SETS (<name> AS <SHAPE>(params), ...)"""
    arg_types = {"expressions": True}

class FuzzySetBinding(UrsinaSQLCustomExpression, exp.Expression):
    """BINDING FUZZY SETS (<name> AS <SHAPE>(params), ...)"""
    arg_types = {"expressions": True}

# -- Phase 2c: Pure Differentiable Functions & Bounded Recursion --
class WithFunction(UrsinaSQLCustomExpression, exp.Expression):
    """FUNCTION <name>(<p1>, <p2>, ...) AS (<expr>) inside WITH block."""
    arg_types = {"this": True, "params": False, "expression": True}

class BoundedLoop(UrsinaSQLCustomExpression, exp.Expression):
    """<base_select> (REPEAT|SCAN) <K> [AS <var>] <step_select> inside CTE body."""
    arg_types = {"this": True, "expression": True, "steps": True, "step_var": False, "mode": True}

# -- Phase 5: GANFIS Macro --
class GanfisRule(UrsinaSQLCustomExpression, exp.Expression):
    """WHEN <when_expr> THEN <then_expr> inside GANFIS RULES block."""
    arg_types = {"when_expr": True, "then_expr": True}

class GanfisMacro(UrsinaSQLCustomExpression, exp.Expression):
    """GANFIS(<norm_type>, <kwargs>) RULES ( ... )"""
    arg_types = {"norm_func": True, "rules": True}

# -- Phase 6: Custom Operators --
class Implies(UrsinaSQLCustomExpression, exp.Binary):
    """Logical IMPLIES operator: a -> b"""
    arg_types = {"this": True, "expression": True}

class Equivalent(UrsinaSQLCustomExpression, exp.Binary):
    """Logical EQUIVALENT WITH operator: a <-> b"""
    arg_types = {"this": True, "expression": True}

class Iff(Equivalent):
    """Logical IFF operator (canonical synonym for EQUIVALENT WITH): a IFF b"""
    arg_types = {"this": True, "expression": True}

class NotTrue(UrsinaSQLCustomExpression, exp.Expression):
    """Comprehensive negation: NOT TRUE(expr)"""
    arg_types = {"this": True}

class NotFalse(UrsinaSQLCustomExpression, exp.Expression):
    """Comprehensive negation: NOT FALSE(expr)"""
    arg_types = {"this": True}

class WithPattern(UrsinaSQLCustomExpression, exp.Binary):
    """Regex pattern predicate: expr WITH PATTERN '...' [CASE SENSITIVE|INSENSITIVE]"""
    arg_types = {"this": True, "expression": True, "sensitivity": False}

class ForAll(UrsinaSQLCustomExpression, exp.Expression):
    """Universal quantifier: `FOR ALL (<formula> USING <table> [guard] | <dom> [alias] [guard] : <formula>)`"""
    arg_types = {"this": True, "source": True, "on": False, "cross_ok": False, "syntax": False}

class ThereExists(UrsinaSQLCustomExpression, exp.Expression):
    """Existential quantifier: `THERE EXISTS (<formula> USING <table> [guard] | <dom> [alias] [guard] : <formula>)`"""
    arg_types = {"this": True, "source": True, "on": False, "cross_ok": False, "syntax": False}

class LetBinding(UrsinaSQLCustomExpression, exp.Expression):
    """Immutable declarative LET binding: LET <name> [AS <type>] = <expr>"""
    arg_types = {"this": True, "dtype": False, "expression": False, "is_variable": False}

class DefineDomain(UrsinaSQLCustomExpression, exp.Expression):
    """Domain declaration: DEFINE DOMAIN <name> AS (<query>) | <type> [CHECK (<expr>)]"""
    arg_types = {"this": True, "dtype": False, "check": False, "query": False}

class DefineSchema(UrsinaSQLCustomExpression, exp.Expression):
    """Schema-on-read contract: DEFINE SCHEMA ON <target> (<col> <type_or_domain>, ...)"""
    arg_types = {"this": True, "expressions": True}

class DefineRelation(UrsinaSQLCustomExpression, exp.Expression):
    """Parameterized relation: DEFINE RELATION <name>[<T,...>](...) AS (<body_stmt>) [MAX_DEPTH K]"""
    arg_types = {"this": True, "type_params": False, "params": False, "expression": True, "max_depth": False}

class DefinePredicate(UrsinaSQLCustomExpression, exp.Expression):
    """First-class predicate: DEFINE PREDICATE <name>[<T,...>](...) AS (<body_expr_or_select>) [MAX_DEPTH K]"""
    arg_types = {"this": True, "type_params": False, "params": False, "expression": True, "max_depth": False}

class HolArrowType(UrsinaSQLCustomExpression, exp.Expression):
    """Higher-order arrow/constructor type: FUNCTION(...) RETURNS ... | PREDICATE(...) | RELATION(...)"""
    arg_types = {"kind": True, "params": False, "returns": False}

class DefineType(UrsinaSQLCustomExpression, exp.Expression):
    """Type declaration/alias: DEFINE TYPE <name> [AS <hol_type_expr>]"""
    arg_types = {"this": True, "dtype": False}

class DefineFunction(UrsinaSQLCustomExpression, exp.Expression):
    """Higher-order/generic function: DEFINE FUNCTION <name>[<T,...>](...) [RETURNS ...] AS (<body>) [MAX_DEPTH K]"""
    arg_types = {"this": True, "type_params": False, "params": False, "returns": False, "expression": True, "max_depth": False}

class LambdaExpr(UrsinaSQLCustomExpression, exp.Expression):
    """Anonymous higher-order lambda: LAMBDA (params) [->] expr"""
    arg_types = {"params": False, "this": True, "arrow": False}

class LambdaCall(UrsinaSQLCustomExpression, exp.Expression):
    """Immediate or curried invocation: (<lambda>)(args) or fn(a)(b)"""
    arg_types = {"this": True, "expressions": False}

class ForAllFamily(UrsinaSQLCustomExpression, exp.Expression):
    """Finite higher-order universal quantifier: FOR ALL [PREDICATE|RELATION|FUNCTION] P IN (...) : formula"""
    arg_types = {"binder": True, "kind": False, "family": True, "this": True, "syntax": False}

class ThereExistsFamily(UrsinaSQLCustomExpression, exp.Expression):
    """Finite higher-order existential quantifier: THERE EXISTS [PREDICATE|RELATION|FUNCTION] P IN (...) : formula"""
    arg_types = {"binder": True, "kind": False, "family": True, "this": True, "syntax": False}

class FolProgram(UrsinaSQLCustomExpression, exp.Expression):
    """Declarative FOL preamble statements followed by a trailing query."""
    arg_types = {"expressions": True, "query": False, "trailing_decls": False}

class XOR(UrsinaSQLCustomExpression, exp.Binary):
    """Logical XOR operator: a XOR b"""
    arg_types = {"this": True, "expression": True}
    def error_messages(self, args=None): return []

class FuzzyAnd(UrsinaSQLCustomExpression, exp.Binary):
    arg_types = {"this": True, "expression": True, "variant": True}

class FuzzyOr(UrsinaSQLCustomExpression, exp.Binary):
    arg_types = {"this": True, "expression": True, "variant": True}

class Matmul(UrsinaSQLCustomExpression, exp.Binary):
    """Matrix Multiplication operator: a @ b"""
    arg_types = {"this": True, "expression": True}
    def error_messages(self, args=None): return []

# ==============================================
# Custom Dialect
# ==============================================

def _custom_datatype_sql(self, expression):
    """Fallback generator for unhandled datatypes (like TENSOR) returning just the raw string"""
    from sqlglot.generator import Generator as BaseGenerator
    fol_param = expression.args.get("fol_param")
    if expression.this == exp.DataType.Type.UNKNOWN:
        # sqlglot might parse 'Tensor' as UNKNOWN datatype with a custom text
        text = expression.args.get("custom")
        if text:
            return f"{text} AT {fol_param}" if fol_param is not None else text
    sql = BaseGenerator.datatype_sql(self, expression)
    if fol_param is not None:
        return f"{sql} AT {fol_param}"
    return sql

class UrsinaSQL(Dialect):
    """Custom dialect with UrsinaSQL extensions."""

    class Tokenizer(Tokenizer):
        BYTE_STRINGS = [(prefix + q, q) for q in Tokenizer.QUOTES for prefix in ("b", "B")]
        RAW_STRINGS = [(prefix + q, q) for q in Tokenizer.QUOTES for prefix in ("r", "R")]
        
        KEYWORDS = {
            **Tokenizer.KEYWORDS,
            "AROUND": TokenType.VAR,
            "CHUNK": TokenType.VAR,
            "BOTTOM": TokenType.VAR,
            "CONTEXT": TokenType.VAR,
            "CROSS_OK": TokenType.VAR,
            "DEFINE": TokenType.VAR,
            "DOMAIN": TokenType.VAR,
            "DOT": TokenType.VAR,
            "EQUIVALENT": TokenType.VAR,
            "FUZZY": TokenType.VAR,
            "HARD": TokenType.VAR,
            "IFF": TokenType.VAR,
            "IMPLIES": TokenType.VAR,
            "INPLACE": TokenType.VAR,
            "LANGUAGE": TokenType.VAR,
            "LEARNABLE": TokenType.VAR,
            "LET": TokenType.VAR,
            "MATCH": TokenType.VAR,
            "MODEL": TokenType.VAR,
            "PARAMETER": TokenType.VAR,
            "PARAMETERS": TokenType.VAR,
            "PATTERN": TokenType.VAR,
            "PREDICATE": TokenType.VAR,
            "RELATION": TokenType.VAR,
            "SCHEMA": TokenType.VAR,
            "SIMILAR": TokenType.VAR,
            "TRESHOLD": TokenType.VAR,
            "WEIGHT": TokenType.VAR,
            "XOR": TokenType.VAR,
            "BINDING": TokenType.VAR,
            "MAX_DEPTH": TokenType.VAR,
            "REPEAT": TokenType.VAR,
            "SCAN": TokenType.VAR,
            "**": TokenType.DSTAR,
        }

    class Parser(Parser):
        # Remove PLACEHOLDER from COLUMN_OPERATORS to prevent ? from being parsed as JSONBContains
        COLUMN_OPERATORS = {k: v for k, v in Parser.COLUMN_OPERATORS.items() if k != TokenType.PLACEHOLDER}
        
        # Add matrix multiplication (@ mapped to PARAMETER in tokens) to the factor precedence group,
        # and Python-style ** power operator to EXPONENT so ((i-j)**2) parses identically to Lark.
        FACTOR = {
            **Parser.FACTOR,
            TokenType.PARAMETER: Matmul, 
        }
        EXPONENT = {
            **Parser.EXPONENT,
            TokenType.DSTAR: exp.Pow,
        }

        # Custom keywords that should NOT be consumed as table aliases
        _URSINA_RESERVED = {
            "AROUND", "CHUNK", "BOTTOM", "CONTEXT", "CROSS_OK", "DEFINE", "DOMAIN", "DOT",
            "EQUIVALENT", "HARD", "IFF", "IMPLIES", "INPLACE", "LANGUAGE", "LET", "MATCH", "MODEL",
            "OPTIMIZED", "PARAMETER", "PARAMETERS", "PATTERN", "PREDICATE", "RELATION", "SCHEMA",
            "MONOTONIC", "MONOTONICTENSOR", "MONOTONIC_TENSOR",
            "SIMILAR", "SIZE", "TOP", "TRESHOLD", "WEIGHT", "XOR", "FUZZY", "SETS", "SET", "BINDING", "LEARNABLE",
            "SOFT", "SOFTMAX", "ELASTIC", "ANTI", "EXCLUSIVE",
            "REPEAT", "SCAN", "MAX_DEPTH"
        }

        def _parse_types(self, **kwargs):
            index = self._index
            if self._curr and self._curr.token_type == TokenType.STRUCT:
                self._advance()
                if self._match(TokenType.L_PAREN):
                    fields = []
                    while self._curr and self._curr.token_type != TokenType.R_PAREN:
                        field_name = self._parse_id_var()
                        if not field_name:
                            break
                        
                        # check for [ size ]
                        if self._match(TokenType.L_BRACKET):
                            size = self._parse_number()
                            self._match(TokenType.R_BRACKET)
                        else:
                            size = None
                            
                        fields.append(exp.ColumnDef(
                            this=field_name,
                            kind=exp.DataType(this=exp.DataType.Type.FLOAT, expressions=[size] if size else [])
                        ))
                        
                        self._match(TokenType.COMMA)
                    
                    self._match(TokenType.R_PAREN)
                    return exp.DataType(
                        this=exp.DataType.Type.STRUCT,
                        expressions=fields,
                        nested=True
                    )
                else:
                    self._retreat(index)
            
            dtype = super()._parse_types(**kwargs)
            if dtype:
                def _parse_fol_param():
                    num_tok = self._parse_number()
                    if num_tok is None:
                        return None
                    val = getattr(num_tok, "name", str(num_tok))
                    if self._match(TokenType.DOT):
                        frac_tok = self._parse_number()
                        if frac_tok is not None:
                            val = f"{val}.{getattr(frac_tok, 'name', str(frac_tok))}"
                    return val

                # Handle UrsinaSQL @backend / @threshold or AT threshold suffix for types
                if self._match(TokenType.PARAMETER):
                    num_str = _parse_fol_param()
                    if num_str is not None:
                        dtype.set("fol_param", num_str)
                    else:
                        backend = self._parse_id_var()
                        if backend:
                            dtype.set("backend", getattr(backend, "this", str(backend)))
                elif self._match_text_seq("AT"):
                    num_str = _parse_fol_param()
                    if num_str is not None:
                        dtype.set("fol_param", num_str)
                    else:
                        p_var = self._parse_id_var()
                        if p_var:
                            dtype.set("fol_param", getattr(p_var, "this", str(p_var)))
            return dtype

        def _parse_fuzzy_set_items(self):
            self._match(TokenType.L_PAREN)
            expressions = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                name = self._parse_string() or self._parse_id_var()
                if self._match(TokenType.EQ):
                    pass # handle '=' as alternative to 'AS'
                else:
                    self._match(TokenType.ALIAS)
                shape = self._parse_function() or self._parse_id_var()
                expressions.append(FuzzySetItem(this=name, shape=shape, learnable=False))
                self._match(TokenType.COMMA)
            self._match(TokenType.R_PAREN)
            return expressions

        def _parse_alter(self):
            index = self._index
            
            # _parse_alter is called *after* ALTER is matched, so we don't match it here.
            # but sqlglot's _parse_alter uses `start = self._prev`
            start = self._prev
            
            if self._match(TokenType.TABLE):
                table = self._parse_table_parts(schema=True)
                if self._match_text_seq("ADD", "FUZZY", "SET"):
                    name = self._parse_string() or self._parse_id_var()
                    self._match(TokenType.EQ)
                    shape = self._parse_function() or self._parse_id_var()
                    return FuzzySetDef(this=table, name=name, shape=shape, learnable=False)
            
            self._retreat(index)
            # Re-set self._prev because we retreated
            self._prev = start
            return super()._parse_alter()

        def _parse_fuzzy_set_binding(self):
            if not self._match_text_seq("BINDING", "FUZZY", "SETS"):
                return None
            return FuzzySetBinding(expressions=self._parse_fuzzy_set_items())


        def _parse_table_alias(self, alias_tokens=None):
            """Skip alias parsing if token is a reserved UrsinaSQL keyword, unless it's explicitly used as an alias."""
            if self._curr:
                upper = self._curr.text.upper()
                if upper == "ELASTIC" and self._next and self._next.token_type == TokenType.L_PAREN:
                    return None
                if (
                    self._curr.token_type == TokenType.VAR
                    and upper in self._URSINA_RESERVED
                    and not (self._next and self._next.token_type in (TokenType.ALIAS, TokenType.L_PAREN))
                ):
                    return None
                if upper == "ANTI" and self._next and self._next.token_type in (TokenType.OUTER, TokenType.JOIN):
                    return None
            return super()._parse_table_alias(alias_tokens=alias_tokens)

        def _parse_conjunction(self):
            this = self._parse_equality()
            while self._match(TokenType.AND):
                if self._match(TokenType.DCOLON):
                    if self._match_texts(["EINSTEIN", "LUKASIEWICZ", "ZADEH", "DRASTIC", "NILPOTENT", "HAMACHER"]):
                        variant = self._prev.text.upper()
                        expression = self._parse_equality()
                        this = FuzzyAnd(this=this, expression=expression, variant=exp.var(variant))
                    else:
                        self.raise_error("Expected a valid fuzzy variant after AND::")
                else:
                    expression = self._parse_equality()
                    this = exp.And(this=this, expression=expression)
            return this

        def _parse_disjunction(self):
            this = self._parse_conjunction()
            while self._match(TokenType.OR):
                if self._match(TokenType.DCOLON):
                    if self._match_texts(["EINSTEIN", "LUKASIEWICZ", "ZADEH", "DRASTIC", "NILPOTENT", "HAMACHER"]):
                        variant = self._prev.text.upper()
                        expression = self._parse_conjunction()
                        this = FuzzyOr(this=this, expression=expression, variant=exp.var(variant))
                    else:
                        self.raise_error("Expected a valid fuzzy variant after OR::")
                else:
                    expression = self._parse_conjunction()
                    this = exp.Or(this=this, expression=expression)
            return this
        # ---- Statement-level override ----
        def _parse(self, parse_method, raw_tokens, sql=None):
            expressions = super()._parse(parse_method, raw_tokens, sql=sql)
            if (
                parse_method is self.__class__._parse_statement
                and len(expressions) > 1
            ):
                fol_decl_types = (LetBinding, DefineDomain, DefineSchema, DefineRelation, DefinePredicate, DefineType, DefineFunction)

                def _has_fol_decl(n):
                    if isinstance(n, fol_decl_types):
                        return True
                    if isinstance(n, ConfigBlock) and isinstance(n.args.get("query"), fol_decl_types):
                        return True
                    return False

                if any(_has_fol_decl(e) for e in expressions if e is not None):
                    top_cfg = None
                    unwrapped = []
                    for e in expressions:
                        if e is None:
                            continue
                        if isinstance(e, ConfigBlock) and not unwrapped and top_cfg is None:
                            top_cfg = e
                            if e.args.get("query") is not None:
                                unwrapped.append(e.args.get("query"))
                        else:
                            unwrapped.append(e)

                    decls = []
                    query_node = None
                    trailing_decls = []
                    extra_queries = []
                    for item in unwrapped:
                        if isinstance(item, fol_decl_types):
                            if query_node is None:
                                decls.append(item)
                            else:
                                trailing_decls.append(item)
                        else:
                            if query_node is None:
                                query_node = item
                            else:
                                extra_queries.append(item)
                    if not extra_queries:
                        prog = FolProgram(
                            expressions=decls,
                            query=query_node,
                            trailing_decls=trailing_decls if trailing_decls else None,
                        )
                        if top_cfg is not None:
                            top_cfg.set("query", prog)
                            return [top_cfg]
                        return [prog]
            return expressions

        def _is_fol_decl_start(self) -> bool:
            if not self._curr:
                return False
            word = self._curr.text.upper()
            if word == "LET":
                return True
            if word == "DEFINE" and self._next and self._next.text.upper() in ("DOMAIN", "SCHEMA", "RELATION", "PREDICATE", "TYPE", "FUNCTION"):
                return True
            return False

        def _parse_fol_type(self, allow_hol: bool = True):
            if not self._curr:
                return None
            if (
                self._curr.text.upper() == "TEMPORARY"
                and self._next
                and self._next.token_type == TokenType.TABLE
            ):
                self._advance()
                self._advance()
                return exp.DataType(this=exp.DataType.Type.UNKNOWN, custom="TEMPORARY TABLE")
            if self._curr.token_type == TokenType.TABLE or self._curr.text.upper() == "TABLE":
                self._advance()
                return exp.DataType(this=exp.DataType.Type.UNKNOWN, custom="TABLE")
            if allow_hol:
                upper_kw = self._curr.text.upper()
                if (
                    (self._curr.token_type == TokenType.FUNCTION or upper_kw == "FUNCTION")
                    and self._next
                    and self._next.token_type == TokenType.L_PAREN
                ):
                    self._advance()  # FUNCTION
                    self._advance()  # (
                    param_types = []
                    while self._curr and self._curr.token_type != TokenType.R_PAREN:
                        pt = self._parse_fol_type(allow_hol=True)
                        if pt is None:
                            break
                        param_types.append(pt)
                        if not self._match(TokenType.COMMA):
                            break
                    self._match(TokenType.R_PAREN)
                    if self._curr and self._curr.text.upper() == "RETURNS":
                        self._advance()
                    else:
                        self.raise_error("Expected RETURNS after FUNCTION(...) parameter types")
                    ret_type = self._parse_fol_type(allow_hol=True)
                    return HolArrowType(
                        kind=exp.Literal.string("FUNCTION"),
                        params=param_types if param_types else None,
                        returns=ret_type,
                    )
                if upper_kw in ("PREDICATE", "RELATION") and not (
                    self._next and self._next.token_type == TokenType.EQ
                ):
                    self._advance()
                    param_types = []
                    if self._match(TokenType.L_PAREN):
                        while self._curr and self._curr.token_type != TokenType.R_PAREN:
                            pt = self._parse_fol_type(allow_hol=True)
                            if pt is None:
                                break
                            param_types.append(pt)
                            if not self._match(TokenType.COMMA):
                                break
                        self._match(TokenType.R_PAREN)
                    return HolArrowType(
                        kind=exp.Literal.string(upper_kw),
                        params=param_types if param_types else None,
                    )
            return self._parse_types()

        def _parse_type_params(self):
            tparams = []
            if self._match(TokenType.LT):
                while self._curr and self._curr.token_type != TokenType.GT:
                    tid = self._parse_id_var()
                    if tid is None:
                        break
                    tparams.append(tid)
                    if not self._match(TokenType.COMMA):
                        break
                self._match(TokenType.GT)
            return tparams

        def _parse_typed_params(self):
            params = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                p_id = self._parse_id_var()
                if p_id is None:
                    break
                p_type = self._parse_fol_type()
                params.append(exp.ColumnDef(this=p_id, kind=p_type))
                if not self._match(TokenType.COMMA):
                    break
            return params

        def _parse_let_binding(self):
            self._advance()  # LET
            name_id = self._parse_id_var()
            dtype = None
            is_variable = False
            rhs = None
            if self._match(TokenType.ALIAS):
                save_idx = self._index
                parsed_type = self._parse_fol_type()
                if (
                    parsed_type is not None
                    and self._curr
                    and self._curr.text.upper() == "VARIABLE"
                ):
                    self._advance()  # VARIABLE
                    dtype = parsed_type
                    is_variable = True
                    if self._match(TokenType.ALIAS):
                        rhs = self._parse_disjunction()
                    return LetBinding(this=name_id, dtype=dtype, expression=rhs, is_variable=True)
                if parsed_type is not None and self._curr and self._curr.token_type == TokenType.EQ:
                    dtype = parsed_type
                else:
                    self._retreat(save_idx)
                    rhs = self._parse_disjunction()
                    return LetBinding(this=name_id, dtype=None, expression=rhs, is_variable=False)
            if self._match(TokenType.EQ):
                rhs = self._parse_disjunction()
            return LetBinding(this=name_id, dtype=dtype, expression=rhs, is_variable=is_variable)

        def _parse_define_domain(self):
            self._advance()  # DEFINE
            self._advance()  # DOMAIN
            dom_name = self._parse_id_var()
            self._match(TokenType.ALIAS)
            if self._curr and self._curr.token_type == TokenType.L_PAREN:
                query = self._parse_wrapped(self._parse_statement)
                return DefineDomain(this=dom_name, query=query)
            dtype = self._parse_fol_type()
            check_expr = None
            if self._curr and self._curr.text.upper() == "CHECK":
                self._advance()
                check_expr = self._parse_wrapped(self._parse_disjunction)
            return DefineDomain(this=dom_name, dtype=dtype, check=check_expr)

        def _parse_define_schema(self):
            self._advance()  # DEFINE
            self._advance()  # SCHEMA
            self._match(TokenType.ON)
            target = self._parse_id_var()
            self._match(TokenType.L_PAREN)
            cols = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                col_id = self._parse_id_var()
                if col_id is None:
                    break
                col_type = self._parse_fol_type(allow_hol=False)
                if col_type is None:
                    col_type = self._parse_id_var()
                cols.append(exp.ColumnDef(this=col_id, kind=col_type))
                if not self._match(TokenType.COMMA):
                    break
            self._match(TokenType.R_PAREN)
            return DefineSchema(this=target, expressions=cols)

        def _parse_define_relation(self):
            self._advance()  # DEFINE
            self._advance()  # RELATION
            rel_name = self._parse_id_var()
            type_params = self._parse_type_params()
            self._match(TokenType.L_PAREN)
            params = self._parse_typed_params()
            self._match(TokenType.R_PAREN)
            self._match(TokenType.ALIAS)
            self._match(TokenType.L_PAREN)
            body = self._parse_statement()
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() in ("REPEAT", "SCAN")
            ):
                mode = self._curr.text.upper()
                self._advance()
                steps_expr = self._parse_unary()
                step_var = self._parse_id_var() if self._match(TokenType.ALIAS) else None
                step_stmt = self._parse_statement()
                body = BoundedLoop(
                    this=body,
                    expression=step_stmt,
                    steps=steps_expr,
                    step_var=step_var,
                    mode=mode,
                )
            self._match(TokenType.R_PAREN)
            max_depth = None
            if self._curr and self._curr.text.upper() == "MAX_DEPTH":
                self._advance()
                max_depth = self._parse_unary()
            return DefineRelation(
                this=rel_name,
                type_params=type_params if type_params else None,
                params=params,
                expression=body,
                max_depth=max_depth,
            )

        def _parse_define_predicate(self):
            self._advance()  # DEFINE
            self._advance()  # PREDICATE
            pred_name = self._parse_id_var()
            type_params = self._parse_type_params()
            self._match(TokenType.L_PAREN)
            params = self._parse_typed_params()
            self._match(TokenType.R_PAREN)
            self._match(TokenType.ALIAS)
            self._match(TokenType.L_PAREN)
            if self._curr and self._curr.token_type in (TokenType.SELECT, TokenType.WITH):
                body = self._parse_statement()
            else:
                body = self._parse_disjunction()
            self._match(TokenType.R_PAREN)
            max_depth = None
            if self._curr and self._curr.text.upper() == "MAX_DEPTH":
                self._advance()
                max_depth = self._parse_unary()
            return DefinePredicate(
                this=pred_name,
                type_params=type_params if type_params else None,
                params=params,
                expression=body,
                max_depth=max_depth,
            )

        def _parse_define_type(self):
            self._advance()  # DEFINE
            self._advance()  # TYPE
            type_name = self._parse_id_var()
            dtype = None
            if self._match(TokenType.ALIAS):
                dtype = self._parse_fol_type(allow_hol=True)
            return DefineType(this=type_name, dtype=dtype)

        def _parse_define_function(self):
            self._advance()  # DEFINE
            self._advance()  # FUNCTION
            fn_name = self._parse_id_var()
            type_params = self._parse_type_params()
            self._match(TokenType.L_PAREN)
            params = self._parse_typed_params()
            self._match(TokenType.R_PAREN)
            returns_t = None
            if self._curr and self._curr.text.upper() == "RETURNS":
                self._advance()
                returns_t = self._parse_fol_type(allow_hol=True)
            self._match(TokenType.ALIAS)
            self._match(TokenType.L_PAREN)
            if self._curr and self._curr.token_type in (TokenType.SELECT, TokenType.WITH):
                body = self._parse_statement()
                if (
                    self._curr
                    and self._curr.token_type == TokenType.VAR
                    and self._curr.text.upper() in ("REPEAT", "SCAN")
                ):
                    mode = self._curr.text.upper()
                    self._advance()
                    steps_expr = self._parse_unary()
                    step_var = self._parse_id_var() if self._match(TokenType.ALIAS) else None
                    step_stmt = self._parse_statement()
                    body = BoundedLoop(
                        this=body,
                        expression=step_stmt,
                        steps=steps_expr,
                        step_var=step_var,
                        mode=mode,
                    )
            else:
                body = self._parse_disjunction()
            self._match(TokenType.R_PAREN)
            max_depth = None
            if self._curr and self._curr.text.upper() == "MAX_DEPTH":
                self._advance()
                max_depth = self._parse_unary()
            return DefineFunction(
                this=fn_name,
                type_params=type_params if type_params else None,
                params=params,
                returns=returns_t,
                expression=body,
                max_depth=max_depth,
            )

        def _parse_fol_decl(self):
            word = self._curr.text.upper()
            if word == "LET":
                return self._parse_let_binding()
            if word == "DEFINE" and self._next:
                kind = self._next.text.upper()
                if kind == "DOMAIN":
                    return self._parse_define_domain()
                if kind == "SCHEMA":
                    return self._parse_define_schema()
                if kind == "RELATION":
                    return self._parse_define_relation()
                if kind == "TYPE":
                    return self._parse_define_type()
                if kind == "FUNCTION":
                    return self._parse_define_function()
            return self._parse_define_predicate()

        def _parse_single_statement(self):
            """Parse a single non-FOL-program SQL statement (CONFIG or SELECT/WITH/...)."""
            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "CONFIG":
                return self._parse_config_block()

            # Handle SELECT TOP/BOTTOM <n> ...
            top_bottom_node = None
            top_bottom_key = None

            if (
                self._curr
                and self._curr.token_type == TokenType.SELECT
                and self._next
                and self._next.token_type == TokenType.VAR
                and self._next.text.upper() in ("TOP", "BOTTOM")
            ):
                word = self._next.text.upper()
                save_index = self._index

                self._advance()
                self._advance()
                count = self._parse_number()

                if word == "TOP" and count:
                    top_bottom_node = Top(this=count)
                    top_bottom_key = "top"
                elif word == "BOTTOM" and count:
                    top_bottom_node = Bottom(this=count)
                    top_bottom_key = "bottom"

                self._retreat(save_index)
                del self._tokens[save_index + 1: save_index + 3]
                if hasattr(self, '_tokens_size'):
                    self._tokens_size -= 2

            result = super()._parse_statement()

            if result and top_bottom_node:
                result.set(top_bottom_key, top_bottom_node)

            # Check for CHUNK SIZE <n> at the end of the query
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "CHUNK"
            ):
                self._advance()
                if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "SIZE":
                    self._advance()
                    size = self._parse_number()
                    if size and result:
                        result.set("chunk", ChunkClause(this=size))

            return result

        def _parse_statement(self):
            """Intercept FOL preamble programs (`decl; ...; query`), standalone FOL decls, config, and TOP/BOTTOM."""
            if self._is_fol_decl_start():
                first_decl = self._parse_fol_decl()
                if not self._match(TokenType.SEMICOLON):
                    return first_decl
                decls = [first_decl]
                query_node = None
                trailing_decls = []
                while self._curr:
                    while self._match(TokenType.SEMICOLON):
                        pass
                    if not self._curr:
                        break
                    if self._is_fol_decl_start():
                        d = self._parse_fol_decl()
                        if query_node is None:
                            decls.append(d)
                        else:
                            trailing_decls.append(d)
                    else:
                        q = self._parse_single_statement()
                        if query_node is None:
                            query_node = q
                    if not self._match(TokenType.SEMICOLON):
                        break
                return FolProgram(
                    expressions=decls,
                    query=query_node,
                    trailing_decls=trailing_decls if trailing_decls else None,
                )

            result = self._parse_single_statement()

            if (
                self._curr
                and self._curr.token_type == TokenType.SEMICOLON
                and self._next
            ):
                save_semi = self._index
                while self._match(TokenType.SEMICOLON):
                    pass
                if self._is_fol_decl_start():
                    trailing_decls = []
                    while self._curr:
                        while self._match(TokenType.SEMICOLON):
                            pass
                        if not self._curr:
                            break
                        if self._is_fol_decl_start():
                            trailing_decls.append(self._parse_fol_decl())
                        else:
                            break
                        if not self._match(TokenType.SEMICOLON):
                            break
                    if trailing_decls:
                        return FolProgram(
                            expressions=[],
                            query=result,
                            trailing_decls=trailing_decls,
                        )
                self._retreat(save_semi)

            return result
        def _parse_config_block(self):
            self._advance()  # consume 'config'
            self._match(TokenType.L_BRACE)

            properties = []
            while self._curr and self._curr.token_type != TokenType.R_BRACE:
                prop = self._parse_config_property()
                if prop:
                    properties.append(prop)
                self._match(TokenType.COMMA)

            self._match(TokenType.R_BRACE)
            if self._curr and self._curr.text.upper() == "CONFIG":
                query = self._parse_config_block()
            elif self._curr:
                query = self._parse_statement()
            else:
                query = None
            return ConfigBlock(expressions=properties, query=query)

        def _parse_config_property(self):
            if not self._curr:
                return None
            key = self._curr.text
            self._advance()
            self._match(TokenType.EQ)
            value = self._parse_config_value()
            return ConfigProperty(this=exp.Literal.string(key), expression=value)

        def _parse_config_value(self):
            if not self._curr:
                return exp.Literal.string("")
            tok = self._curr

            if tok.token_type == TokenType.VAR and tok.text in ("True", "False"):
                self._advance()
                return exp.Boolean(this=tok.text == "True")
            if tok.token_type == TokenType.TRUE:
                self._advance()
                return exp.Boolean(this=True)
            if tok.token_type == TokenType.FALSE:
                self._advance()
                return exp.Boolean(this=False)
            if tok.token_type == TokenType.STRING:
                self._advance()
                return exp.Literal.string(tok.text)
            if tok.token_type == TokenType.NUMBER:
                self._advance()
                return exp.Literal.number(tok.text)
            if tok.token_type == TokenType.L_BRACE:
                return self._parse_config_dict()
            if tok.token_type == TokenType.L_BRACKET:
                return self._parse_config_list()
            self._advance()
            return exp.Literal.string(tok.text)

        def _parse_config_dict(self):
            self._advance()
            pairs = []
            while self._curr and self._curr.token_type != TokenType.R_BRACE:
                key = exp.Literal.string(self._curr.text)
                self._advance()
                self._match(TokenType.COLON)
                value = self._parse_config_value()
                pairs.append(ConfigProperty(this=key, expression=value))
                self._match(TokenType.COMMA)
            self._match(TokenType.R_BRACE)
            return exp.Tuple(expressions=pairs)

        def _parse_config_list(self):
            self._advance()
            items = []
            while self._curr and self._curr.token_type != TokenType.R_BRACKET:
                items.append(self._parse_config_value())
                self._match(TokenType.COMMA)
            self._match(TokenType.R_BRACKET)
            return exp.Array(expressions=items)



        def _parse_from(self, **kwargs):
            """Override to parse OPTIMIZED and BATCH SIZE in FROM clause."""
            # Check for: FROM optimized <table> ( ... )
            # We need to peek past FROM to see if OPTIMIZED follows.
            # _parse_from hasn't consumed FROM yet at this point?
            # Actually, super()._parse_from() handles FROM consumption.
            # We'll call super first, then check for BATCH SIZE.
            # For OPTIMIZED, we need to intercept BEFORE super.

            # Peek: if next tokens after FROM are OPTIMIZED ...
            optimized_detected = False
            if (
                self._curr
                and self._curr.token_type == TokenType.FROM
                and self._next
                and self._next.token_type == TokenType.VAR
                and self._next.text.upper() == "OPTIMIZED"
            ):
                optimized_detected = True
                # Remove the OPTIMIZED token so super parses FROM <table> normally
                opt_idx = self._index + 1
                self._tokens.pop(opt_idx)
                if hasattr(self, '_tokens_size'):
                    self._tokens_size -= 1

            from_node = super()._parse_from(**kwargs)
            if from_node is None:
                return from_node

            # If OPTIMIZED was detected, wrap the table in OptimizedTable
            # sqlglot already parsed forward(loss = ..., lr = ...) as:
            # Table(this=Anonymous(this='forward', expressions=[EQ(...), ...]))
            # We extract the EQ args and convert to ConfigProperty nodes.
            if optimized_detected:
                inner_table = from_node.this
                opt_args = []
                table_inner = inner_table.args.get("this")
                if isinstance(table_inner, exp.Anonymous) and table_inner.expressions:
                    for eq_node in table_inner.expressions:
                        if isinstance(eq_node, exp.EQ):
                            key_name = eq_node.this.name
                            opt_args.append(ConfigProperty(
                                this=exp.Literal.string(key_name),
                                expression=eq_node.expression,
                            ))
                    # Replace Anonymous with simple Identifier for the table name
                    inner_table.set("this", exp.Identifier(this=table_inner.this))

                opt_table = OptimizedTable(
                    this=inner_table,
                    expressions=opt_args if opt_args else None,
                )
                from_node.set("this", opt_table)

            # Check for CHUNK SIZE <n> immediately after the table
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "CHUNK"
            ):
                self._advance()  # consume CHUNK
                if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "SIZE":
                    self._advance()  # consume SIZE
                    size = self._parse_number()
                    if size:
                        from_node.this.set("chunk", ChunkClause(this=size))

            return from_node

        def _parse_opt_arg(self):
            """Parse: key = <expression> inside optimized table args.
            Values can be full SQL expressions like cross_entropy(logits, target).
            """
            if not self._curr:
                return None
            key = self._curr.text
            self._advance()  # consume key
            self._match(TokenType.EQ)
            # Use sqlglot's native expression parser for the value
            value = self._parse_assignment()
            return ConfigProperty(this=exp.Literal.string(key), expression=value)

        def _parse_optimized_modifier(self):
            """Parse: Optimized [Inplace] <expr>
            Call this when self._curr is OPTIMIZED.
            Returns OptimizedModifier wrapping the next expression.
            """
            self._advance()  # consume OPTIMIZED
            inplace = False
            if self._curr:
                if self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "INPLACE":
                    inplace = True
                    self._advance()  # consume INPLACE
                elif self._curr.text.upper() == "IN" and self._next and self._next.text.upper() == "PLACE":
                    inplace = True
                    self._advance()  # consume IN
                    self._advance()  # consume PLACE
            # The next tokens form the entity being modified (e.g., Tensor(...), Linear(...))
            inner = self._parse_unary()
            return OptimizedModifier(this=inner, inplace=inplace)

        def _parse_unary(self):
            """Override to allow OPTIMIZED and NOT TRUE/FALSE(...) prefix operators."""
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "OPTIMIZED"
            ):
                return self._parse_optimized_modifier()
            if (
                self._curr
                and self._curr.token_type == TokenType.NOT
                and self._next
                and self._next.token_type in (TokenType.TRUE, TokenType.FALSE)
                and self._index + 2 < len(self._tokens)
                and self._tokens[self._index + 2].token_type == TokenType.L_PAREN
            ):
                self._advance()  # NOT
                is_true = self._curr.token_type == TokenType.TRUE
                self._advance()  # TRUE / FALSE
                inner = self._parse_wrapped(self._parse_disjunction)
                return NotTrue(this=inner) if is_true else NotFalse(this=inner)
            return super()._parse_unary()

        def _parse_function(self, functions=None, anonymous=False, **kwargs):
            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "GANFIS":
                self._advance()
                self._match(TokenType.L_PAREN)
                norm_type = self._curr.text.upper() if self._curr else "SOFTMAX"
                self._advance()
                
                kwargs = []
                while self._curr and self._curr.token_type != TokenType.R_PAREN:
                    self._match(TokenType.COMMA)
                    if self._curr and self._curr.token_type != TokenType.R_PAREN:
                        # sqlglot expression parsing handles `key=value` as EQ nodes
                        kwargs.append(self._parse_expression())
                self._match(TokenType.R_PAREN)
                
                if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "RULES":
                    self._advance()
                self._match(TokenType.L_PAREN)
                
                rules = []
                while self._curr and self._curr.token_type != TokenType.R_PAREN:
                    if self._curr and self._curr.token_type == TokenType.WHEN:
                        self._advance()
                        when_expr = self._parse_expression()
                        
                        # handle THEN
                        if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "THEN":
                            self._advance()
                        elif self._curr and self._curr.token_type == TokenType.THEN:
                            self._advance()
                            
                        then_expr = self._parse_expression()
                        rules.append(GanfisRule(when_expr=when_expr, then_expr=then_expr))
                    else:
                        break
                    
                    if self._curr and self._curr.token_type == TokenType.COMMA:
                        self._advance()
                self._match(TokenType.R_PAREN)
                
                return GanfisMacro(
                    norm_func=exp.Anonymous(
                        this=norm_type, 
                        expressions=kwargs
                    ),
                    rules=rules
                )
            
            return self._wrap_chained_ho_calls(
                super()._parse_function(functions=functions, anonymous=anonymous, **kwargs)
            )

        # ---- Phase 3 & 4: WITH PARAMETERS / PARAMETER ----
        def _parse_with(self, skip_with_token=False):
            """Override to handle WITH PARAMETERS, WITH PARAMETER, and WITH FUZZY SETS."""
            if skip_with_token:
                # This could be more recursion, but super()._parse_with doesn't handle ours
                # So we iterate here
                pass
            else:
                if not self._match(TokenType.WITH):
                    return None

            recursive = self._match(TokenType.RECURSIVE)
            params = []
            ctes = []

            while True:
                # Check for PARAMETERS (plural)
                if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "PARAMETERS":
                    self._advance()
                    alias_name = self._curr.text
                    self._advance()
                    self._match(TokenType.ALIAS)
                    self._match(TokenType.L_PAREN)
                    p_decls = []
                    while self._curr and self._curr.token_type != TokenType.R_PAREN:
                        p_decls.append(self._parse_parameter_decl())
                        self._match(TokenType.COMMA)
                    self._match(TokenType.R_PAREN)
                    params.append(WithParameters(this=exp.Identifier(this=alias_name), expressions=p_decls))

                # Check for PARAMETER (singular)
                elif self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "PARAMETER":
                    self._advance()
                    name = self._curr.text
                    self._advance()
                    # Optional alias
                    alias = None
                    if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() != "AS":
                        alias = self._curr.text
                        self._advance()
                    self._match(TokenType.ALIAS)
                    query = self._parse_wrapped(self._parse_statement)
                    params.append(SingleParameter(
                        this=exp.Identifier(this=name),
                        alias=exp.Identifier(this=alias) if alias else None,
                        expression=query
                    ))

                # Check for FUZZY SETS (...)
                elif self._match_text_seq("FUZZY", "SETS"):
                    params.append(FuzzySetCTE(expressions=self._parse_fuzzy_set_items()))

                # Check for FOL/HOL declarative items inside WITH: LET, DEFINE DOMAIN/SCHEMA/RELATION/PREDICATE/TYPE/FUNCTION
                elif self._is_fol_decl_start():
                    params.append(self._parse_fol_decl())

                # Check for bare WITH FUNCTION name(p1, p2) AS (expr)
                elif self._curr and (
                    self._curr.token_type == TokenType.FUNCTION
                    or (self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "FUNCTION")
                ):
                    params.append(self._parse_with_function())

                # Standard CTE (with optional REPEAT/SCAN and MAX_DEPTH)
                else:
                    ctes.append(self._parse_cte())

                if not self._match(TokenType.COMMA):
                    break

            with_node = exp.With(expressions=ctes, recursive=recursive)
            if params:
                # We store them in a list under 'params' arg
                with_node.set("params", params)
            return with_node

        def _parse_with_function(self):
            """Parse: FUNCTION <name>([p1, p2, ...]) AS (<expr>)"""
            self._advance()  # consume FUNCTION
            fn_name = self._parse_id_var()
            self._match(TokenType.L_PAREN)
            fn_params = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                p_id = self._parse_id_var()
                if p_id is not None:
                    fn_params.append(p_id)
                if not self._match(TokenType.COMMA):
                    break
            self._match(TokenType.R_PAREN)
            self._match(TokenType.ALIAS)
            self._match(TokenType.L_PAREN)
            body = self._parse_disjunction()
            self._match(TokenType.R_PAREN)
            return WithFunction(this=fn_name, params=fn_params, expression=body)

        def _parse_cte(self):
            """Parse CTE with optional REPEAT/SCAN bounded loop and optional MAX_DEPTH K."""
            index = self._index
            alias_id = self._parse_id_var()
            if alias_id is not None and self._match(TokenType.ALIAS) and self._match(TokenType.L_PAREN):
                first = self._parse_statement()
                if (
                    self._curr
                    and self._curr.token_type == TokenType.VAR
                    and self._curr.text.upper() in ("REPEAT", "SCAN")
                ):
                    mode = self._curr.text.upper()
                    self._advance()
                    steps_expr = self._parse_unary()
                    step_var = self._parse_id_var() if self._match(TokenType.ALIAS) else None
                    step_stmt = self._parse_statement()
                    body = BoundedLoop(
                        this=first,
                        expression=step_stmt,
                        steps=steps_expr,
                        step_var=step_var,
                        mode=mode,
                    )
                else:
                    body = first
                self._match(TokenType.R_PAREN)
                max_depth = None
                if (
                    self._curr
                    and self._curr.token_type == TokenType.VAR
                    and self._curr.text.upper() == "MAX_DEPTH"
                ):
                    self._advance()
                    max_depth = self._parse_unary()
                cte = exp.CTE(this=body, alias=exp.TableAlias(this=alias_id))
                if max_depth is not None:
                    cte.set("max_depth", max_depth)
                return cte
            self._retreat(index)
            return super()._parse_cte()

        def _parse_soft_prefix(self, target_keyword: TokenType):
            """
            Parse optional sparse-simplex normalizer prefix before JOIN or CASE:
              SOFT <target>          -> ('entmax15', None)
              SOFTMAX <target>       -> ('softmax', None)
              ELASTIC(expr) <target> -> ('elastic', expr)
            """
            if not self._curr:
                return None
            idx = self._index
            word = self._curr.text.upper()
            if word == "SOFT" and self._next and self._next.token_type == target_keyword:
                self._advance()
                self._advance()
                return ("entmax15", None)
            if word == "SOFTMAX" and self._next and self._next.token_type == target_keyword:
                self._advance()
                self._advance()
                return ("softmax", None)
            if word == "ELASTIC" and self._next and self._next.token_type == TokenType.L_PAREN:
                self._advance()  # ELASTIC
                self._advance()  # (
                coeff = self._parse_disjunction()
                if not self._match(TokenType.R_PAREN):
                    self._retreat(idx)
                    return None
                if self._curr and self._curr.token_type == target_keyword:
                    self._advance()
                    return ("elastic", coeff)
                self._retreat(idx)
                return None
            return None

        # ---- Phase 4: DOT JOIN, SOFT JOIN, EXCLUSIVE / ANTI OUTER JOIN ----
        def _parse_join(self, skip_join_token=False, **kwargs):
            """Override to handle DOT JOIN, SOFT/SOFTMAX/ELASTIC JOIN, ANTI OUTER / EXCLUSIVE JOIN, and reject ambiguous bare OUTER JOIN."""
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "DOT"
                and self._next
                and self._next.token_type == TokenType.JOIN
            ):
                self._advance() # consume DOT
                self._advance() # consume JOIN
                
                table = self._parse_table()
                
                # ON (...)
                self._match(TokenType.ON)
                left_cols = self._parse_wrapped(self._parse_column_def_list)
                
                # MATCH (...)
                if not (self._curr and self._curr.text.upper() == "MATCH"):
                    self.raise_error("Expected MATCH after DOT JOIN ON")
                self._advance()
                right_cols = self._parse_wrapped(self._parse_column_def_list)
                
                # USING (...)
                self._match(TokenType.USING)
                method = self._parse_wrapped(self._parse_dot_join_method)
                
                # AS <alias>
                self._match(TokenType.ALIAS)
                alias = self._parse_id_var()
                
                return DotJoin(this=table, on=left_cols, match=right_cols, method=method, alias=alias)

            if (
                self._curr
                and self._curr.text.upper() == "QUADRATIC"
                and self._next
                and self._next.text.upper() == "ATTENTION"
                and self._index + 2 < len(self._tokens)
                and self._tokens[self._index + 2].token_type == TokenType.JOIN
            ):
                self._advance()  # QUADRATIC
                self._advance()  # ATTENTION
                self._advance()  # JOIN
                table = self._parse_table()
                on_expr = None
                score_alias = None
                if self._match(TokenType.ON):
                    on_expr = self._parse_disjunction()
                    if self._match(TokenType.ALIAS):
                        score_alias = self._parse_id_var()
                return SoftJoin(
                    this=table,
                    on=on_expr,
                    norm=exp.Literal.string("quadratic_attention"),
                    coeff=None,
                    score_alias=score_alias,
                )

            soft_meta = self._parse_soft_prefix(TokenType.JOIN)
            if soft_meta is not None:
                norm_name, coeff_expr = soft_meta
                table = self._parse_table()
                on_expr = None
                score_alias = None
                if self._match(TokenType.ON):
                    on_expr = self._parse_disjunction()
                    if self._match(TokenType.ALIAS):
                        score_alias = self._parse_id_var()
                return SoftJoin(
                    this=table,
                    on=on_expr,
                    norm=exp.Literal.string(norm_name),
                    coeff=coeff_expr,
                    score_alias=score_alias,
                )

            if self._curr and self._curr.text.upper() == "EXCLUSIVE" and self._next and self._next.token_type == TokenType.JOIN:
                self._advance()  # EXCLUSIVE
                self._advance()  # JOIN
                table = self._parse_table()
                on_expr = self._parse_disjunction() if self._match(TokenType.ON) else None
                return exp.Join(this=table, method="EXCLUSIVE", on=on_expr)

            if (
                self._curr
                and self._curr.text.upper() == "ANTI"
                and self._next
                and self._next.token_type == TokenType.OUTER
            ):
                idx = self._index
                self._advance()  # ANTI
                self._advance()  # OUTER
                if self._match(TokenType.JOIN):
                    table = self._parse_table()
                    on_expr = self._parse_disjunction() if self._match(TokenType.ON) else None
                    return exp.Join(this=table, method="ANTI_OUTER", on=on_expr)
                self._retreat(idx)

            join_node = super()._parse_join(skip_join_token=skip_join_token, **kwargs)
            if join_node is not None:
                if not join_node.args.get("side") and (join_node.args.get("kind") or "").upper() == "OUTER" and not join_node.args.get("method"):
                    self.raise_error(
                        "Bare OUTER JOIN is ambiguous; use FULL [OUTER] JOIN for full outer join, "
                        "or ANTI OUTER JOIN / EXCLUSIVE JOIN for full join without inner join."
                    )
            return join_node

        def _parse_query_modifiers(self, this):
            """Extend sqlglot modifiers to accept `SOFT WHERE <cond>` cleanly alongside standard modifiers."""
            this = super()._parse_query_modifiers(this)
            if (
                isinstance(this, self.MODIFIABLES)
                and self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "SOFT"
                and self._next
                and self._next.token_type == TokenType.WHERE
            ):
                if this.args.get("where"):
                    self.raise_error("Found multiple WHERE / SOFT WHERE clauses", token=self._curr)
                self._advance()  # SOFT
                self._advance()  # WHERE
                this.set("where", SoftWhere(this=self._parse_disjunction()))
                this = super()._parse_query_modifiers(this)
            return this

        def _parse_column_def_list(self):
            cols = []
            while True:
                cols.append(self._parse_column())
                if not self._match(TokenType.COMMA):
                    break
            return exp.Tuple(expressions=cols)

        def _parse_dot_join_method(self):
            # Parse (i*j) or ((i-j)**2) etc.
            # According to grammar:
            # dot_join_condition_einsum : i * j
            # dot_join_condition_cdist_minkowski : ((i - j) ** p)
            return self._parse_expression()

        def _parse_soft_expr(self):
            """Parse SOFT IF / SOFT CASE / SOFTMAX CASE / ELASTIC(...) CASE expressions."""
            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "SOFT":
                if self._next and self._next.text.upper() == "IF":
                    self._advance()  # SOFT
                    self._advance()  # IF
                    cond = self._parse_disjunction()
                    if not self._match(TokenType.THEN):
                        self.raise_error("Expected THEN in SOFT IF expression")
                    true_expr = self._parse_disjunction()
                    false_expr = None
                    if self._match(TokenType.ELSE):
                        false_expr = self._parse_disjunction()
                    if not self._match(TokenType.END):
                        self.raise_error("Expected END after SOFT IF expression")
                    return SoftIf(this=cond, true=true_expr, false=false_expr)

            soft_case_meta = self._parse_soft_prefix(TokenType.CASE)
            if soft_case_meta is not None:
                norm_name, coeff_expr = soft_case_meta
                ifs = []
                default = None
                while self._match(TokenType.WHEN):
                    cond = self._parse_disjunction()
                    if not self._match(TokenType.THEN):
                        self.raise_error("Expected THEN in SOFT CASE branch")
                    then_val = self._parse_disjunction()
                    ifs.append(exp.If(this=cond, true=then_val))
                if not ifs:
                    self.raise_error("SOFT CASE requires at least one WHEN ... THEN branch")
                if self._match(TokenType.ELSE):
                    default = self._parse_disjunction()
                if not self._match(TokenType.END):
                    self.raise_error("Expected END after SOFT CASE expression")
                return SoftCase(
                    ifs=ifs,
                    default=default,
                    norm=exp.Literal.string(norm_name),
                    coeff=coeff_expr,
                )
            return None

        def _scan_fol_quant_syntax(self) -> str:
            paren_d = 0
            saw_qmark = False
            idx = self._index
            n_toks = len(self._tokens)
            while idx < n_toks:
                tok = self._tokens[idx]
                if tok.token_type == TokenType.L_PAREN:
                    paren_d += 1
                elif tok.token_type == TokenType.R_PAREN:
                    if paren_d == 0:
                        break
                    paren_d -= 1
                elif paren_d == 0:
                    if tok.token_type == TokenType.PLACEHOLDER:
                        saw_qmark = True
                    elif tok.token_type == TokenType.USING:
                        return "using"
                    elif tok.token_type == TokenType.COLON and not saw_qmark:
                        return "domain"
                idx += 1
            return "using"

        def _parse_callable_list(self):
            items = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                item = self._parse_disjunction()
                if item is not None:
                    items.append(item)
                if not self._match(TokenType.COMMA):
                    break
            return items

        def _parse_fol_quantifier(self):
            """Parse FOR ALL / THERE EXISTS in FOL (USING / domain) and HOL finite-family forms."""
            if not (self._curr and self._next):
                return None
            is_forall = self._curr.token_type == TokenType.FOR and self._next.token_type == TokenType.ALL
            is_exists = self._curr.text.upper() == "THERE" and self._next.token_type == TokenType.EXISTS
            if not (is_forall or is_exists):
                return None
            if self._index + 2 >= len(self._tokens):
                return None
            tok2 = self._tokens[self._index + 2]
            klass_ho = ForAllFamily if is_forall else ThereExistsFamily

            # Prefix HOL form: FOR ALL P IN (...) : (<formula>)
            if tok2.token_type != TokenType.L_PAREN:
                if (
                    self._index + 4 < len(self._tokens)
                    and self._tokens[self._index + 3].token_type == TokenType.IN
                    and self._tokens[self._index + 4].token_type == TokenType.L_PAREN
                ):
                    self._advance()  # FOR / THERE
                    self._advance()  # ALL / EXISTS
                    binder = self._parse_id_var()
                    self._match(TokenType.IN)
                    self._match(TokenType.L_PAREN)
                    family = self._parse_callable_list()
                    self._match(TokenType.R_PAREN)
                    self._match(TokenType.COLON)
                    self._match(TokenType.L_PAREN)
                    formula = self._parse_disjunction()
                    self._match(TokenType.R_PAREN)
                    return klass_ho(
                        binder=binder,
                        kind=None,
                        family=family,
                        this=formula,
                        syntax=exp.Literal.string("prefix"),
                    )
                return None

            self._advance()  # FOR / THERE
            self._advance()  # ALL / EXISTS
            self._advance()  # (

            # Check parenthesized HOL family form:
            # FOR ALL ([PREDICATE|RELATION|FUNCTION] P IN (...) : <formula>)
            save_ho = self._index
            maybe_kind = None
            if self._curr and (
                self._curr.token_type == TokenType.FUNCTION
                or self._curr.text.upper() in ("PREDICATE", "RELATION", "FUNCTION")
            ) and self._next and self._next.token_type != TokenType.IN:
                maybe_kind = exp.Literal.string(self._curr.text.upper())
                self._advance()
            if (
                self._curr
                and self._next
                and self._next.token_type == TokenType.IN
                and self._index + 2 < len(self._tokens)
                and self._tokens[self._index + 2].token_type == TokenType.L_PAREN
            ):
                binder = self._parse_id_var()
                self._match(TokenType.IN)
                self._match(TokenType.L_PAREN)
                family = self._parse_callable_list()
                self._match(TokenType.R_PAREN)
                self._match(TokenType.COLON)
                formula = self._parse_disjunction()
                self._match(TokenType.R_PAREN)
                return klass_ho(
                    binder=binder,
                    kind=maybe_kind,
                    family=family,
                    this=formula,
                    syntax=exp.Literal.string("paren"),
                )
            self._retreat(save_ho)

            syntax = self._scan_fol_quant_syntax()
            on_expr = None
            cross_ok = False

            if syntax == "domain":
                dom_id = self._parse_id_var()
                alias_id = None
                if (
                    self._curr
                    and self._curr.token_type not in (TokenType.ON, TokenType.COLON)
                    and self._curr.text.upper() not in self._URSINA_RESERVED
                ):
                    alias_id = self._parse_id_var()
                source = exp.Table(
                    this=dom_id,
                    alias=exp.TableAlias(this=alias_id) if alias_id is not None else None,
                )
                if self._match(TokenType.ON):
                    on_expr = self._parse_disjunction()
                elif self._curr and self._curr.text.upper() == "CROSS_OK":
                    self._advance()
                    cross_ok = True
                self._match(TokenType.COLON)
                formula = self._parse_disjunction()
            else:
                formula = self._parse_disjunction()
                self._match(TokenType.USING)
                source = self._parse_table()
                if self._match(TokenType.ON):
                    on_expr = self._parse_disjunction()
                elif self._curr and self._curr.text.upper() == "CROSS_OK":
                    self._advance()
                    cross_ok = True

            self._match(TokenType.R_PAREN)
            klass = ForAll if is_forall else ThereExists
            return klass(
                this=formula,
                source=source,
                on=on_expr,
                cross_ok=cross_ok,
                syntax=exp.Literal.string(syntax),
            )

        def _parse_ho_call_args(self):
            args = []
            while self._curr and self._curr.token_type != TokenType.R_PAREN:
                arg = self._parse_disjunction()
                if arg is not None:
                    args.append(arg)
                if not self._match(TokenType.COMMA):
                    break
            self._match(TokenType.R_PAREN)
            return args

        def _wrap_chained_ho_calls(self, res):
            if isinstance(res, (exp.Anonymous, exp.Func, LambdaCall)) and self._curr and self._curr.token_type == TokenType.L_PAREN:
                while self._match(TokenType.L_PAREN):
                    args = self._parse_ho_call_args()
                    res = LambdaCall(this=res, expressions=args if args else None)
            return res

        def _parse_hol_lambda(self):
            self._advance()  # LAMBDA
            self._match(TokenType.L_PAREN)
            params = self._parse_typed_params()
            self._match(TokenType.R_PAREN)
            has_arrow = self._match(TokenType.ARROW)
            body = self._parse_disjunction()
            return LambdaExpr(params=params, this=body, arrow=bool(has_arrow))

        def _parse_lambda_or_call(self):
            if (
                self._curr
                and self._curr.text.upper() == "LAMBDA"
                and self._next
                and self._next.token_type == TokenType.L_PAREN
            ):
                return self._parse_hol_lambda()
            if (
                self._curr
                and self._curr.token_type == TokenType.L_PAREN
                and self._next
                and self._next.text.upper() == "LAMBDA"
                and self._index + 2 < len(self._tokens)
                and self._tokens[self._index + 2].token_type == TokenType.L_PAREN
            ):
                self._advance()  # (
                lam = self._parse_hol_lambda()
                self._match(TokenType.R_PAREN)
                node = lam
                saw_call = False
                while self._match(TokenType.L_PAREN):
                    saw_call = True
                    args = self._parse_ho_call_args()
                    node = LambdaCall(this=node, expressions=args if args else None)
                return node if saw_call else exp.Paren(this=node)
            return None

        def _parse_column(self):
            fol_q = self._parse_fol_quantifier()
            if fol_q is not None:
                return fol_q
            hol_lam = self._parse_lambda_or_call()
            if hol_lam is not None:
                return hol_lam
            soft_expr = self._parse_soft_expr()
            if soft_expr is not None:
                return soft_expr
            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.lower() == 'f':
                if self._next and self._next.token_type in (TokenType.STRING, TokenType.IDENTIFIER):
                    self._advance() # consume 'f'
                    expr = self._parse_string()
                    import re
                    if expr:
                        raw_str = expr.name.strip("'").strip('"')
                        col_names = re.findall(r'\{([A-Za-z_][A-Za-z0-9_]*)\}', raw_str)
                        columns = [exp.Column(this=exp.Identifier(this=c, quoted=False)) for c in col_names]
                        return CronFString(this=exp.Literal(this=raw_str, is_string=True), expressions=columns)
            return super()._parse_column()
            
        def _parse_primary(self):
            fol_q = self._parse_fol_quantifier()
            if fol_q is not None:
                return fol_q
            hol_lam = self._parse_lambda_or_call()
            if hol_lam is not None:
                return hol_lam
            soft_expr = self._parse_soft_expr()
            if soft_expr is not None:
                return soft_expr

            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.lower() == 'f':
                if self._next and self._next.token_type in (TokenType.STRING, TokenType.IDENTIFIER):
                    self._advance() # consume 'f'
                    expr = self._parse_string()
                    import re
                    if expr:
                        raw_str = expr.name.strip("'").strip('"')
                        col_names = re.findall(r'\{([A-Za-z_][A-Za-z0-9_]*)\}', raw_str)
                        columns = [exp.Column(this=exp.Identifier(this=c, quoted=False)) for c in col_names]
                        return CronFString(this=exp.Literal(this=raw_str, is_string=True), expressions=columns)
            return self._wrap_chained_ho_calls(super()._parse_primary())

        def _parse_is(self, this):
            """Override to handle IS SIMILAR TO and fuzzy IS."""
            index = self._index
            negate = self._match(TokenType.NOT)
            
            # Check for SIMILAR TO (tokenized as a single token by sqlglot)
            if self._match(TokenType.SIMILAR_TO):
                expression = self._parse_bitwise()
                
                weight = None
                if self._curr and self._curr.text.upper() == "WEIGHT":
                    self._advance()
                    weight = self._parse_number()
                
                context = None
                if self._curr and self._curr.text.upper() == "USING":
                    context = self._parse_llm_context()
                    
                treshold = None
                if self._curr and self._curr.text.upper() == "WITH":
                    treshold = self._parse_treshold()
                    
                bindings = self._parse_fuzzy_set_binding()

                similar_node = Similar(this=this, expression=expression, weight=weight, context=context, treshold=treshold, bindings=bindings)
                return exp.Not(this=similar_node) if negate else similar_node

            # Standard IS NULL / TRUE / FALSE
            is_null_or_bool = self._parse_null() or self._parse_boolean()
            if is_null_or_bool:
                node = exp.Is(this=this, expression=is_null_or_bool)
                return exp.Not(this=node) if negate else node

            # If not standard IS, treat as fuzzy IS
            expression = self._parse_bitwise()
            if expression:
                bindings = self._parse_fuzzy_set_binding()
                klass = FuzzyIsNot if negate else FuzzyIS
                return klass(this=this, expression=expression, bindings=bindings)

            self._retreat(index)
            return None

        def _parse_around(self):
            this = self._parse_range()
            while self._curr and (
                self._curr.text.upper() == "AROUND"
                or (
                    self._curr.token_type == TokenType.WITH
                    and self._next
                    and self._next.text.upper() == "PATTERN"
                )
            ):
                if self._curr.text.upper() == "AROUND":
                    self._advance()
                    expr = self._parse_range()
                    this = Around(this=this, expression=expr)
                else:
                    self._advance()  # WITH
                    self._advance()  # PATTERN
                    expr = self._parse_range()
                    sens = None
                    if (
                        self._curr
                        and self._curr.token_type == TokenType.CASE
                        and self._next
                        and self._next.text.upper() in ("SENSITIVE", "INSENSITIVE")
                    ):
                        self._advance()
                        sens = exp.Literal.string(self._curr.text.upper())
                        self._advance()
                    this = WithPattern(this=this, expression=expr, sensitivity=sens)
            return this

        def _parse_comparison(self):
            """Override to handle AROUND operator via _parse_around."""
            this = self._parse_around()
            while self._match_set(self.COMPARISON):
                klass = self.COMPARISON[self._prev.token_type]
                this = klass(this=this, expression=self._parse_around())
            return this

        def _parse_llm_context(self):
            """Parse: USING [LANGUAGE l] [CONTEXT c] [MODEL m]"""
            self._advance() # consume USING
            kwargs = {}
            while self._curr and self._curr.text.upper() in ["LANGUAGE", "CONTEXT", "MODEL"]:
                key = self._curr.text.lower()
                self._advance()
                val = self._parse_bitwise() # usually a string literal
                kwargs[key] = val
            return LLMContext(**kwargs)

        def _parse_treshold(self):
            """Parse: WITH [HARD] TRESHOLD val"""
            index = self._index
            self._advance() # consume WITH
            
            is_hard = False
            if self._curr and self._curr.text.upper() == "HARD":
                is_hard = True
                self._advance()
                
            if self._curr and self._curr.text.upper() == "TRESHOLD":
                self._advance()
                val = self._parse_number()
                return Treshold(this=val, hard=is_hard)
            
            self._retreat(index)
            return None

        def _parse_disjunction(self):
            """Override to start the boolean logic chain at EQUIVALENT (Phase 6), and also parse ternary ? and IF/THEN/ELSE expressions."""
            if self._curr and self._curr.text.upper() == 'IF':
                index = self._index
                self._advance()
                cond = self._parse_disjunction()
                if self._curr and self._curr.text.upper() == 'THEN':
                    self._advance()
                true_expr = self._parse_disjunction()
                if self._curr and self._curr.text.upper() == 'ELSE':
                    self._advance()
                    false_expr = self._parse_disjunction()
                    return exp.If(this=cond, true=true_expr, false=false_expr)
                
                self._retreat(index)

            this = self._parse_equivalent()
            if not this:
                return this
            
            if self._match(TokenType.PLACEHOLDER): # ?
                index = self._index
                true_expr = self._parse_disjunction()
                if self._match(TokenType.COLON):
                    false_expr = self._parse_disjunction()
                    return exp.If(this=this, true=true_expr, false=false_expr)
                self._retreat(index)
            
            if self._curr and self._curr.text.upper() == 'IF':
                index = self._index
                self._advance()
                cond = self._parse_disjunction()
                if self._curr and self._curr.text.upper() == 'ELSE':
                    self._advance()
                    false_expr = self._parse_disjunction()
                    return exp.If(this=cond, true=this, false=false_expr)
                self._retreat(index)
                
            return this

        def _parse_equivalent(self):
            """EQUIVALENT [WITH] / IFF logic."""
            this = self._parse_implies()
            while self._curr and self._curr.text.upper() in ("EQUIVALENT", "IFF"):
                index = self._index
                kw = self._curr.text.upper()
                self._advance()
                if kw == "EQUIVALENT" and self._curr and self._curr.text.upper() == "WITH":
                    self._advance()
                expression = self._parse_implies()
                if not expression:
                    self._retreat(index)
                    break
                klass = Iff if kw == "IFF" else Equivalent
                this = klass(this=this, expression=expression)
            return this

        def _parse_implies(self):
            """IMPLIES logic."""
            this = self._parse_or()
            while self._curr and self._curr.text.upper() == "IMPLIES":
                index = self._index
                self._advance()
                expression = self._parse_or()
                if not expression:
                    self._retreat(index)
                    break
                this = Implies(this=this, expression=expression)
            return this

        def _parse_or(self):
            """Standard OR logic but using XOR as the next level."""
            this = self._parse_xor()
            while self._match_set(self.DISJUNCTION):
                klass = self.DISJUNCTION[self._prev.token_type]
                this = klass(this=this, expression=self._parse_xor())
            return this

        def _parse_xor(self):
            """XOR logic."""
            this = self._parse_conjunction()
            while self._curr and self._curr.text.upper() == "XOR":
                index = self._index
                self._advance()
                expression = self._parse_conjunction()
                if not expression:
                    self._retreat(index)
                    break
                this = XOR(this=this, expression=expression)
            return this

        def _parse_parameter_decl(self):
            """Parse a single parameter declaration:
            [Optimized [Inplace]] TypeCall(args) name
            e.g. Linear(4, 16, bias=True) fc1
                 Optimized Linear(16, 8, bias=True) fc2
            """
            optimized = False
            inplace = False

            # Check for OPTIMIZED keyword
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "OPTIMIZED"
            ):
                optimized = True
                self._advance()  # consume OPTIMIZED

                # Check for INPLACE keyword
                if self._curr:
                    if self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "INPLACE":
                        inplace = True
                        self._advance()  # consume INPLACE
                    elif self._curr.text.upper() == "IN" and self._next and self._next.text.upper() == "PLACE":
                        inplace = True
                        self._advance()  # consume IN
                        self._advance()  # consume PLACE

            # Parse the type expression: TypeName(args...)
            # This is like a function call, e.g. Linear(4, 16, bias=True)
            type_expr = self._parse_primary()
            
            if not type_expr and self._curr and self._curr.token_type == TokenType.VAR:
                # Fallback: if _parse_primary failed (why?), try to parse as function or identifier
                if self._curr.text.upper() in ["TENSOR", "MYTENSOR", "LINEAR", "MODULE", "MONOTONICTENSOR", "MONOTONIC_TENSOR", "MONOTONIC"]: 
                     type_expr = self._parse_function() or self._parse_id_var()
                else:
                     type_expr = self._parse_id_var()

            # Parse the parameter name (alias)
            param_name = None
            if self._curr and self._curr.token_type == TokenType.VAR:
                param_name = self._curr.text
                self._advance()

            init_val = None
            if self._match(TokenType.EQ):
                init_val = self._parse_bitwise()

            return ParameterDecl(
                this=type_expr,
                alias=exp.Identifier(this=param_name) if param_name else None,
                optimized=optimized,
                inplace=inplace,
                init_val=init_val,
            )

    class Generator(Generator):
        TRANSFORMS = {
            **Generator.TRANSFORMS,
            # Phase 7a: Helper Functions
            exp.Anonymous: lambda self, e: self.function_fallback(e),
        }

        def function_fallback(self, expression):
            """Handle custom functions or fallback to standard generation."""
            name = expression.this.upper()
            if name in ("SIMILARITY", "COSINE_SIMILARITY", "MANHATTAN_DISTANCE", "EUCLIDEAN_DISTANCE"):
                return f"{name}({', '.join(self.sql(e) for e in expression.expressions)})"

            # Fallback to standard generation for other functions
            return self.function_fallback_standard(expression)

        def function_fallback_standard(self, expression):
            # Default behavior: name(arg1, arg2, ...) - preserve original identifier casing
            name = expression.this
            return f"{name}({', '.join(self.sql(e) for e in expression.expressions)})"

        # -- Config --
        def configblock_sql(self, expression):
            props = expression.args.get("expressions", [])
            lines = []
            for p in props:
                key = p.this.this
                val = self._config_val(p.expression)
                lines.append(f"    {key} = {val}")
            body = "config {\n" + ",\n".join(lines) + "\n}"
            query = expression.args.get("query")
            if query:
                return f"{body}\n{self.generate(query)}"
            return body

        def configproperty_sql(self, expression):
            key = expression.this.this
            val = self._config_val(expression.expression)
            return f"{key} = {val}"

        def _config_val(self, node):
            if isinstance(node, exp.Boolean):
                return "True" if node.this else "False"
            if isinstance(node, exp.Literal):
                if node.args.get("is_string"):
                    return f"'{node.this}'"
                return str(node.this)
            if isinstance(node, exp.Tuple):
                pairs = []
                for item in node.expressions:
                    k = self._config_val(item.this)
                    v = self._config_val(item.expression)
                    pairs.append(f"{k}: {v}")
                return "{" + ", ".join(pairs) + "}"
            if isinstance(node, exp.Array):
                items = [self._config_val(i) for i in node.expressions]
                return "[" + ", ".join(items) + "]"
            return self.generate(node)

        # -- BATCH SIZE --
        def batchclause_sql(self, expression):
            size = self.sql(expression, "this")
            return f"BATCH SIZE {size}"

        # -- CHUNK SIZE --
        def chunkclause_sql(self, expression):
            size = self.sql(expression, "this")
            return f"CHUNK SIZE {size}"

        # -- TOP --
        def top_sql(self, expression):
            count = self.sql(expression, "this")
            return f"TOP {count}"

        # -- BOTTOM --
        def bottom_sql(self, expression):
            count = self.sql(expression, "this")
            return f"BOTTOM {count}"

        def select_sql(self, expression):
            """Override to support TOP and BOTTOM near SELECT, and CHUNK SIZE at end."""
            top = expression.args.get("top")
            bottom = expression.args.get("bottom")

            sql = super().select_sql(expression)

            if top:
                n = self.sql(top, "this")
                sql = sql.replace("SELECT", f"SELECT TOP {n}", 1)
            elif bottom:
                n = self.sql(bottom, "this")
                sql = sql.replace("SELECT", f"SELECT BOTTOM {n}", 1)

            chunk = expression.args.get("chunk")
            if chunk:
                sql = sql.rstrip() + " " + self.chunkclause_sql(chunk)

            return sql

        def table_sql(self, expression, sep=" "):
            """Override to append BATCH SIZE or CHUNK SIZE after table output and use space for aliases."""
            sql = super().table_sql(expression, sep=sep)
            batch = expression.args.get("batch")
            if batch:
                sql = sql.rstrip() + " " + self.batchclause_sql(batch)
            chunk = expression.args.get("chunk")
            if chunk:
                sql = sql.rstrip() + " " + self.chunkclause_sql(chunk)
            return sql

        def anonymous_sql(self, expression):
            """Preserve casing of function names for custom UDFs and operators."""
            return self.func(
                self.sql(expression, "this"), *expression.expressions, normalize=False
            )

        # -- OPTIMIZED --
        def optimizedtable_sql(self, expression):
            """Generate: optimized <table> ( key=val, ... )"""
            inner = self.sql(expression, "this")
            args = expression.args.get("expressions")
            if args:
                props = ", ".join(self.configproperty_sql(p) for p in args)
                return f"optimized {inner} ({props})"
            return f"optimized {inner}"

        def optimizedmodifier_sql(self, expression):
            """Generate: Optimized [Inplace] <expr>"""
            inner = self.sql(expression, "this")
            inplace = expression.args.get("inplace")
            if inplace:
                return f"Optimized Inplace {inner}"
            return f"Optimized {inner}"

        # -- Phase 3: WITH PARAMETERS --
        def parameterdecl_sql(self, expression):
            """Generate: [Optimized [Inplace]] TypeCall(args) name [= init_val]"""
            parts = []
            if expression.args.get("optimized"):
                if expression.args.get("inplace"):
                    parts.append("Optimized Inplace")
                else:
                    parts.append("Optimized")
            parts.append(self.sql(expression, "this"))
            alias = expression.args.get("alias")
            if alias:
                parts.append(alias.this)
            init_val = expression.args.get("init_val")
            if init_val is not None:
                parts.append(f"= {self.sql(init_val)}")
            return " ".join(parts)

        def array_sql(self, expression):
            """Generate bracketed array syntax [a, b, ...] expected by UrsinaSQL grammar."""
            return f"[{self.expressions(expression, flat=True)}]"

        def withparameters_sql(self, expression):
            """Generate: WITH PARAMETERS <alias> AS (param_decl, ...)"""
            alias = expression.this.this
            params = expression.args.get("expressions", [])
            param_strs = ",\n            ".join(self.parameterdecl_sql(p) for p in params)
            return f"PARAMETERS {alias} AS (\n            {param_strs}\n        )"

        def with_sql(self, expression):
            """Override to prepend WITH PARAMETERS / PARAMETER blocks before CTEs."""
            params = expression.args.get("params")
            parts = []
            if params:
                for p in params:
                    parts.append(self.sql(p))
            
            ctes = expression.expressions
            if ctes:
                parts.append(", ".join(self.sql(cte) for cte in ctes))
            
            sql = "WITH "
            if expression.args.get("recursive"):
                sql += "RECURSIVE "
            
            return sql + ",\n".join(parts) + "\n"

        def singleparameter_sql(self, expression):
            """Generate: PARAMETER <name> [<alias>] AS (<query>)"""
            name = expression.this.this
            alias = expression.args.get("alias")
            alias_str = f" {alias.this}" if alias else ""
            query = self.sql(expression.args["expression"])
            return f"PARAMETER {name}{alias_str} AS {query}"

        def withfunction_sql(self, expression):
            """Generate: FUNCTION <name>(<p1>, ...) AS (<expr>)"""
            name = self.sql(expression, "this")
            fn_params = ", ".join(self.sql(p) for p in (expression.args.get("params") or []))
            body = self.sql(expression, "expression")
            return f"FUNCTION {name}({fn_params}) AS ({body})"

        def letbinding_sql(self, expression):
            """Generate: LET <name> [AS <type>] = <expr>"""
            name = self.sql(expression, "this")
            dtype = expression.args.get("dtype")
            rhs = expression.args.get("expression")
            rhs_sql = self.sql(rhs) if rhs is not None else ""
            if isinstance(rhs, (exp.Select, exp.Union, exp.With)):
                rhs_sql = f"({rhs_sql})"
            if expression.args.get("is_variable"):
                d_str = self.sql(dtype) if dtype is not None else ""
                as_part = f" AS {rhs_sql}" if rhs is not None else ""
                return f"LET {name} AS {d_str} VARIABLE{as_part}".strip()
            if dtype is not None:
                return f"LET {name} AS {self.sql(dtype)} = {rhs_sql}"
            return f"LET {name} = {rhs_sql}"

        def definedomain_sql(self, expression):
            """Generate: DEFINE DOMAIN <name> AS (<query>) | <type> [CHECK (<expr>)]"""
            name = self.sql(expression, "this")
            query = expression.args.get("query")
            if query is not None:
                q_sql = self.sql(query)
                if not isinstance(query, (exp.Subquery, exp.Paren)):
                    q_sql = f"({q_sql})"
                return f"DEFINE DOMAIN {name} AS {q_sql}"
            dtype_sql = self.sql(expression, "dtype")
            check = expression.args.get("check")
            if check is not None:
                return f"DEFINE DOMAIN {name} AS {dtype_sql} CHECK ({self.sql(check)})"
            return f"DEFINE DOMAIN {name} AS {dtype_sql}"

        def defineschema_sql(self, expression):
            """Generate: DEFINE SCHEMA ON <target> (<col> <type_or_domain>, ...)"""
            target = self.sql(expression, "this")
            cols = ", ".join(self.sql(c) for c in (expression.args.get("expressions") or []))
            return f"DEFINE SCHEMA ON {target} ({cols})"

        def _format_type_params(self, expression) -> str:
            tparams = expression.args.get("type_params") or []
            if not tparams:
                return ""
            return f"<{', '.join(self.sql(tp) for tp in tparams)}>"

        def definerelation_sql(self, expression):
            """Generate: DEFINE RELATION <name>[<T,...>](...) AS (<body>) [MAX_DEPTH K]"""
            name = self.sql(expression, "this")
            tp_part = self._format_type_params(expression)
            params = ", ".join(self.sql(p) for p in (expression.args.get("params") or []))
            body = self.sql(expression, "expression")
            md = expression.args.get("max_depth")
            md_part = f" MAX_DEPTH {self.sql(md)}" if md is not None else ""
            return f"DEFINE RELATION {name}{tp_part}({params}) AS ({body}){md_part}"

        def definepredicate_sql(self, expression):
            """Generate: DEFINE PREDICATE <name>[<T,...>](...) AS (<body>) [MAX_DEPTH K]"""
            name = self.sql(expression, "this")
            tp_part = self._format_type_params(expression)
            params = ", ".join(self.sql(p) for p in (expression.args.get("params") or []))
            body = self.sql(expression, "expression")
            md = expression.args.get("max_depth")
            md_part = f" MAX_DEPTH {self.sql(md)}" if md is not None else ""
            return f"DEFINE PREDICATE {name}{tp_part}({params}) AS ({body}){md_part}"

        def holarrowtype_sql(self, expression):
            """Generate: FUNCTION(...) RETURNS ... | PREDICATE[(...)] | RELATION[(...)]"""
            kind_node = expression.args.get("kind")
            kind = (
                kind_node.this if isinstance(kind_node, exp.Literal) else str(kind_node or "")
            ).strip().upper()
            params = expression.args.get("params") or []
            params_s = ", ".join(self.sql(p) for p in params)
            if kind == "FUNCTION":
                ret_s = self.sql(expression, "returns")
                return f"FUNCTION({params_s}) RETURNS {ret_s}"
            if params:
                return f"{kind}({params_s})"
            return kind

        def definetype_sql(self, expression):
            """Generate: DEFINE TYPE <name> [AS <hol_type_expr>]"""
            name = self.sql(expression, "this")
            dtype = expression.args.get("dtype")
            if dtype is not None:
                return f"DEFINE TYPE {name} AS {self.sql(dtype)}"
            return f"DEFINE TYPE {name}"

        def definefunction_sql(self, expression):
            """Generate: DEFINE FUNCTION <name>[<T,...>](...) [RETURNS ...] AS (<body>) [MAX_DEPTH K]"""
            name = self.sql(expression, "this")
            tp_part = self._format_type_params(expression)
            params = ", ".join(self.sql(p) for p in (expression.args.get("params") or []))
            ret_n = expression.args.get("returns")
            ret_part = f" RETURNS {self.sql(ret_n)}" if ret_n is not None else ""
            body = self.sql(expression, "expression")
            md = expression.args.get("max_depth")
            md_part = f" MAX_DEPTH {self.sql(md)}" if md is not None else ""
            return f"DEFINE FUNCTION {name}{tp_part}({params}){ret_part} AS ({body}){md_part}"

        def lambdaexpr_sql(self, expression):
            """Generate: LAMBDA (params) [->] body"""
            params = ", ".join(self.sql(p) for p in (expression.args.get("params") or []))
            arrow_s = " -> " if expression.args.get("arrow", True) else " "
            return f"LAMBDA ({params}){arrow_s}{self.sql(expression, 'this')}"

        def lambdacall_sql(self, expression):
            """Generate: (<lambda>)(args) or fn(a)(b)"""
            target = expression.this
            target_sql = f"({self.sql(target)})" if isinstance(target, LambdaExpr) else self.sql(target)
            args = ", ".join(self.sql(a) for a in (expression.expressions or []))
            return f"{target_sql}({args})"

        def _hol_family_quant_sql(self, expression, kw: str):
            binder = self.sql(expression, "binder")
            fam_s = ", ".join(self.sql(f) for f in (expression.args.get("family") or []))
            body_s = self.sql(expression, "this")
            syntax_n = expression.args.get("syntax")
            syntax = (
                syntax_n.this if isinstance(syntax_n, exp.Literal) else str(syntax_n or "paren")
            ).lower()
            if syntax == "prefix":
                return f"{kw} {binder} IN ({fam_s}) : ({body_s})"
            kind_n = expression.args.get("kind")
            kind_s = (
                (kind_n.this if isinstance(kind_n, exp.Literal) else str(kind_n or "")).strip().upper()
                if kind_n is not None
                else ""
            )
            kind_prefix = f"{kind_s} " if kind_s else ""
            return f"{kw} ({kind_prefix}{binder} IN ({fam_s}) : {body_s})"

        def forallfamily_sql(self, expression):
            return self._hol_family_quant_sql(expression, "FOR ALL")

        def thereexistsfamily_sql(self, expression):
            return self._hol_family_quant_sql(expression, "THERE EXISTS")

        def folprogram_sql(self, expression):
            """Generate semicolon-separated FOL declarations + trailing query."""
            parts = [self.sql(d) for d in (expression.args.get("expressions") or [])]
            query = expression.args.get("query")
            if query is not None:
                parts.append(self.sql(query))
            trailing = expression.args.get("trailing_decls") or []
            for d in trailing:
                parts.append(self.sql(d))
            return ";\n".join(parts)

        def _fol_quant_sql(self, expression, kw: str):
            syntax = (
                expression.args["syntax"].this
                if isinstance(expression.args.get("syntax"), exp.Literal)
                else str(expression.args.get("syntax") or "using")
            ).lower()
            source = expression.args.get("source")
            on_expr = expression.args.get("on")
            cross_ok = bool(expression.args.get("cross_ok"))
            formula_sql = self.sql(expression, "this")
            guard = ""
            if on_expr is not None:
                guard = f" ON {self.sql(on_expr)}"
            elif cross_ok:
                guard = " CROSS_OK"
            if syntax == "domain":
                if isinstance(source, exp.Table):
                    src_name = self.sql(source, "this")
                    alias_node = source.args.get("alias")
                    alias_sql = f" {self.sql(alias_node, 'this')}" if alias_node is not None else ""
                    src_sql = f"{src_name}{alias_sql}"
                else:
                    src_sql = self.sql(source)
                return f"{kw} ({src_sql}{guard} : {formula_sql})"
            return f"{kw} ({formula_sql} USING {self.sql(source)}{guard})"

        def forall_sql(self, expression):
            return self._fol_quant_sql(expression, "FOR ALL")

        def thereexists_sql(self, expression):
            return self._fol_quant_sql(expression, "THERE EXISTS")

        def withpattern_sql(self, expression):
            sens = expression.args.get("sensitivity")
            sens_part = ""
            if sens is not None:
                s_val = sens.this if isinstance(sens, exp.Literal) else str(sens)
                sens_part = f" CASE {s_val}"
            return f"{self.sql(expression, 'this')} WITH PATTERN {self.sql(expression, 'expression')}{sens_part}"

        def boundedloop_sql(self, expression):
            """Generate: <base_select> REPEAT|SCAN <K> [AS <var>] <step_select>"""
            base_sql = self.sql(expression, "this")
            mode = expression.args.get("mode") or "REPEAT"
            steps_sql = self.sql(expression, "steps")
            step_var = expression.args.get("step_var")
            var_part = f" AS {self.sql(step_var)}" if step_var is not None else ""
            step_sql = self.sql(expression, "expression")
            return f"{base_sql} {mode} {steps_sql}{var_part} {step_sql}"

        def cte_sql(self, expression):
            """Generate standard CTE SQL plus optional trailing MAX_DEPTH <K>."""
            sql = super().cte_sql(expression)
            max_depth = expression.args.get("max_depth")
            if max_depth is not None:
                sql = f"{sql} MAX_DEPTH {self.sql(max_depth)}"
            return sql

        def dotjoin_sql(self, expression):
            """Generate: DOT JOIN <table> ON (<cols>) MATCH (<cols>) USING (<op>) AS <alias>"""
            table = self.sql(expression, "this")
            on = self.sql(expression, "on")
            match = self.sql(expression, "match")
            method = self.sql(expression, "method")
            alias = self.sql(expression, "alias")
            return f" DOT JOIN {table} ON {on} MATCH {match} USING ({method}) AS {alias}"

        def _soft_prefix_sql(self, norm_node, coeff_node) -> str:
            norm = (norm_node.this if isinstance(norm_node, exp.Literal) else str(norm_node or "entmax15")).lower()
            if norm == "quadratic_attention":
                return "QUADRATIC ATTENTION"
            if norm == "softmax":
                return "SOFTMAX"
            if norm == "elastic":
                return f"ELASTIC({self.sql(coeff_node)})"
            return "SOFT"

        def softjoin_sql(self, expression):
            prefix = self._soft_prefix_sql(expression.args.get("norm"), expression.args.get("coeff"))
            table = self.sql(expression, "this")
            on = self.sql(expression, "on")
            on_str = f" ON {on}" if on else ""
            score_alias = self.sql(expression, "score_alias")
            as_str = f" AS {score_alias}" if (on and score_alias) else ""
            return f" {prefix} JOIN {table}{on_str}{as_str}"

        def join_sql(self, expression):
            method = (expression.args.get("method") or "").upper()
            if method in ("ANTI_OUTER", "EXCLUSIVE"):
                kw = "ANTI OUTER JOIN" if method == "ANTI_OUTER" else "EXCLUSIVE JOIN"
                table = self.sql(expression, "this")
                on = self.sql(expression, "on")
                on_str = f" ON {on}" if on else ""
                return f" {kw} {table}{on_str}"
            return super().join_sql(expression)

        def softwhere_sql(self, expression):
            return f" SOFT WHERE {self.sql(expression, 'this')}"

        def softif_sql(self, expression):
            cond = self.sql(expression, "this")
            true_s = self.sql(expression, "true")
            false_n = expression.args.get("false")
            else_s = f" ELSE {self.sql(false_n)}" if false_n is not None else ""
            return f"SOFT IF {cond} THEN {true_s}{else_s} END"

        def softcase_sql(self, expression):
            prefix = self._soft_prefix_sql(expression.args.get("norm"), expression.args.get("coeff"))
            branches = []
            for e in expression.args.get("ifs") or []:
                branches.append(f"WHEN {self.sql(e, 'this')} THEN {self.sql(e, 'true')}")
            default_n = expression.args.get("default")
            if default_n is not None:
                branches.append(f"ELSE {self.sql(default_n)}")
            return f"{prefix} CASE {' '.join(branches)} END"

        # ---- Phase 5: Fuzzy / LLM Matching ----
        def fuzzyis_sql(self, expression):
            out = f"{self.sql(expression, 'this')} IS {self.sql(expression, 'expression')}"
            bindings = expression.args.get("bindings")
            if bindings:
                out += f" {self.sql(bindings)}"
            return out

        def fuzzyisnot_sql(self, expression):
            out = f"{self.sql(expression, 'this')} IS NOT {self.sql(expression, 'expression')}"
            bindings = expression.args.get("bindings")
            if bindings:
                out += f" {self.sql(bindings)}"
            return out

        def fuzzysetitem_sql(self, expression):
            name = self.sql(expression, "this")
            shape = self.sql(expression, "shape")
            return f"{name} AS {shape}"

        def fuzzysetcte_sql(self, expression):
            items = ", ".join(self.fuzzysetitem_sql(e) for e in (expression.expressions or []))
            return f"FUZZY SETS ({items})"

        def fuzzysetdef_sql(self, expression):
            table = self.sql(expression, "this")
            name = self.sql(expression, "name")
            shape = self.sql(expression, "shape")
            return f"ALTER TABLE {table} ADD FUZZY SET {name} = {shape}"

        def fuzzysetbinding_sql(self, expression):
            items = ", ".join(self.fuzzysetitem_sql(e) for e in (expression.expressions or []))
            return f"BINDING FUZZY SETS ({items})"

        def ganfisrule_sql(self, expression):
            return f"WHEN {self.sql(expression, 'when_expr')} THEN {self.sql(expression, 'then_expr')}"

        def ganfismacro_sql(self, expression):
            norm_func = expression.args.get("norm_func")
            if isinstance(norm_func, exp.Anonymous):
                args = [norm_func.name] + [self.sql(e) for e in (norm_func.expressions or [])]
                norm_str = ", ".join(args)
            else:
                norm_str = self.sql(norm_func)
            rules = ", ".join(self.ganfisrule_sql(r) for r in (expression.args.get("rules") or []))
            return f"GANFIS({norm_str}) RULES ({rules})"

        def similar_sql(self, expression):
            out = f"{self.sql(expression, 'this')} IS SIMILAR TO {self.sql(expression, 'expression')}"
            weight = expression.args.get("weight")
            if weight:
                out += f" WEIGHT {self.sql(weight)}"
            context = expression.args.get("context")
            if context:
                out += f" {self.sql(context)}"
            treshold = expression.args.get("treshold")
            if treshold:
                out += f" {self.sql(treshold)}"
            bindings = expression.args.get("bindings")
            if bindings:
                out += f" {self.sql(bindings)}"
            return out

        def llmcontext_sql(self, expression):
            parts = []
            for key in ["language", "context", "model"]:
                val = expression.args.get(key)
                if val:
                    parts.append(f"{key.upper()} {self.sql(val)}")
            return "USING " + " ".join(parts) if parts else ""

        def treshold_sql(self, expression):
            prefix = "WITH HARD TRESHOLD" if expression.args.get("hard") else "WITH TRESHOLD"
            return f"{prefix} {self.sql(expression, 'this')}"

        def around_sql(self, expression):
            return f"{self.sql(expression, 'this')} AROUND {self.sql(expression, 'expression')}"

        # ---- Phase 6: Custom Operators ----
        def implies_sql(self, expression):
            return f"{self.sql(expression, 'this')} IMPLIES {self.sql(expression, 'expression')}"

        def equivalent_sql(self, expression):
            return f"{self.sql(expression, 'this')} EQUIVALENT WITH {self.sql(expression, 'expression')}"

        def xor_sql(self, expression):
            return f"{self.sql(expression, 'this')} XOR {self.sql(expression, 'expression')}"

        TRANSFORMS = {
            **Generator.TRANSFORMS,
            # Config & Core Clauses (required in sqlglot 30.x dispatch table)
            ConfigBlock: lambda self, e: self.configblock_sql(e),
            ConfigProperty: lambda self, e: self.configproperty_sql(e),
            ChunkClause: lambda self, e: self.chunkclause_sql(e),
            Top: lambda self, e: self.top_sql(e),
            Bottom: lambda self, e: self.bottom_sql(e),
            OptimizedTable: lambda self, e: self.optimizedtable_sql(e),
            OptimizedModifier: lambda self, e: self.optimizedmodifier_sql(e),
            ParameterDecl: lambda self, e: self.parameterdecl_sql(e),
            WithParameters: lambda self, e: self.withparameters_sql(e),
            SingleParameter: lambda self, e: self.singleparameter_sql(e),
            DotJoin: lambda self, e: self.dotjoin_sql(e),
            SoftJoin: lambda self, e: self.softjoin_sql(e),
            SoftWhere: lambda self, e: self.softwhere_sql(e),
            SoftIf: lambda self, e: self.softif_sql(e),
            SoftCase: lambda self, e: self.softcase_sql(e),
            # Phase 7a: Helper Functions
            exp.Anonymous: lambda self, e: self.function_fallback(e),
            FuzzyIS: lambda self, e: self.fuzzyis_sql(e),
            FuzzyIsNot: lambda self, e: self.fuzzyisnot_sql(e),
            FuzzySetItem: lambda self, e: self.fuzzysetitem_sql(e),
            FuzzySetCTE: lambda self, e: self.fuzzysetcte_sql(e),
            FuzzySetDef: lambda self, e: self.fuzzysetdef_sql(e),
            FuzzySetBinding: lambda self, e: self.fuzzysetbinding_sql(e),
            GanfisRule: lambda self, e: self.ganfisrule_sql(e),
            GanfisMacro: lambda self, e: self.ganfismacro_sql(e),
            FuzzyAnd: lambda self, e: f"{self.sql(e, 'this')} AND::{self.sql(e, 'variant')} {self.sql(e, 'expression')}",
            FuzzyOr: lambda self, e: f"{self.sql(e, 'this')} OR::{self.sql(e, 'variant')} {self.sql(e, 'expression')}",
            Similar: lambda self, e: self.similar_sql(e),
            Around: lambda self, e: self.around_sql(e),
            CronFString: lambda self, e: f"f{self.sql(e, 'this')}",
            LLMContext: lambda self, e: self.llmcontext_sql(e),
            Treshold: lambda self, e: self.treshold_sql(e),
            Implies: lambda self, e: f"{self.sql(e, 'this')} IMPLIES {self.sql(e, 'expression')}",
            Equivalent: lambda self, e: f"{self.sql(e, 'this')} EQUIVALENT WITH {self.sql(e, 'expression')}",
            Iff: lambda self, e: f"{self.sql(e, 'this')} IFF {self.sql(e, 'expression')}",
            NotTrue: lambda self, e: f"NOT TRUE({self.sql(e, 'this')})",
            NotFalse: lambda self, e: f"NOT FALSE({self.sql(e, 'this')})",
            WithPattern: lambda self, e: self.withpattern_sql(e),
            ForAll: lambda self, e: self.forall_sql(e),
            ThereExists: lambda self, e: self.thereexists_sql(e),
            LetBinding: lambda self, e: self.letbinding_sql(e),
            DefineDomain: lambda self, e: self.definedomain_sql(e),
            DefineSchema: lambda self, e: self.defineschema_sql(e),
            DefineRelation: lambda self, e: self.definerelation_sql(e),
            DefinePredicate: lambda self, e: self.definepredicate_sql(e),
            HolArrowType: lambda self, e: self.holarrowtype_sql(e),
            DefineType: lambda self, e: self.definetype_sql(e),
            DefineFunction: lambda self, e: self.definefunction_sql(e),
            LambdaExpr: lambda self, e: self.lambdaexpr_sql(e),
            LambdaCall: lambda self, e: self.lambdacall_sql(e),
            ForAllFamily: lambda self, e: self.forallfamily_sql(e),
            ThereExistsFamily: lambda self, e: self.thereexistsfamily_sql(e),
            FolProgram: lambda self, e: self.folprogram_sql(e),
            XOR: lambda self, e: f"{self.sql(e, 'this')} XOR {self.sql(e, 'expression')}",
            Matmul: lambda self, e: f"{self.sql(e, 'this')} @ {self.sql(e, 'expression')}",
            exp.DataType: _custom_datatype_sql,
        }

# ==============================================
# Helpers
# ==============================================

def config_node_to_dict(node):
    """Convert a ConfigBlock AST node to a plain Python dict."""
    if not isinstance(node, ConfigBlock):
        return {}
    result = {}
    for prop in node.expressions:
        key = prop.this.this
        result[key] = _val_to_py(prop.expression)
    return result

def _val_to_py(node):
    """Convert a config value AST node to a Python object."""
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Literal):
        if node.args.get("is_string"):
            return str(node.this)
        text = str(node.this)
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return text
    if isinstance(node, exp.Tuple):
        return {_val_to_py(i.this): _val_to_py(i.expression) for i in node.expressions}
    if isinstance(node, exp.Array):
        return [_val_to_py(i) for i in node.expressions]
    return str(node.this)


# ==============================================
# Static Analysis / Type Checking (Phase 7b)
# ==============================================

class ShapeValidator:
    """Validator for checking tensor shapes in UrsinaSQL queries."""
    
    def __init__(self):
        self.symbol_table = {}  # {param_alias: (dim1, dim2, ...)}
        self.errors = []

    def validate(self, expression):
        """Main entry point for validation. Returns list of errors (empty if valid)."""
        self.symbol_table.clear()
        self.errors = []
        
        # 1. Collect parameter shapes
        self._collect_parameters(expression)
        
        # 2. Validate operations
        self._validate_dot_joins(expression)
        
        return self.errors

    def _collect_parameters(self, expression):
        # Find all WITH PARAMETERS clauses
        # exp.With can be nested or multiple
        for with_node in expression.find_all(exp.With):
            params = with_node.args.get("params", [])
            for p in params:
                if isinstance(p, WithParameters):
                    for decl in p.expressions:
                        self._register_decl(decl)
                elif isinstance(p, SingleParameter):
                    self.symbol_table[p.args["alias"].this] = ("?", "?") # Placeholder

    def _register_decl(self, decl):
        """Extract shape from ParameterDecl like Linear(4, 16) or Tensor(n, m)."""
        if not isinstance(decl, ParameterDecl):
            return
            
        alias_node = decl.args.get("alias")
        if not alias_node:
            return
        name = alias_node.this
        
        type_call = decl.this # The function call, e.g. Linear(4, 16)
        
        # Heuristic extraction of dimensions
        dims = []
        # type_call might be an Anonymous function call (Linear) or just Identifier if no args
        if isinstance(type_call, exp.Anonymous) or isinstance(type_call, exp.Func):
             for arg in type_call.expressions:
                if isinstance(arg, exp.Literal) and arg.is_number:
                    dims.append(int(arg.this))
                else:
                     # Treating unknowns/expressions as wildcards '?'
                     dims.append("?")
        
        self.symbol_table[name] = tuple(dims)

    def _validate_dot_joins(self, expression):
        """Walk AST and check DotJoin nodes."""
        for node in expression.find_all(DotJoin):
            self._check_dot_join(node)

    def _check_dot_join(self, node):
        # node.this is the RIGHT table (e.g. 'w' in 'DOT JOIN rplw w')
        right_table = node.this
        # Resolve right alias
        right_alias = right_table.alias or right_table.this.this
        right_shape = self.symbol_table.get(right_alias)
        
        # Determine LEFT table.
        # If DotJoin is in Select.joins, parent is Select.
        parent = node.parent
        left_table = None
        
        if isinstance(parent, exp.Select):
             # Left table is the FROM table
             # Handle 'from' vs 'from_' key (sqlglot internals)
             from_clause = parent.args.get("from") or parent.args.get("from_")
             
             if from_clause:
                 left_table = from_clause.this
        elif isinstance(parent, exp.Table):
             # If attached to Table (nested?)
             left_table = parent

        if not left_table:
             return

        # Resolve left alias
        left_alias = left_table.alias or left_table.this.this
        left_shape = self.symbol_table.get(left_alias)
             
        if left_shape and right_shape:
             # Check compatibility
             # Assume (..., M) @ (M, ...)
             # Left last dim must match Right first dim
             if not left_shape or not right_shape:
                 return # Can't validate
                 
             l_last = left_shape[-1]
             r_first = right_shape[0]
             
             if l_last != "?" and r_first != "?" and l_last != r_first:
                 err = f"Shape mismatch in DOT JOIN: {left_alias}{left_shape} vs {right_alias}{right_shape}. Contraction dim {l_last} != {r_first}"
                 self.errors.append(err)

def validate_shapes(ast):
    validator = ShapeValidator()
    return validator.validate(ast)
