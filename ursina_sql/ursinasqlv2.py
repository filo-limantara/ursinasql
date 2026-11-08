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
    if expression.this == exp.DataType.Type.UNKNOWN:
        # sqlglot might parse 'Tensor' as UNKNOWN datatype with a custom text
        text = expression.args.get("custom")
        if text:
            return text
    # use the default sqlglot DataType generator for standard types
    from sqlglot.generator import Generator as BaseGenerator
    return BaseGenerator.datatype_sql(self, expression)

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
            "DOT": TokenType.VAR,
            "EQUIVALENT": TokenType.VAR,
            "FUZZY": TokenType.VAR,
            "HARD": TokenType.VAR,
            "IMPLIES": TokenType.VAR,
            "INPLACE": TokenType.VAR,
            "LANGUAGE": TokenType.VAR,
            "LEARNABLE": TokenType.VAR,
            "MATCH": TokenType.VAR,
            "MODEL": TokenType.VAR,
            "PARAMETER": TokenType.VAR,
            "PARAMETERS": TokenType.VAR,
            "SIMILAR": TokenType.VAR,
            "TRESHOLD": TokenType.VAR,
            "WEIGHT": TokenType.VAR,
            "XOR": TokenType.VAR,
            "BINDING": TokenType.VAR,
        }

    class Parser(Parser):
        # Remove PLACEHOLDER from COLUMN_OPERATORS to prevent ? from being parsed as JSONBContains
        COLUMN_OPERATORS = {k: v for k, v in Parser.COLUMN_OPERATORS.items() if k != TokenType.PLACEHOLDER}
        
        # Add matrix multiplication (@ mapped to PARAMETER in tokens) to the factor precedence group.
        # This gives it the same precedence as multiplication (*, /)
        FACTOR = {
            **Parser.FACTOR,
            TokenType.PARAMETER: Matmul, 
        }

        # Custom keywords that should NOT be consumed as table aliases
        _URSINA_RESERVED = {
            "AROUND", "CHUNK", "BOTTOM", "CONTEXT", "DOT", "EQUIVALENT", "HARD", "IMPLIES",
            "INPLACE", "LANGUAGE", "MATCH", "MODEL", "OPTIMIZED", "PARAMETER", "PARAMETERS", "MONOTONIC", "MONOTONICTENSOR", "MONOTONIC_TENSOR",
            "SIMILAR", "SIZE", "TOP", "TRESHOLD", "WEIGHT", "XOR", "FUZZY", "SETS", "SET", "BINDING", "LEARNABLE"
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
                # Handle UrsinaSQL @backend suffix for types (e.g. FLOAT@pytorch)
                if self._match(TokenType.PARAMETER):
                    backend = self._parse_id_var()
                    if backend:
                        dtype.set("backend", getattr(backend, "this", str(backend)))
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
                learnable = self._match_text_seq("LEARNABLE")
                shape = self._parse_function() or self._parse_id_var()
                expressions.append(FuzzySetItem(this=name, shape=shape, learnable=learnable))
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
                    learnable = self._match_text_seq("LEARNABLE")
                    shape = self._parse_function() or self._parse_id_var()
                    return FuzzySetDef(this=table, name=name, shape=shape, learnable=learnable)
            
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
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() in self._URSINA_RESERVED
                and not (self._next and self._next.token_type in (TokenType.ALIAS, TokenType.L_PAREN))
            ):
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
        def _parse_statement(self):
            """Intercept 'config' and TOP/BOTTOM keywords."""
            if self._curr and self._curr.token_type == TokenType.VAR and self._curr.text.upper() == "CONFIG":
                return self._parse_config_block()

            # Handle SELECT TOP/BOTTOM <n> ...
            # Peek: if SELECT followed by TOP/BOTTOM VAR, consume TOP/BOTTOM + count
            # then let normal SELECT parsing proceed.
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
                save_index = self._index  # save position at SELECT

                self._advance()  # skip SELECT -> now at TOP/BOTTOM
                self._advance()  # skip TOP/BOTTOM -> now at count
                count = self._parse_number()

                if word == "TOP" and count:
                    top_bottom_node = Top(this=count)
                    top_bottom_key = "top"
                elif word == "BOTTOM" and count:
                    top_bottom_node = Bottom(this=count)
                    top_bottom_key = "bottom"

                # Now self._curr should be at `*` or column list.
                # We need to retreat back to SELECT so super can parse it.
                # But we've already consumed TOP/BOTTOM + count.
                # So we insert SELECT-like behavior:
                # Actually, we need to go back to SELECT position and modify tokens.
                # Simplest: just re-retreat to the SELECT token
                self._retreat(save_index)

                # Now remove the TOP/BOTTOM and count tokens from _tokens
                # Tokens at save_index: SELECT, save_index+1: TOP/BOTTOM, save_index+2: count
                # Remove indices save_index+1 and save_index+2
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
            query = super()._parse_statement() if self._curr else None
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
            """Override to allow OPTIMIZED as a unary prefix operator."""
            if (
                self._curr
                and self._curr.token_type == TokenType.VAR
                and self._curr.text.upper() == "OPTIMIZED"
            ):
                return self._parse_optimized_modifier()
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
            
            return super()._parse_function(functions=functions, anonymous=anonymous, **kwargs)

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

            if self._match_text_seq("FUZZY", "SETS"):
                return FuzzySetCTE(expressions=self._parse_fuzzy_set_items())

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

                # Standard CTE
                else:
                    ctes.append(self._parse_cte())

                if not self._match(TokenType.COMMA):
                    break

            with_node = exp.With(expressions=ctes, recursive=recursive)
            if params:
                # We store them in a list under 'params' arg
                with_node.set("params", params)
            return with_node

        # ---- Phase 4: DOT JOIN ----
        def _parse_join(self, skip_join_token=False, **kwargs):
            """Override to handle DOT JOIN."""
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

            return super()._parse_join(skip_join_token=skip_join_token, **kwargs)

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

        def _parse_column(self):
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
            return super()._parse_primary()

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
                node = self.expression(exp.Is, this=this, expression=is_null_or_bool)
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
            while self._curr and self._curr.text.upper() == "AROUND":
                self._advance()
                expr = self._parse_range()
                this = Around(this=this, expression=expr)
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
            """EQUIVALENT [WITH] logic."""
            this = self._parse_implies()
            while self._curr and self._curr.text.upper() == "EQUIVALENT":
                index = self._index
                self._advance()
                if self._curr and self._curr.text.upper() == "WITH":
                    self._advance()
                expression = self._parse_implies()
                if not expression:
                    self._retreat(index)
                    break
                this = Equivalent(this=this, expression=expression)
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
            if name == "SIMILARITY":
                return f"SIMILARITY({self.sql(expression.expressions[0])}, {self.sql(expression.expressions[1])}, {self.sql(expression.expressions[2])})"
            if name == "COSINE_SIMILARITY":
                return f"COSINE_SIMILARITY({self.sql(expression.expressions[0])}, {self.sql(expression.expressions[1])})"
            if name == "MANHATTAN_DISTANCE":
                return f"MANHATTAN_DISTANCE({self.sql(expression.expressions[0])}, {self.sql(expression.expressions[1])})"
            if name == "EUCLIDEAN_DISTANCE":
                return f"EUCLIDEAN_DISTANCE({self.sql(expression.expressions[0])}, {self.sql(expression.expressions[1])})"
            
            # Fallback to standard generation for other functions
            return self.function_fallback_standard(expression)

        def function_fallback_standard(self, expression):
            # Default behavior: NAME(arg1, arg2, ...)
            name = expression.this.upper()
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

        # -- TOP --
        def top_sql(self, expression):
            count = self.sql(expression, "this")
            return f"TOP {count}"

        # -- BOTTOM --
        def bottom_sql(self, expression):
            count = self.sql(expression, "this")
            return f"BOTTOM {count}"

        def select_sql(self, expression):
            """Override to support TOP and BOTTOM near SELECT."""
            top = expression.args.get("top")
            bottom = expression.args.get("bottom")

            sql = super().select_sql(expression)

            if top:
                n = self.sql(top, "this")
                sql = sql.replace("SELECT", f"SELECT TOP {n}", 1)
            elif bottom:
                n = self.sql(bottom, "this")
                sql = sql.replace("SELECT", f"SELECT BOTTOM {n}", 1)

            return sql

        def table_sql(self, expression, sep=" "):
            """Override to append BATCH SIZE after table output and use space for aliases."""
            sql = super().table_sql(expression, sep=sep)
            batch = expression.args.get("batch")
            if batch:
                sql = sql.rstrip() + " " + self.batchclause_sql(batch)
            return sql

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
            """Generate: [Optimized [Inplace]] TypeCall(args) name"""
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
            return " ".join(parts)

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

        def dotjoin_sql(self, expression):
            """Generate: DOT JOIN <table> ON (<cols>) MATCH (<cols>) USING (<op>) AS <alias>"""
            table = self.sql(expression, "this")
            on = self.sql(expression, "on")
            match = self.sql(expression, "match")
            method = self.sql(expression, "method")
            alias = self.sql(expression, "alias")
            return f"DOT JOIN {table} ON {on} MATCH {match} USING {method} AS {alias}"

        # ---- Phase 5: Fuzzy / LLM Matching ----
        def fuzzyis_sql(self, expression):
            return f"{self.sql(expression, 'this')} IS {self.sql(expression, 'expression')}"

        def fuzzyisnot_sql(self, expression):
            return f"{self.sql(expression, 'this')} IS NOT {self.sql(expression, 'expression')}"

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
            # Phase 7a: Helper Functions
            Top: lambda self, e: self.top_sql(e),
            Bottom: lambda self, e: self.bottom_sql(e),
            exp.Anonymous: lambda self, e: self.function_fallback(e),
            FuzzyIS: lambda self, e: f"{self.sql(e, 'this')} IS {self.sql(e, 'expression')}",
            FuzzyIsNot: lambda self, e: f"{self.sql(e, 'this')} IS NOT {self.sql(e, 'expression')}",
            Similar: lambda self, e: self.similar_sql(e),
            Around: lambda self, e: self.around_sql(e),
            CronFString: lambda self, e: f"f{self.sql(e, 'this')}",
            LLMContext: lambda self, e: self.llmcontext_sql(e),
            Treshold: lambda self, e: self.treshold_sql(e),
            Implies: lambda self, e: f"{self.sql(e, 'this')} IMPLIES {self.sql(e, 'expression')}",
            Equivalent: lambda self, e: f"{self.sql(e, 'this')} EQUIVALENT WITH {self.sql(e, 'expression')}",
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
