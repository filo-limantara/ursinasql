import pytest
import sqlglot
from sqlglot import exp
import torch
import pandas as pd
from ursina_sql import URSINASQLContext
from ursina_torch import DataFrame

def test_math_constructs_coverage_execution():
    ctx = URSINASQLContext()
    x = torch.tensor([0.5, 0.2, 0.8], requires_grad=True)
    y = torch.tensor([0.1, 0.9, 0.3], requires_grad=True)
    
    df = DataFrame({'x': x, 'y': y}, ctx=ctx.ctx)
    ctx.register("t", df)
    
    math_expressions = [
        ("ACOS(x)", exp.Acos, True),
        ("ACOSH(x)", exp.Acosh, True),
        ("ASIN(x)", exp.Asin, True),
        ("ASINH(x)", exp.Asinh, True),
        ("ATAN(x)", exp.Atan, True),
        ("ATAN2(x, y)", exp.Atan2, True),
        ("ATANH(x)", exp.Atanh, True),
        ("COS(x)", exp.Cos, True),
        ("COSH(x)", exp.Cosh, True),
        ("SIN(x)", exp.Sin, True),
        ("SINH(x)", exp.Sinh, True),
        ("TAN(x)", exp.Tan, True),
        ("TANH(x)", exp.Tanh, True),
        ("ABS(x)", exp.Abs, True),
        ("CBRT(x)", exp.Cbrt, True),
        ("CEIL(x)", exp.Ceil, False),
        ("EXP(x)", exp.Exp, True),
        ("FLOOR(x)", exp.Floor, False),
        ("LN(x)", exp.Ln, True),
        ("LOG(x)", exp.Log, True),
        ("PI()", exp.Pi, False),
        ("POW(x, y)", exp.Pow, True),
        ("RAND()", exp.Rand, False),
        ("ROUND(x)", exp.Round, False),
        ("SIGN(x)", exp.Sign, False),
        ("SQRT(x)", exp.Sqrt, True),
        ("DEGREES(x)", exp.Degrees, True),
        ("RADIANS(x)", exp.Radians, True)
    ]
    
    for sql_expr, expected_node, has_grad in math_expressions:
        node = sqlglot.parse_one(sql_expr)
        assert isinstance(node, expected_node)
        
        query = f"SELECT {sql_expr} AS res FROM t"
        
        if x.grad is not None: x.grad.zero_()
        if y.grad is not None: y.grad.zero_()
        
        res = ctx.connect().execute(query)
        df_out = res.fetchdf()
        
        assert isinstance(df_out, DataFrame)
        assert "res" in df_out.cols
        
        out_tensor = df_out['res'].to_tensor()
        
        if has_grad and out_tensor.requires_grad:
            out_tensor.sum().backward()
            assert x.grad is not None, f"Gradient failed for {sql_expr}"
