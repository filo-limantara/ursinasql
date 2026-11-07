import pytest
import sqlglot
from sqlglot import exp
import torch
import pandas as pd
from ursina_sql import URSINASQLContext
from ursina_torch import DataFrame

def test_advanced_math_coverage_execution():
    ctx = URSINASQLContext()
    x = torch.tensor([0.5, 0.2, 0.8], requires_grad=True)
    y = torch.tensor([0.1, 0.9, 0.3], requires_grad=True)
    
    df = DataFrame({'x': x, 'y': y}, ctx=ctx.ctx)
    ctx.register("t", df)
    
    expressions = [
        # Distance & Similarity Metrics
        ("COSINE_DISTANCE(x, y)", exp.CosineDistance, True),
        ("EUCLIDEAN_DISTANCE(x, y)", exp.EuclideanDistance, True),
        ("MANHATTAN_DISTANCE(x, y)", exp.ManhattanDistance, True),
        
        # Covariance & Correlation
        ("CORR(x, y)", exp.Corr, True),
        ("COVAR_POP(x, y)", exp.CovarPop, True),
        ("COVAR_SAMP(x, y)", exp.CovarSamp, True),
        
        # Linear Regression Functions
        ("REGR_SLOPE(y, x)", exp.RegrSlope, True),
        ("REGR_INTERCEPT(y, x)", exp.RegrIntercept, True),
        ("REGR_R2(y, x)", exp.RegrR2, True),
        ("REGR_AVGX(y, x)", exp.RegrAvgx, True),
        ("REGR_AVGY(y, x)", exp.RegrAvgy, True),
        ("REGR_COUNT(y, x)", exp.RegrCount, False),
        ("REGR_SXX(y, x)", exp.RegrSxx, True),
        ("REGR_SXY(y, x)", exp.RegrSxy, True),
        ("REGR_SYY(y, x)", exp.RegrSyy, True),
        ("REGR_VALX(y, x)", exp.RegrValx, True),
        ("REGR_VALY(y, x)", exp.RegrValy, True),
        
        # Quantiles (Continuous)
        ("QUANTILE(x, 0.5)", exp.Quantile, True),
        ("APPROX_QUANTILE(x, 0.5)", exp.ApproxQuantile, True),
        
        # Safe Arithmetic
        ("SAFE_ADD(x, y)", exp.SafeAdd, True),
        ("SAFE_DIVIDE(x, y)", exp.SafeDivide, True),
        ("SAFE_MULTIPLY(x, y)", exp.SafeMultiply, True),
        ("SAFE_SUBTRACT(x, y)", exp.SafeSubtract, True),
        
        # Vector / Array Ops
        ("ARRAY_SUM(x)", exp.ArraySum, True),
        ("NORMALIZE(x)", exp.Normalize, True),
    ]
    
    for sql_expr, expected_node, has_grad in expressions:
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

