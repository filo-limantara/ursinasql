import pytest
import torch
import sqlglot
from ursina_sql import URSINASQLContext
from ursina_torch import DataFrame

def test_coverage_primitives_execution():
    ctx = URSINASQLContext()
    torch.manual_seed(42)
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    df = DataFrame({'x': x, 'y': y}, ctx=ctx.ctx)
    ctx.register('t', df)
    
    sql = """SELECT x AS res FROM t WHERE x > 0.0"""
    node = sqlglot.parse_one(sql)
    assert node is not None
    
    res = ctx.connect().execute(sql)
    df_out = res.fetchdf()
    
    out_tensor = df_out['res'].to_tensor()
    print("TEST requires_grad:", out_tensor.requires_grad)
    if x.grad is not None: x.grad.zero_()
    if y.grad is not None: y.grad.zero_()
    
    out_tensor.sum().backward()
    print("TEST x.grad:", x.grad)
    assert x.grad is not None or y.grad is not None, 'Gradient failed'
    assert not torch.isnan(x.grad).any() if x.grad is not None else True
