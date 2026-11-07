import pytest
import torch
from ursinas_dbapi import connect
from ursina_torch import DataFrame

def execute_and_assert_grad(sql, conn, x, y, z, out_col):
    res = conn.execute(sql)
    df_out = res.get_dataframe()
        
    out_tensor = df_out[out_col].to_tensor()
        
    if x.grad is not None: x.grad.zero_()
    if y.grad is not None: y.grad.zero_()
    
    if not out_tensor.requires_grad:
        pytest.fail(f"requires_grad is False for {sql}")
        
    out_tensor.sum().backward()
    assert x.grad is not None or y.grad is not None, "Gradient failed to flow"

def setup_env():
    conn = connect(":memory:")
    torch.manual_seed(42)
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    y = torch.tensor([0.1, 0.2, 0.3, 0.4], requires_grad=True)
    z = torch.tensor([1, 2, 3, 4], dtype=torch.int32, requires_grad=False)
    
    df = DataFrame({'x': x, 'y': y, 'z': z}, ctx=conn._context.ctx)
    conn.register("t", df)
    
    return conn, x, y, z

def test_coverage_typecasts_execution_v1():
    conn, x, y, z = setup_env()
    # this one must success, it's float to float
    sql = "SELECT x::FLOAT + y::FLOAT AS res FROM t"
    execute_and_assert_grad(sql, conn, x, y, z, 'res')

def test_coverage_typecast_execution_v2():
    conn, x, y, z = setup_env()
    # this one must fail, int can't be cast to float safely while requires_grad is True (for now)
    sql = "SELECT x::FLOAT + z::FLOAT AS res FROM t" 
    execute_and_assert_grad(sql, conn, x, y, z,'res')

def test_coverage_joins_execution():
    conn, x, y, z = setup_env()
    # this should also not fail, use masking to join
    sql = "SELECT t1.x + t2.y AS res FROM t AS t1 INNER JOIN t AS t2 ON t1.x > 0.0"
    execute_and_assert_grad(sql, conn, x, y, z, 'res')

def test_coverage_ctes_execution():
    conn, x, y, z = setup_env()
    # this should not fail, there are evidence of success here (a more complex one even):
    # tests\test_iris_full_sql.py
    sql = "WITH cte AS (SELECT x, y FROM t) SELECT x + y AS res FROM cte"
    execute_and_assert_grad(sql, conn, x, y, z, 'res')

def test_coverage_window_execution():
    conn, x, y, z = setup_env()
    # there is torch torch.cumsum, it should be differentiable
    sql = "SELECT SUM(x) OVER() AS res FROM t"
    execute_and_assert_grad(sql, conn, x, y, z,'res')