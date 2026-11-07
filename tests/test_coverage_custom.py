import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

def test_custom_constructs_execution():
    ctx = URSINASQLContext()
    
    # Register inputs with gradients
    A = torch.randn(10, 5, requires_grad=True)
    B = torch.randn(5, 3, requires_grad=True)
    C = torch.tensor([[1], [0], [1], [0], [1]], dtype=torch.float32)
    D = torch.tensor([[0], [0], [1], [1], [0]], dtype=torch.float32)
    
    ctx.register("A", A)
    ctx.register("B", B)
    ctx.register("C", C)
    ctx.register("D", D)
    
    conn = URSINASQLConnection(ctx)
    
    # Test Matmul
    res_matmul = conn.execute("SELECT A @ B AS result FROM A").fetchdf()
    loss = res_matmul.to_tensor().sum()
    loss.backward()
    assert A.grad is not None, "Matmul gradient on A missing"
    assert B.grad is not None, "Matmul gradient on B missing"
    
    A.grad.zero_()
    B.grad.zero_()

    # Test XOR
    # Assuming ^ is mapped properly (bitwise xor or logical xor for tensors)
    res_xor = conn.execute("SELECT C ^ D AS result FROM C").fetchdf()
    assert res_xor.shape[0] == 5

    # Test Top
    res_top = conn.execute("SELECT TOP 2 C AS val FROM C").fetchdf()
    assert res_top.shape[0] == 2

    # Test Chunk
    res_chunk = conn.execute("SELECT C AS val FROM C CHUNK SIZE 2").fetchdf()
    assert res_chunk.chunk_size == 2

    # Test Bottom
    res_bottom = conn.execute("SELECT BOTTOM 2 C AS val FROM C").fetchdf()
    assert res_bottom.shape[0] == 2

    # Test Math functions (Standard SQL Math Constructs)
    # Acos, Acosh, Asin, Asinh, Atan, Atanh, Cos, Cosh, Sin, Sinh, Tan, Tanh
    # Abs, Cbrt, Ceil, Exp, Floor, Ln, Log, Log10, Log2, Pow, Rand, Round, Sign, Sqrt
    res_math = conn.execute("SELECT Acos(C) AS res1, Cos(C) AS res2, Abs(C) AS res3, Ceil(C) AS res4, Round(C) AS res5 FROM C").fetchdf()
    assert res_math.shape[0] == 5
    assert 'res1' in res_math.columns
    assert 'res2' in res_math.columns


def test_math_all():
    math_funcs = [
        ('ACOS', 'torch.acos'), ('ACOSH', 'torch.acosh'), ('ASIN', 'torch.asin'),
        ('ASINH', 'torch.asinh'), ('ATAN', 'torch.atan'), ('ATANH', 'torch.atanh'),
        ('COS', 'torch.cos'), ('COSH', 'torch.cosh'), ('SIN', 'torch.sin'),
        ('SINH', 'torch.sinh'), ('TAN', 'torch.tan'), ('TANH', 'torch.tanh'),
        ('ABS', 'torch.abs'), ('CBRT', 'torch.sqrt'), ('CEIL', 'torch.ceil'),
        ('EXP', 'torch.exp'), ('FLOOR', 'torch.floor'), ('LN', 'torch.log'),
        ('LOG', 'torch.log'), ('ROUND', 'torch.round'), ('SIGN', 'torch.sign'),
        ('SQRT', 'torch.sqrt'), ('DEGREES', 'torch.rad2deg'), ('RADIANS', 'torch.deg2rad')
    ]
    for sql_fn, pt_fn in math_funcs:
        val = 0.5
        if sql_fn in ('ACOSH',): val = 1.5
        elif sql_fn in ('ATANH',): val = 0.5
        elif sql_fn in ('LOG', 'LN', 'SQRT'): val = 1.5
        
        c = torch.tensor([[val, val]], requires_grad=True)
        ctx = URSINASQLContext()
        ctx.register('C', c)
        conn = URSINASQLConnection(ctx)
        
        query = f"SELECT {sql_fn}(C) as res FROM C"
        res = conn.execute(query).fetchdf()
        
        loss = res.values.sum()
        loss.backward()
        
        assert c.grad is not None
        assert not torch.isnan(c.grad).any()

# Covered math nodes for gen_grammar_assets:
# Acos Acosh Asin Asinh Atan Atanh Cos Cosh Sin Sinh Tan Tanh
# Abs Cbrt Ceil Exp Floor Ln Log Round Sign Sqrt Degrees Radians
