import pytest
import torch
import sqlglot

from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursina_sql.transpiler import SQLGlotPPTranspiler
from ursina_torch.dataframe import core as pp
import ursina_torch.ssa as ps

@pytest.fixture
def parser():
    return UrsinaSQL

def test_optimized_scalar(parser):
    # Covers OptimizedModifier AST node
    sql = 'SELECT OPTIMIZED 1.5 AS test_col FROM DummyTable'
    ast = sqlglot.parse_one(sql, read=parser)
    
    transpiler = SQLGlotPPTranspiler({})
    python_code = transpiler.generate(sql)
    
    assert "pp.optimized(1.5, inplace=False)" in python_code or "pp.optimized(" in python_code

def test_optimized_xavier(parser):
    sql = 'SELECT OPTIMIZED xavier(8) AS w FROM DummyTable'
    ast = sqlglot.parse_one(sql, read=parser)
    
    transpiler = SQLGlotPPTranspiler({})
    python_code = transpiler.generate(sql)
    
    assert "pp.optimized" in python_code
    assert "xavier(8)" in python_code

def test_runtime_lazy_initializer():
    ctx = ps.CTX()
    df_1 = pp.DataFrame(data={'id': torch.tensor([1, 2, 3])}, ctx=ctx)
    ctx.exec_locals['df_1'] = df_1
    
    from ursina_torch.conversion import LazyInitializer, OptimizedWrapper
    lazy_init = OptimizedWrapper(LazyInitializer('xavier', 8))
    
    res = pp.DataFrame(data={'id': df_1['id'], 'w': lazy_init}, ctx=ctx)
    
    # Check that w is now a parameter with shape (3, 8)
    w_col = res['w']
    assert w_col.shape == (3, 8)
