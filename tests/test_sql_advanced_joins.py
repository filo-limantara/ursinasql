import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection
from ursina_torch.dataframe.core import DataFrame

class TestSqlAdvancedJoins:
    def test_full_join(self):
        ctx = URSINASQLContext()
        a = torch.tensor([[1.0, 10.0], [2.0, 20.0]])
        b = torch.tensor([[1.0, 100.0], [3.0, 300.0]])
        ctx.register("a", a)
        ctx.register("b", b)
        conn = URSINASQLConnection(ctx)

        sql = "SELECT * FROM a FULL JOIN b ON a.col_0 = b.col_0"
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        
        # FULL join: col_0=1 matches, col_0=2 left, col_0=3 right
        # expected ids: 1, 2, 3
        assert out.shape == (3, 4) 

    def test_cross_join(self):
        ctx = URSINASQLContext()
        a = torch.tensor([[1.0], [2.0]])
        b = torch.tensor([[10.0], [20.0]])
        ctx.register("a", a)
        ctx.register("b", b)
        conn = URSINASQLConnection(ctx)

        sql = "SELECT * FROM a CROSS JOIN b"
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        
        # 2 x 2 = 4 rows
        assert out.shape == (4, 2)
        
    def test_inner_join(self):
        ctx = URSINASQLContext()
        a = torch.tensor([[1.0, 10.0], [2.0, 20.0]], requires_grad=True)
        b = torch.tensor([[1.0, 100.0], [3.0, 300.0]], requires_grad=True)
        ctx.register("a", a)
        ctx.register("b", b)
        conn = URSINASQLConnection(ctx)

        sql = "SELECT * FROM a INNER JOIN b ON a.col_0 = b.col_0"
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        
        loss = out.sum()
        loss.backward()
        
        assert a.grad is not None
        assert b.grad is not None
        
        assert out.shape == (1, 4) 
        
    def test_union(self):
        ctx = URSINASQLContext()
        a = torch.tensor([[1.0], [2.0]])
        b = torch.tensor([[3.0], [4.0]])
        ctx.register("a", a)
        ctx.register("b", b)
        conn = URSINASQLConnection(ctx)

        sql = "SELECT a.col_0 FROM a UNION SELECT b.col_0 FROM b"
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        
        assert out.shape == (4, 1)

    def test_except(self):
        ctx = URSINASQLContext()
        a = torch.tensor([[1.0, 10.0], [2.0, 20.0]])
        b = torch.tensor([[1.0, 10.0]])
        ctx.register("a", a)
        ctx.register("b", b)
        conn = URSINASQLConnection(ctx)

        # EXCEPT is non-differentiable (uses hard indices internally)
        with torch.no_grad():
            sql = "SELECT col_0, col_1 FROM a EXCEPT SELECT col_0, col_1 FROM b"
            df = conn.execute(sql).fetchdf()
            out = df.to_tensor()
            
            assert out.shape == (1, 2)
            assert torch.allclose(out, torch.tensor([[2.0, 20.0]]))
