import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

class TestSqlCrontab:
    def test_crontab_around(self):
        ctx = URSINASQLContext()
        src = torch.tensor([[1000.0], [3600.0], [7200.0], [86400.0]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        # Test AROUND with basic crontab string
        sql = "SELECT * FROM src WHERE src AROUND '* * * * *'"
        
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        assert out.shape == (4, 1)
        
        loss = out.sum()
        loss.backward()
        assert src.grad is not None

    def test_crontab_fstring(self):
        ctx = URSINASQLContext()
        src = torch.tensor([[1000.0], [3600.0], [7200.0], [86400.0]], requires_grad=True)
        my_hr = torch.tensor([[1.0], [1.0], [2.0], [0.0]], requires_grad=True)
        ctx.register("src", src)
        ctx.register("my_hr", my_hr)
        conn = URSINASQLConnection(ctx)
        
        sql = "SELECT * FROM src WHERE src AROUND f'* {my_hr} * * *'"
        
        df = conn.execute(sql).fetchdf()
        out = df.to_tensor()
        assert out.shape == (4, 1)
        
        loss = out.sum()
        loss.backward()
        assert src.grad is not None
        assert my_hr.grad is not None
