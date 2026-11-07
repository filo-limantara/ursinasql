import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

class TestSqlInBetween:
    def test_in_and_between(self):
        # Covers in_expr, in_num_expr, between_expr
        ctx = URSINASQLContext()
        src = torch.tensor([[10.0], [15.0], [20.0], [25.0]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_in = "SELECT * FROM src WHERE src IN (10.0, 20.0)"
        res_in = conn.execute(sql_in).fetchdf()
        out_in = res_in.to_tensor()
        assert out_in.shape == (2, 1) 
        assert torch.allclose(out_in, torch.tensor([[10.0], [20.0]]))
        
        loss_in = out_in.sum()
        loss_in.backward()
        assert src.grad is not None

        # Test between
        if src.grad is not None:
            src.grad.zero_()
            
        sql_between = "SELECT * FROM src WHERE src BETWEEN 12.0 AND 22.0"
        res_between = conn.execute(sql_between).fetchdf()
        out_between = res_between.to_tensor()
        assert out_between.shape == (2, 1)
        assert torch.allclose(out_between, torch.tensor([[15.0], [20.0]]))
        
        loss_between = out_between.sum()
        loss_between.backward()
        assert src.grad is not None

