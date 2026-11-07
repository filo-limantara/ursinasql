import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection
import sqlglot
from ursina_sql.ursinasqlv2 import UrsinaSQL

class TestSqlGroupOrder:
    def test_order_and_offset_execution(self):
        ctx = URSINASQLContext()
        # [2.8, 1.5, -1.5, 2.8] -> sorted desc: [2.8, 2.8, 1.5, -1.5]
        # offset 1: [2.8, 1.5, -1.5]
        src = torch.tensor([[1.5], [-1.5], [2.8], [2.8]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_order = "SELECT src FROM src ORDER BY src DESC OFFSET 1"
        res = conn.execute(sql_order).fetchdf()
        out_tensor = res.to_tensor()
        
        # Test gradient
        loss = out_tensor.sum()
        loss.backward()
        
        assert src.grad is not None
        # Check values
        assert torch.allclose(out_tensor, torch.tensor([[2.8], [1.5], [-1.5]]))
        
        # Reset grad and test ASC
        src.grad.zero_()
        sql_order_asc = "SELECT src FROM src ORDER BY src ASC OFFSET 1"
        res_asc = conn.execute(sql_order_asc).fetchdf()
        out_tensor_asc = res_asc.to_tensor()
        
        # [-1.5, 1.5, 2.8, 2.8] -> offset 1: [1.5, 2.8, 2.8]
        loss_asc = out_tensor_asc.sum()
        loss_asc.backward()
        
        assert src.grad is not None
        assert torch.allclose(out_tensor_asc, torch.tensor([[1.5], [2.8], [2.8]]))

    def test_group_by_having_grammar(self):
        # We test parsing to ensure the grammar coverage since execution isn't fully supported
        ast = sqlglot.parse_one("SELECT src, COUNT(src) FROM src GROUP BY src HAVING COUNT(src) > 1", dialect=UrsinaSQL)
        assert ast is not None
        
        # Verify it has group and having properties
        assert ast.args.get('group') is not None
        assert ast.args.get('having') is not None
