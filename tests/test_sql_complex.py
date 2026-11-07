import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

class TestSqlComplexTypes:
    def test_dict(self):
        ctx = URSINASQLContext()
        src = torch.tensor([[10.0, 20.0], [15.0, 25.0]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        # Test dictionary evaluation
        sql_dict = "SELECT {'a': src} AS my_dict FROM src"
        res_dict = conn.execute(sql_dict).fetchdf()
        
        # In PyTorch Pandas, this becomes a dataframe with a python dict column containing the tensor
        my_dict_col = res_dict.cols[0] if res_dict.cols else None
        
        # Try to extract the tensor to check gradient
        out_tensor = res_dict._values_cache['my_dict']['a'].to_tensor()
        loss = out_tensor.sum()
        loss.backward()
        assert src.grad is not None
        assert torch.allclose(out_tensor, torch.tensor([[10.0, 20.0], [15.0, 25.0]]))
        
    def test_array(self):
        ctx = URSINASQLContext()
        src = torch.tensor([[10.0, 20.0], [15.0, 25.0]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        # Test array access grammar
        sql_arr = "SELECT src[0] AS my_arr FROM src"
        res_arr = conn.execute(sql_arr).fetchdf()
        out_arr = res_arr.to_tensor()
        
        # Test if gradient flows through array access
        loss_arr = out_arr.sum()
        loss_arr.backward()
        assert src.grad is not None
        assert out_arr.shape == (2, 1) # since we selected 0th index from (2, 2)
        assert torch.allclose(out_arr, torch.tensor([[10.0], [15.0]]))
