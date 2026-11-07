import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

class TestCaseCastCoverage:
    def test_case_statements(self):
        # Covers: case_expr, case_when_clause, case_when_expr, case_default_clause, case_default_expr
        ctx = URSINASQLContext()
        # Using deterministic tensor for predictable outputs
        src = torch.tensor([[-1.0], [0.0], [1.0]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_case = """
        SELECT 
            CASE 
                WHEN src > 0.5 THEN src * 2.0 
                WHEN src < -0.5 THEN src * -1.0 
                ELSE src + 1.0 
            END AS result 
        FROM src
        """
        res = conn.execute(sql_case).fetchdf()
        loss = res.to_tensor().sum()
        loss.backward()
        assert src.grad is not None
        assert res.to_tensor().shape == (3, 1)
        
        expected_case = torch.tensor([[1.0], [1.0], [2.0]])
        assert torch.allclose(res.to_tensor(), expected_case)

        # Test IF expression
        if src.grad is not None:
            src.grad.zero_()
        sql_if = """
        SELECT IF(src > 0.0, src * 2.0, src * -1.0) AS result FROM src
        """
        res_if = conn.execute(sql_if).fetchdf()
        loss_if = res_if.to_tensor().sum()
        loss_if.backward()
        assert src.grad is not None
        assert res_if.to_tensor().shape == (3, 1)
        
        expected_if = torch.tensor([[1.0], [0.0], [2.0]])
        assert torch.allclose(res_if.to_tensor(), expected_if)

    def test_cast_declarations(self):
        ctx = URSINASQLContext()
        src = torch.tensor([[1.5], [-1.5], [2.8]], requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        queries = [
            ("SELECT CAST(src AS BOOL) AS result FROM src", torch.bool),
            ("SELECT CAST(src AS INTEGER) AS result FROM src", torch.int32),
            ("SELECT CAST(src AS FLOAT@pytorch) AS result FROM src", torch.float32),
            ("SELECT CAST(src AS BOOL@pytorch) AS result FROM src", torch.bool),
            ("SELECT CAST(src AS INTEGER@pytorch) AS result FROM src", torch.int32),
            ("SELECT CAST(src AS INT8) AS result FROM src", torch.int8),
            ("SELECT CAST(src AS INT16) AS result FROM src", torch.int16),
            ("SELECT CAST(src AS INT32) AS result FROM src", torch.int32),
            ("SELECT CAST(src AS INT64) AS result FROM src", torch.int64),
            ("SELECT CAST(src AS FLOAT16) AS result FROM src", torch.float16),
            ("SELECT CAST(src AS FLOAT32) AS result FROM src", torch.float32),
            ("SELECT CAST(src AS FLOAT64) AS result FROM src", torch.float64)
        ]

        for sql_cast, expected_dtype in queries:
            print(f"Executing: {sql_cast}")
            # reset gradient
            if src.grad is not None:
                src.grad.zero_()
            res = conn.execute(sql_cast).fetchdf()
            out_tensor = res.to_tensor()
            
            assert out_tensor.shape == (3, 1)
            assert out_tensor.dtype == expected_dtype
            
            # test correctness loosely
            if expected_dtype == torch.bool:
                assert torch.all(out_tensor == torch.tensor([[True], [True], [True]]))
            elif not out_tensor.dtype.is_floating_point:
                assert torch.all(out_tensor == torch.tensor([[1], [-1], [2]], dtype=expected_dtype))
            else:
                assert torch.allclose(out_tensor, torch.tensor([[1.5], [-1.5], [2.8]], dtype=expected_dtype))

            if out_tensor.dtype.is_floating_point:
                loss = out_tensor.sum()
                loss.backward()
                assert src.grad is not None
