import pytest
from ursina_sql.transpiler import SQLGlotPPTranspiler

def test_legacy_ml_sql_generation_no_recursion():
    """Verify that the legacy transpiler can handle complex ML SQL without recursion errors."""
    sql = """
        config {
            model_mode = 'train',
            optimizer = 'adam',
            optimizer_args = {"lr":0.05},
            loss_id = 'loss'
        }
        with parameters p as ( 
            Linear(4, 16, bias=True) fc1, 
            Optimized Linear(16, 8, bias=True) fc2, 
            Optimized Linear(8, 3, bias=True) fc3 
        ),
        forward as ( 
            select
                p.fc3(
                    relu(p.fc2(
                        relu(p.fc1([sl, sw, pl, pw]))
                    ))
                ) as logits
            from df_iris
        )
        select *
        from optimized forward (
            lr = 0.01, 
            loss = cross_entropy(forward.logits, df_iris.target)
        )
    """
    
    transpiler = SQLGlotPPTranspiler({})
    # Should not raise RecursionError or other exceptions
    result = transpiler.generate(sql)
    assert result is not None
    assert "class Model" in result or "class" in result # Dependency on old transpiler output format
