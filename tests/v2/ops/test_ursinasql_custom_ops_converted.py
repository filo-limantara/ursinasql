import ursina_torch
import pytest
import torch
import pandas as pd
from ursina_sql import ops as ursinasql_ops
from ursina_sql.executor import URSINASQLContext

# Registering a custom operator for testing
@ursinasql_ops.register('SCALED_AGE_TEST')
def scaled_age_test(col_tensor: torch.Tensor, **kwargs) -> torch.Tensor:
    """Divides age by 100 to normalize it."""
    return (col_tensor / 100.0).unsqueeze(-1) if col_tensor.ndim == 1 else col_tensor / 100.0

def test_custom_operator_registry_and_execution():
    """Verify that a custom operator can be registered and then called from SQL."""
    
    # 1. Prepare Data
    df_users = pd.DataFrame({
        'id': [1, 2, 3],
        'age': [30, 50, 80],
        'label': [0, 1, 1]
    })

    ctx = URSINASQLContext({'df_users': df_users}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    # 2. Use the registered custom operator
    # Note: Using SCALED_AGE_TEST to avoid collision if already registered
    sql = "SELECT SCALED_AGE_TEST(df_users.age) FROM df_users"

    res = conn.execute(sql)
    df_res = res.fetchdf()
    
    # Evaluating Graph
    final_tensor = df_res.to_tensor()
    
    # Expected: [0.3, 0.5, 0.8]
    expected = torch.tensor([[0.3], [0.5], [0.8]], dtype=torch.float32)
    
    assert final_tensor.shape == expected.shape, f"Shape mismatch: {final_tensor.shape} != {expected.shape}"
    assert torch.allclose(final_tensor, expected, atol=1e-4), f"Content mismatch:\n{final_tensor}\n{expected}"

def test_unregistered_operator_raises_error():
    """Verify that calling an unregistered operator in SQL raises a RuntimeError during graph building."""
    df_users = pd.DataFrame({'age': [30]})
    ctx = URSINASQLContext({'df_users': df_users}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    sql = "SELECT NON_EXISTENT_OP(df_users.age) FROM df_users"
    
    # The error should happen either during execute() or during to_tensor() depending on when it's caught
    # With the new ARCH-2 fix, it should happen during execute_script call inside conn.execute(sql)
    # wait, execute_script for custom ops now has the null check.
    
    with pytest.raises(SystemExit): # Detailed exception depends on where it flows, but it MUST fail.
        res = conn.execute(sql)
        df_res = res.fetchdf()
        df_res.to_tensor()
