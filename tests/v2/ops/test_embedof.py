import ursina_torch
import pytest
import torch
import pandas as pd
from ursina_sql.executor import URSINASQLContext

def test_embedof_execution():
    """Verify that EMBEDOF can be used in SQL to fetch nn.Embedding for a string column."""
    
    # 1. Prepare Data
    df_users = pd.DataFrame({
        'id': [1, 2, 3],
        'city': ['New York', 'London', 'New York']
    })

    ctx = URSINASQLContext({'df_users': df_users}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    # 2. Use EMBEDOF operator
    sql = "SELECT EMBEDOF(df_users.city) FROM df_users"

    res = conn.execute(sql)
    df_res = res.fetchdf()
    
    # Evaluating Graph
    final_tensor = df_res.to_tensor()
    
    # Expected: The output should have 8 dimensions (the default dim for get_embedding)
    assert final_tensor.shape == (3, 8), f"Shape mismatch: {final_tensor.shape} != (3, 8)"
    
    # Rows 0 and 2 should be identical because they are both 'New York'
    assert torch.allclose(final_tensor[0], final_tensor[2]), "Embeddings for identical strings should be identical"

def test_intdictof_execution():
    """Verify that INTDICTOF can be used in SQL to fetch the long tensor mapping for a string column."""
    
    # 1. Prepare Data
    df_users = pd.DataFrame({
        'id': [1, 2, 3],
        'city': ['New York', 'London', 'New York']
    })

    ctx = URSINASQLContext({'df_users': df_users}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    # 2. Use INTDICTOF operator
    sql = "SELECT INTDICTOF(df_users.city) FROM df_users"

    res = conn.execute(sql)
    df_res = res.fetchdf()
    
    # Evaluating Graph
    final_tensor = df_res.to_tensor()
    
    # Expected: 1 dimension (id mappings)
    assert final_tensor.shape == (3, 1) or final_tensor.shape == (3,), f"Shape mismatch: {final_tensor.shape}"
    
    # Rows 0 and 2 should have the same ID
    assert final_tensor[0].item() == final_tensor[2].item(), "Integer mapping for identical strings should be identical"
