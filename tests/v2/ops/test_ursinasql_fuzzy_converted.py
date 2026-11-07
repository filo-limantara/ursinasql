import ursina_torch
import pytest
import torch
import pandas as pd
from ursina_sql.executor import URSINASQLContext

def test_fuzzy_matching_pipeline():
    """Verify that the fuzzy matching transpilation and execution pipeline works."""
    
    # 1. Prepare Data
    df_users = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'name': ['John Doe', 'Jonathon', 'Jane', 'Jack'],
        'age': [30, 25, 40, 22]
    })

    ctx = URSINASQLContext({'df_users': df_users}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    # 2. Test Similar with Weight and Context
    # This triggers the embedding bridge (ursinasql_embeddings)
    sql = """
    SELECT 
        df_users.name,
        df_users.age
    FROM df_users
    WHERE df_users.name IS SIMILAR TO 'John' WEIGHT 0.8 USING LANGUAGE 'en' MODEL 'gpt-4'
    """

    res = conn.execute(sql)
    df_res = res.fetchdf()
    
    # Evaluating Graph
    final_tensor = df_res.to_tensor()
    pd_out = df_res.to_pandas(final_tensor)
    
    # Verify we get some results (since it's fuzzy, we expect at least John Doe/Jonathon to have some score)
    assert len(pd_out) == 4, "Fuzzy match should return scores for all rows if not masked, or filtered by threshold (if implemented)"
    assert 'name' in pd_out.columns
    assert 'age' in pd_out.columns
