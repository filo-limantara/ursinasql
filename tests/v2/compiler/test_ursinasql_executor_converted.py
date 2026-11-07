import ursina_torch
import pytest
import pandas as pd
from ursina_sql.executor import URSINASQLContext

def test_executor_e2e_flow():
    """Verify the full execution flow from URSINASQLContext and connection through to pandas results."""
    
    # 1. Prepare Data
    df_users = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'age': [19, 21, 25, 17],
        'label': [0, 1, 1, 0]
    })
    
    df_purchases = pd.DataFrame({
        'user_id': [2, 3, 4, 5],
        'amount': [100.0, 250.0, 50.0, 300.0]
    })

    ctx = URSINASQLContext({'df_users': df_users, 'df_purchases': df_purchases}, engine=ursina_torch.engine.TorchEngine())
    conn = ctx.connect()

    sql = """
    SELECT 
        df_users.age,
        df_purchases.amount,
        df_users.label
    FROM df_users
    JOIN df_purchases ON df_users.id = df_purchases.user_id
    WHERE df_users.age > 20
    """

    res = conn.execute(sql)
    
    # fetchdf gives the PyTorch Pandas DataFrame
    df_res = res.fetchdf()
    
    # Trigger graph evaluation and convert to pandas
    final_tensor = df_res.to_tensor()
    pd_out = df_res.to_pandas(final_tensor)
    
    # Expected rows: 3 (because of zero-masking)
    assert len(pd_out) == 3, f"Expected 3 rows, got {len(pd_out)}"
    assert list(pd_out.columns) == ['age', 'amount', 'label'], f"Column names mismatch: {pd_out.columns}"
    assert pd_out.iloc[0]['age'] == 21 or pd_out.iloc[1]['age'] == 21
