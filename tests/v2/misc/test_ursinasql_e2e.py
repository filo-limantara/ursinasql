import pytest
import pandas as pd
import torch
import ursina_torch as pp
import ursina_torch.ssa as ps
from ursina_sql.transpiler import SQLGlotPPTranspiler

def test_pipeline_e2e_empty_state():
    """Verify that a basic JOIN + WHERE query works and handles empty results correctly."""
    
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

    param_dict = {
        'df_users': df_users,
        'df_purchases': df_purchases
    }

    # 2. SQL Query combining Phase 1 (Lazy Mask) & Phase 3 (JOIN, schema)
    # The WHERE clause age > 100 will result in an empty state given the data.
    sql = """
    SELECT 
        df_users.age,
        df_purchases.amount,
        df_users.label
    FROM df_users
    JOIN df_purchases ON df_users.id = df_purchases.user_id
    WHERE df_users.age > 100
    """

    transpiler = SQLGlotPPTranspiler(param_dict)
    python_code = transpiler.generate(sql)
    
    # 3. Execute top-level python code to get the symbolic DataFrame
    exec_globals = {}
    exec(python_code, exec_globals)
    execute_script = exec_globals['execute_script']
    
    # Passing param_dict builds the graph
    results = execute_script(param_dict)
    
    result_var_name = results.get('__result_var_name__')
    df_res = results[result_var_name]
    
    # 4. Trigger Lazy Evaluation via to_tensor() (Phase 3 automated eval)
    res_tensor = df_res.to_tensor()

    # 5. Verify the tensor
    expected_shape = (3, 3)
    assert res_tensor.shape == expected_shape, f"Shape mismatch: {res_tensor.shape} != {expected_shape}"

def test_pipeline_e2e_with_data():
    """Verify that a basic JOIN + WHERE query works and returns expected data."""
    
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

    param_dict = {
        'df_users': df_users,
        'df_purchases': df_purchases
    }

    # WHERE age > 20 filters to:
    # user 2 (age 21) -> amount 100.0, label 1
    # user 3 (age 25) -> amount 250.0, label 1
    sql = """
    SELECT 
        df_users.age,
        df_purchases.amount,
        df_users.label
    FROM df_users
    JOIN df_purchases ON df_users.id = df_purchases.user_id
    WHERE df_users.age > 20
    """

    transpiler = SQLGlotPPTranspiler(param_dict)
    python_code = transpiler.generate(sql)
    
    exec_globals = {}
    exec(python_code, exec_globals)
    execute_script = exec_globals['execute_script']
    
    results = execute_script(param_dict)
    result_var_name = results.get('__result_var_name__')
    df_res = results[result_var_name]
    
    res_tensor = df_res.to_tensor()

    # Verification
    assert res_tensor.shape == (3, 3)
    # user 2: [21, 100, 1], user 3: [25, 250, 1], user 4 (age 17 <= 20) -> masked [0, 0, 0]
    expected_values = torch.tensor([
        [21.0, 100.0, 1.0],
        [25.0, 250.0, 1.0],
        [0.0, 0.0, 0.0]
    ], dtype=torch.float32)
    
    assert torch.allclose(res_tensor, expected_values), f"Value mismatch:\nFound: {res_tensor}\nExpected: {expected_values}"
