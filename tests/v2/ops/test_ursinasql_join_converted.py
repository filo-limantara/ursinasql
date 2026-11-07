import pytest
import pandas as pd
import torch
import ursina_torch as pp
import ursina_torch.ssa as ps
from ursina_sql.transpiler import SQLGlotPPTranspiler

def test_sql_inner_join_execution():
    """Verify that a basic SQL INNER JOIN is correctly transpiled and executed."""
    
    # 1. Prepare Data
    df1 = pd.DataFrame({
        'id': [1, 2, 3],
        'val1': [10.0, 20.0, 30.0]
    })
    df2 = pd.DataFrame({
        'id': [2, 3, 4],
        'val2': [200.0, 300.0, 400.0]
    })

    param_dict = {
        'table1': df1,
        'table2': df2
    }

    # 2. SQL with JOIN
    # Expected join result (id 2 and 3)
    # val1: [20, 30], val2: [200, 300]
    sql = """
    SELECT 
        table1.val1, 
        table2.val2
    FROM table1
    JOIN table2 ON table1.id = table2.id
    """

    # 3. Transpile
    transpiler = SQLGlotPPTranspiler(param_dict)
    python_code = transpiler.generate(sql)
    
    # 4. Execute
    exec_globals = {}
    exec(python_code, exec_globals)
    execute_script = exec_globals['execute_script']
    
    results = execute_script(param_dict)
    result_var_name = results.get('__result_var_name__')
    df_res = results[result_var_name]
    
    # 5. Verification
    res_tensor = df_res.to_tensor()
    expected = torch.tensor([
        [20.0, 200.0],
        [30.0, 300.0]
    ], dtype=torch.float32)
    
    assert torch.allclose(res_tensor, expected), f"Join result mismatch.\nExpected: {expected}\nGot: {res_tensor}"
