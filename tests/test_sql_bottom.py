import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursinas_dbapi import connect

def test_sql_bottom():
    conn = connect(":memory:")
    
    df_iris = pd.DataFrame({
        'sl': np.random.rand(100) * 10,
        'sw': np.random.rand(100) * 10,
        'pl': np.random.rand(100) * 10,
        'pw': np.random.rand(100) * 10
    })
    
    conn.register("df_iris", df_iris)
    
    sql = "SELECT BOTTOM 7 * FROM df_iris"
    res = conn.execute(sql)
    df_out = res.get_dataframe()
    
    # Assert bottom correctly applied (should return 7 rows)
    assert df_out.shape[0] == 7, f"Expected 7 rows, got {df_out.shape[0]}"
