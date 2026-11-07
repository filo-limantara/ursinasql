import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursinas_dbapi import connect

def test_sql_limit():
    conn = connect(":memory:")
    
    df_iris = pd.DataFrame({
        'sl': np.random.rand(100) * 10,
        'sw': np.random.rand(100) * 10,
        'pl': np.random.rand(100) * 10,
        'pw': np.random.rand(100) * 10
    })
    
    conn.register("df_iris", df_iris)
    
    sql = "SELECT * FROM df_iris LIMIT 15"
    res = conn.execute(sql)
    df_out = res.get_dataframe()
    
    # Assert limit correctly applied (should return 15 rows)
    assert df_out.shape[0] == 15, f"Expected 15 rows, got {df_out.shape[0]}"
