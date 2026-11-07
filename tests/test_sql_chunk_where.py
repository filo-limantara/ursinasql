import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursinas_dbapi import connect

def test_sql_chunk_where():
    conn = connect(":memory:")
    
    # Deterministic sl to test where condition
    df_iris = pd.DataFrame({
        'sl': [6.0]*50 + [4.0]*50,
        'sw': np.random.rand(100) * 10,
        'pl': np.random.rand(100) * 10,
        'pw': np.random.rand(100) * 10
    })
    
    conn.register("df_iris", df_iris)
    
    sql = "SELECT * FROM df_iris WHERE sl > 5 CHUNK SIZE 20"
    res = conn.execute(sql)
    df_out = res.get_dataframe()
    
    # Assert chunk and where correctly executed
    assert df_out.shape[0] == 50, f"Expected 50 rows, got {df_out.shape[0]}"
