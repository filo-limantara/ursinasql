import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursinas_dbapi import connect

def test_chunk_basic():
    # Covers ChunkClause AST node
    conn = connect(":memory:")
    
    df_iris = pd.DataFrame({
        'sl': np.random.rand(100) * 10,
        'sw': np.random.rand(100) * 10,
        'pl': np.random.rand(100) * 10,
        'pw': np.random.rand(100) * 10
    })
    
    conn.register("df_iris", df_iris)
    
    sql = "SELECT * FROM df_iris CHUNK SIZE 30"
    res = conn.execute(sql)
    df_out = res.get_dataframe()
    
    # Assert chunk correctly executed (output rows should match input if no filter)
    assert df_out.shape[0] == 100, f"Expected 100 rows, got {df_out.shape[0]}"
