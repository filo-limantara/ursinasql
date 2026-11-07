import pytest
import torch
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

def test_sql_struct_slicing_with_dict():
    ctx = URSINASQLContext()
    h1_tensor = torch.randn(100, 150)
    ctx.register("h1", h1_tensor)
    
    conn = URSINASQLConnection(ctx)
    
    query = """
    SELECT 
        CAST(h1 AS STRUCT(pose[1], color[148], class1[1]))
    WHERE
        h1.pose > 0
    """
    
    res = conn.execute(query).fetchdf()
    assert res is not None

def test_sql_struct_slicing_select():
    ctx = URSINASQLContext()
    h1_tensor = torch.randn(100, 150)
    ctx.register("h1", h1_tensor)
    
    conn = URSINASQLConnection(ctx)
    
    query = """
    SELECT 
        CAST(h1 AS STRUCT(pose[1], color[148], class1[1])),
        h1.color
    """
    
    res = conn.execute(query).fetchdf()
    assert res is not None

def test_sql_struct_slicing_validation_error():
    ctx = URSINASQLContext()
    h1_tensor = torch.randn(100, 150)
    ctx.register("h1", h1_tensor)
    
    conn = URSINASQLConnection(ctx)
    
    query = """
    SELECT 
        CAST(h1 AS STRUCT(pose[1], color[100], class1[1]))
    """
    
    with pytest.raises(ValueError, match="Schema validation error"):
        conn.execute(query)

if __name__ == "__main__":
    test_sql_struct_slicing_with_dict()
    test_sql_struct_slicing_select()
    test_sql_struct_slicing_validation_error()
    print("All tests passed!")
