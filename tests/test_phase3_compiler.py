import os
os.environ["URSINA_TEST_MEM"] = "5000.0"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import torch
import sqlglot
import pytest

import solidthon.system
from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursina_sql.executor import URSINASQLContext
import ursina_torch as pp

def test_phase3_compiler():
    print("Creating df...")
    df = pd.DataFrame({
        'r1': [1.0, 2.0],
        'r2': [3.0, 4.0],
        'f1': [10.0, 20.0],
        'f2': [30.0, 40.0]
    })
    
    ctx = URSINASQLContext()
    ctx.register('src', df)
    
    query = """
    SELECT 
        L1NORM([r1, r2]) as l1,
        L2NORM([r1, r2]) as l2,
        MINMAXNORM([r1, r2]) as minmax,
        LXNORM([r1, r2], order=3.0) as lx,
        SOFTMAX([r1, r2], temperature=0.5) as sm,
        WTAVER([r1, r2], [f1, f2]) as wta,
        WTAVER([r1+1, r2*2], [f1, f2]) as wta_expr
    FROM src
    """
    
    print("Executing query... step 1")
    conn = ctx.connect()
    res = conn.execute(query)
    df_res = res.fetchdf()
    
    print("Result cols:", df_res.cols)
    assert df_res.cols == ['l1', 'l2', 'minmax', 'lx', 'sm', 'wta', 'wta_expr']
    print("Test passed! Phase 3 compiler successfully built symbolic DataFrame.")

if __name__ == "__main__":
    test_phase3_compiler()
