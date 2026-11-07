"""
Movement 3: Answer Keys
-----------------------
This script contains the "ideal" Python code that the Movement 4
SQL-to-Torch transcompiler SHOULD generate.

These are the expected outputs of `ursinasql_executor` given specific SQL strings.
"""

from ursina_torch.dataframe import DataFrame
from ursina_torch.ssa import CTX
import torch

def answer_key_select_math():
    """
    SQL: SELECT a, b + 1 FROM my_table WHERE c > 0
    """
    ctx = CTX()
    
    # 1. Load the table
    df = DataFrame.load("file://./data/my_table.urs", ctx=ctx)
    
    # 2. WHERE c > 0
    df = df[df['c'] > 0.0]
    
    # 3. SELECT a, b + 1
    a_col = df['a']
    b_plus_1 = df['b'].op('add', 1.0)
    
    # 4. Assemble the result DataFrame
    res = DataFrame(data={'a': a_col, 'b_plus_1': b_plus_1}, ctx=ctx)
    
    return ctx, res

def answer_key_aggregate():
    """
    SQL: SELECT sum(b) FROM my_table GROUP BY a
    """
    ctx = CTX()
    
    # 1. Load the table
    df = DataFrame.load("file://./data/my_table.urs", ctx=ctx)
    
    # 2. GROUP BY a, SELECT sum(b)
    # The dataframe groupby API mimics Pandas:
    res = df.groupby(['a']).sum('b')
    
    return ctx, res
