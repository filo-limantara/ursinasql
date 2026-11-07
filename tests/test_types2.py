import os
import sys
sys.path.insert(0, '..')
import pandas as pd
import numpy as np
import torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
from ursinas_dbapi import connect
from ursina_sql import ursinasqlv2 as ursina
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

conn = connect(":memory:")

ctx = conn._context.ctx
df_1 = pp.DataFrame(ctx=ctx, cols=['sl', 'sw', 'pl', 'pw'], types=[torch.float32]*4, shape=(120, 4))
w_tensor = torch.nn.Parameter(torch.randn(3, 4))
w_df = pp.DataFrame(init_param=w_tensor, cols=["w1", "w2", "w3", "w4"], types=[torch.float32]*4, inplace=True, ctx=ctx)

df_2 = df_1.dot_join(w_df, fx=lambda i, j: (i * j), on_left=['sl', 'sw', 'pl', 'pw'], on_right=['w1', 'w2', 'w3', 'w4'])
print("df_2 cols:", df_2.cols)
df_2 = df_2.rename('h_w')
print("df_2 renamed cols:", df_2.cols)

b_tensor = torch.nn.Parameter(torch.randn(1, 3))
b_df = pp.DataFrame(init_param=b_tensor, cols=["b"], types=[torch.float32], inplace=True, ctx=ctx)
print("b_df cols:", b_df.cols)
print("b_df types:", len(b_df.types))

df_4 = df_2.merge(b_df, how='inner', left_on=[], right_on=[])
print("df_4 cols:", df_4.cols)
print("df_4 types:", len(df_4.types))
print("df_4['h_w'] cols:", df_4['h_w'].cols)
print("df_4['h_w'] types:", len(df_4['h_w'].types))
print("df_4['b'] cols:", df_4['b'].cols)
print("df_4['b'] types:", len(df_4['b'].types))
