import os, sys
sys.path.insert(0, '..')
import pandas as pd
import numpy as np
import torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
from ursinas_dbapi import connect

conn = connect(":memory:")
ctx = conn._context.ctx

iris_X = pd.DataFrame(np.random.randn(120, 4), columns=["sl", "sw", "pl", "pw"])
df_features = pp.from_pandas(iris_X, ctx=ctx)

w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
b_tensor = torch.nn.Parameter(torch.randn(1, 1, dtype=torch.float32))

w_df = pp.DataFrame(init_param=w_tensor, cols=["wsl", "wsw", "wpl", "wpw"], inplace=True, ctx=ctx)
b_df = pp.DataFrame(init_param=b_tensor.clone().detach(), cols=["bias"], ctx=ctx)

print("w_df cols:", w_df.cols, "shape:", w_df.shape)
print("b_df cols:", b_df.cols, "shape:", b_df.shape)

df_2 = df_features.dot_join(w_df, fx=lambda i, j: (i * j), on_left=['sl', 'sw', 'pl', 'pw'], on_right=['wsl', 'wsw', 'wpl', 'wpw'])
print("df_2 (matmul result) cols:", df_2.cols, "shape:", df_2.shape)

df_2 = df_2.rename('h_w')
print("df_2 (renamed) cols:", df_2.cols)

df_4 = df_2.merge(b_df, how='inner', left_on=[], right_on=[])
print("df_4 cols:", df_4.cols)
print("df_4 columns_dict:", df_4.columns_dict)

hw_sel = df_4['h_w']
print("df_4['h_w'] cols:", hw_sel.cols)
if hw_sel.prev_ops:
    print("df_4['h_w'] prev_ops.params:", hw_sel.prev_ops.params)

bias_sel = df_4['bias']
print("df_4['bias'] cols:", bias_sel.cols)
if bias_sel.prev_ops:
    print("df_4['bias'] prev_ops.params:", bias_sel.prev_ops.params)
