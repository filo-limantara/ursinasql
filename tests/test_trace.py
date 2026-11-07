import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
import numpy as np
import torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
from ursinas_dbapi import connect

conn = connect(":memory:")

iris_X = pd.DataFrame(np.random.randn(120, 4), columns=["sl", "sw", "pl", "pw"])
iris_y = pd.DataFrame(np.random.randint(0, 3, 120), columns=["target"])

conn.register("df_features", iris_X)
conn.register("df_target", iris_y)

ctx = conn._context.ctx

w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
b_tensor = torch.nn.Parameter(torch.randn(1, 1, dtype=torch.float32))

w_df = pp.DataFrame(init_param=w_tensor, cols=["wsl", "wsw", "wpl", "wpw"], inplace=True, ctx=ctx)
b_df = pp.DataFrame(init_param=b_tensor.clone().detach(), cols=["bias"], ctx=ctx)

conn.register("w", w_df)
conn.register("b", b_df)

df_1 = conn._context.data_frames["df_features"]
print("df_1 cols:", df_1.cols)

df_2 = df_1.dot_join(conn._context.data_frames["w"], fx=lambda i, j: (i * j), on_left=['sl', 'sw', 'pl', 'pw'], on_right=['wsl', 'wsw', 'wpl', 'wpw'])
print("df_2 cols:", df_2.cols)
print("df_2 shape:", df_2.shape)

df_2 = df_2.rename('h_w')
print("df_2 renamed cols:", df_2.cols)

df_3 = conn._context.data_frames["b"]
print("df_3 cols:", df_3.cols)

df_4 = df_2.merge(df_3, how='inner', left_on=[], right_on=[])
print("df_4 cols:", df_4.cols)
print("df_4 columns_dict:", df_4.columns_dict)

hw_sel = df_4['h_w']
print("df_4['h_w'] cols:", hw_sel.cols)
print("df_4['h_w'] prev_ops:", hw_sel.prev_ops)
print("df_4['h_w'] prev_ops.params:", hw_sel.prev_ops.params if hw_sel.prev_ops else None)

bias_sel = df_4['bias']
print("df_4['bias'] cols:", bias_sel.cols)
print("df_4['bias'] prev_ops.params:", bias_sel.prev_ops.params if bias_sel.prev_ops else None)
