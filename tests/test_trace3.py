import os, sys
sys.path.insert(0, '..')
import pandas as pd, numpy as np, torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
from ursinas_dbapi import connect

conn = connect(":memory:")
ctx = conn._context.ctx

iris_X = pd.DataFrame(np.random.randn(120, 4), columns=["sl", "sw", "pl", "pw"])
df_features = pp.from_pandas(iris_X, ctx=ctx)
print("df_features shape:", df_features.shape)
print("df_features cols:", df_features.cols)

sel = df_features[['sl', 'sw', 'pl', 'pw']]
print("selected shape:", sel.shape)

w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
w_df = pp.DataFrame(init_param=w_tensor, cols=["wsl", "wsw", "wpl", "wpw"], inplace=True, ctx=ctx)
print("w_df shape:", w_df.shape)

w_sel = w_df[['wsl', 'wsw', 'wpl', 'wpw']]
print("w_sel shape:", w_sel.shape)

w_t = w_sel.transpose(0, 1)
print("w_t shape:", w_t.shape, "cols:", w_t.cols)
