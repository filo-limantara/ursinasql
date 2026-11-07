import sys
sys.path.insert(0, 'c:/Users/Filo/Desktop/Projects/git/ursinasql/ursina_dev/src')
import torch
from ursina_torch.ssa.ir import CTX
from ursina_torch.dataframe.core import DataFrame
import ursina_torch as pp

ctx = CTX()
df_1 = DataFrame(ctx=ctx, cols=['sl', 'sw', 'pl', 'pw'], types=[torch.float32]*4, shape=(120, 4))
w_tensor = torch.nn.Parameter(torch.randn(3, 4))
w_df = pp.DataFrame(init_param=w_tensor, cols=["w1", "w2", "w3", "w4"], types=[torch.float32]*4, inplace=True, ctx=ctx)

df_2 = df_1.dot_join(w_df, fx=lambda i, j: (i * j), on_left=['sl', 'sw', 'pl', 'pw'], on_right=['w1', 'w2', 'w3', 'w4'])
print("df_2 columns before rename:", df_2.cols)
df_2_renamed = df_2.rename('h_w')
print("df_2 columns after rename:", df_2_renamed.cols)
