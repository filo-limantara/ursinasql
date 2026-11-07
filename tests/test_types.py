import sys
import types
solidthon = types.ModuleType('solidthon')
solidthon.system = types.ModuleType('system')
solidthon.system.system = types.ModuleType('system_inner')
solidthon.system.system.watchdog = types.ModuleType('watchdog')
solidthon.system.system.watchdog.start = lambda *args: None
solidthon.system.system.watchdog.stop = lambda *args: None
solidthon.system.system.enter_sandbox = lambda *args: None
solidthon.system.system.exit_sandbox = lambda *args: None
solidthon.system.system.vfs = types.ModuleType('vfs')
solidthon.system.system.vfs.open_proxy = open
sys.modules['solidthon'] = solidthon
sys.modules['solidthon.system'] = solidthon.system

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
print("df_2 cols:", df_2.cols)
df_2 = df_2.rename('h_w')
print("df_2 renamed cols:", df_2.cols)

b_tensor = torch.nn.Parameter(torch.randn(1, 3))
b_df = pp.DataFrame(init_param=b_tensor, cols=["b"], types=[torch.float32], inplace=True, ctx=ctx)
print("b_df cols:", b_df.cols)

df_4 = df_2.merge(b_df, how='inner', left_on=[], right_on=[])
print("df_4 cols:", df_4.cols)
print("df_4['h_w'] cols:", df_4['h_w'].cols)
print("df_4['b'] cols:", df_4['b'].cols)
