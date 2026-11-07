import sys
sys.path.insert(0, '..')
import pandas as pd
import torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
import ursinas_dbapi
from ursina_sql import ursinasqlv2 as ursina
from ursina_sql.transpiler import SQLGlotPPTranspiler

df_features_train = pd.DataFrame([[1,2,3,4]], columns=['sl', 'sw', 'pl', 'pw'])
df_target_train = pd.DataFrame([[1]], columns=['target'])
w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
b_tensor = torch.nn.Parameter(torch.randn(1, 3, dtype=torch.float32))

conn = ursinas_dbapi.connect()
conn.register('df_features', df_features_train)
conn.register('df_target', df_target_train)
w_df = pp.DataFrame(init_param=w_tensor, cols=['w1', 'w2', 'w3', 'w4'], types=[torch.float32]*4, inplace=True, ctx=conn._context.ctx)
b_df = pp.DataFrame(init_param=b_tensor.clone().detach(), cols=['b'], types=[torch.float32], inplace=True, ctx=conn._context.ctx)
conn.register('w', w_df)
conn.register('b', b_df)

query = '''
config {
    model_mode = 'train',
    loss_id = 'loss_calc',
    optimizer = 'adam',
    lr = 0.05,
    epochs = 100,
    batch_size = 10
}
with 
h1 as (
    select 
        h_w + b.b as logits 
    from df_features x 
    dot join w on (sl, sw, pl, pw) match (w1, w2, w3, w4) using (i*j) as h_w
    left join b on (True)
),
loss_calc as ( 
    select 
        cross_entropy(h1.logits, df_target.target) as loss_calc 
    from h1 
)
select * from optimized h1 (loss = loss_calc)
'''

full_context = {}
if conn._context.data_context: full_context.update(conn._context.data_context)
full_context.update(conn._context.data_frames)
full_context.update(conn._context.modules)
full_context.update(conn._context.functions)

transpiler = SQLGlotPPTranspiler(full_context)
code = transpiler.generate(query)
with open('transpiled_code.txt', 'w') as f:
    f.write(code)
print("WROTE TO transpiled_code.txt")
