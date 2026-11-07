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
iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

df_features_train = pd.DataFrame(X_train, columns=["sl", "sw", "pl", "pw"])
df_target_train = pd.DataFrame(y_train, columns=["target"])

conn.register("df_features", df_features_train)
conn.register("df_target", df_target_train)

# Use (3, 4) for w_tensor so it transposes to (4, 3) in dot_join
w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
b_tensor = torch.nn.Parameter(torch.randn(1, 3, dtype=torch.float32))

w_initial = w_tensor.clone().detach().numpy()
b_initial = b_tensor.clone().detach().numpy()

# 4 columns in w_df to match sl, sw, pl, pw
w_df = pp.DataFrame(init_param=w_tensor, cols=["w1", "w2", "w3", "w4"], types=[torch.float32]*4, inplace=True, ctx=conn._context.ctx)
# b_df is (1, 3), we put it in a single column 'b' so we can do b.b
b_df = pp.DataFrame(init_param=b_tensor.clone().detach(), cols=["b"], types=[torch.float32], inplace=True, ctx=conn._context.ctx)

conn.register("w", w_df)
conn.register("b", b_df)

query = """
config {
    model_mode = 'train',
    optimizer = 'adam',
    lr = 0.05,
    epochs = 100,
    use_fabric = False,
    loss_id = 'loss_calc'
}
with forward as ( 
    select 
        h_w + b.b as logits 
    from df_features x 
    dot join w on (sl, sw, pl, pw) match (w1, w2, w3, w4) using (i*j) as h_w
    left join b on (True)
),
loss_calc as ( 
    select cross_entropy(forward.logits, df_target.target) as loss_calc 
    from forward 
)
select * from forward
"""

conn._context.verbose = True
conn._context.ctx.verbose = True
try:
    res = conn.execute(query)
    model = res['model_13']
    print("PARAMETERS:", list(model.parameters()))
    pass
except Exception as e:
    print(e)
