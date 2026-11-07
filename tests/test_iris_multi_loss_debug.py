import threading, traceback, sys
def dump_stacks():
    print('DUMPING STACKS')
    for th in threading.enumerate():
        print(th)
        traceback.print_stack(sys._current_frames()[th.ident])
t = threading.Timer(10.0, dump_stacks)
t.start()
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pytest
import pandas as pd
import numpy as np
import torch
from ursinas_dbapi import connect
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import ursinas_dbapi as ursina_sql

def test_iris_multi_loss_classifier():
    
    # Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    df_features = pd.DataFrame(X_train, columns=['sl', 'sw', 'pl', 'pw'])
    df_target = pd.DataFrame(y_train, columns=['target'])

    w_tensor = torch.randn(4, 3) * 0.01
    b_tensor = torch.zeros(1, 3)
    w_initial = w_tensor.clone().numpy()
    b_initial = b_tensor.clone().numpy()

    print('CONNECTING')
    import solidthon.system; solidthon.system.system.watchdog.start = lambda *args: None
    conn = ursina_sql.connect()
    print('CONNECTED')
    conn.register("df_features", df_features)
    conn.register("df_target", df_target)
    conn.register("w_tensor", w_tensor)
    conn.register("b_tensor", b_tensor)

    query = """
    config {
        model_mode = 'train',
        epochs = 150,
        lr = 0.05,
        optimizer = 'adam',
        use_fabric = False,
        loss_id = ['loss_calc1', 'loss_calc2']
    }
    with parameters p as ( Optimized Inplace Tensor(4, 3) w = w_tensor, Optimized Tensor(3) b = b_tensor ),
    forward as ( select matmul([df_features.sl, df_features.sw, df_features.pl, df_features.pw], p.w) + p.b as logits from df_features ),
    loss_calc1 as ( select cross_entropy(forward.logits, df_target.target) as loss_calc1 from forward ),
    loss_calc2 as ( select mean(forward.logits * 0.0) as loss_calc2 from forward )
    select * from forward
    """
    
    try:
        print('EXECUTING SQL')
        res = conn.execute(query)
        print('EXECUTED SQL')
    except Exception as e:
        print("SQL Generation failed:", e)
        raise
    print('GETTING MODEL')
    model = res.get_dataframe()
    
    # Verify training accuracy
    model.eval()
    with torch.no_grad():
        print('INFERENCING')
        out_train = model(None)
        if isinstance(out_train, tuple):
            out_train = out_train[0]
        
        preds_train = out_train.argmax(dim=1).cpu().numpy()
        acc_train = (preds_train == y_train).mean()
        
    print(f"Training Accuracy: {acc_train:.4f}")
    assert acc_train >= 0.95, f"Training accuracy too low: {acc_train}"
    
    w_after = w_tensor.detach().numpy()
    b_after = b_tensor.detach().numpy()
    
    assert not np.allclose(w_initial, w_after), "w_tensor should have updated in-place!"
    assert np.allclose(b_initial, b_after), "b_tensor should have remained untouched!"

if __name__ == "__main__":
    test_iris_multi_loss_classifier()
    print("Test passed successfully!")
t.cancel()
