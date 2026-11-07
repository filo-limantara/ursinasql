import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pytest
import pandas as pd
import numpy as np
import torch
import ursina_torch as pp
import solidthon.system
solidthon.system.system.watchdog.start = lambda *args: None
from ursinas_dbapi import connect
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def test_iris_linear_classifier():
    conn = connect(":memory:")
    
    # Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    df_features_train = pd.DataFrame(X_train, columns=["sl", "sw", "pl", "pw"])
    df_target_train = pd.DataFrame(y_train, columns=["target"])
    
    df_features_test = pd.DataFrame(X_test, columns=["sl", "sw", "pl", "pw"])
    df_target_test = pd.DataFrame(y_test, columns=["target"])
    
    # Register dataframes
    conn.register("df_features", df_features_train)
    conn.register("df_target", df_target_train)
    
    # Query to define linear regression on the 4 features for 3 classes
    # W shape is (3, 4), b shape is (1,1)
    w_tensor = torch.nn.Parameter(torch.randn(3, 4, dtype=torch.float32))
    b_tensor = torch.nn.Parameter(torch.randn(1, 1, dtype=torch.float32))
    
    w_initial = w_tensor.clone().detach().numpy()
    b_initial = b_tensor.clone().detach().numpy()
    
    w_df = pp.DataFrame(init_param=w_tensor, cols=["wsl", "wsw", "wpl", "wpw"], inplace=True, ctx=conn._context.ctx, requires_grad=True)
    b_df = pp.DataFrame(init_param=b_tensor.clone().detach(), cols=["bias"], ctx=conn._context.ctx, requires_grad=True)
    
    conn.register("w", w_df)
    # Clone b_tensor so it is passed by value (not by reference)
    conn.register("b", b_df)
    
    query = """
    config {
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.05,
        epochs = 1000,
        use_fabric = False,
        loss_id = 'loss_calc'
    }
    with forward as ( 
        select 
            h_w + b.bias as logits 
        from df_features x 
        dot join w on (sl, sw, pl, pw) match (wsl, wsw, wpl, wpw) using (i*j) as h_w
        left join b on (True)
    ),
    loss_calc as ( 
        select cross_entropy(forward.logits, df_target.target) as loss_calc 
        from forward 
    )
    select * from forward
    """
    
    try:
        res = conn.execute(query)
    except Exception as e:
        print("SQL Generation failed:", e)
        raise
    model = res.get_dataframe()
    
    # Verify training accuracy
    model.eval()
    with torch.no_grad():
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
    print("success, w_tensor updated in-place!")
    assert np.allclose(b_initial, b_after), "b_tensor should have remained untouched!"
    print("success, b_tensor remained untouched!")

if __name__ == "__main__":
    test_iris_linear_classifier()
    print("Test passed successfully!")