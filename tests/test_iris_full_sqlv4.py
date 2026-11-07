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

def test_iris_linear_classifier():
    torch.manual_seed(42)
    np.random.seed(42)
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
    # W shape is (4, 3), b shape is (3)
    query = """
    config {
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.02,
        epochs = 250,
        use_fabric = False,
        loss_id = 'loss_calc'
    }
    with parameters p as (
        Optimized Linear(4, 16, bias=True) fc1, -- optimizable layer
        Optimized Linear(16, 8, bias=True) fc2, -- optimizable layer 
        Optimized Tensor(8, 3, init='xavier') w, 
        Optimized Tensor(3) b
    ),
    forward as ( 
        select 
            matmul(
                relu(p.fc2( -- h2
                    relu(p.fc1(x.*)) -- h1
                )), p.w
            ) + p.b as logits -- final linear layer 
        from df_features x
    ),
    loss_calc as (
        select 
            cross_entropy(forward.logits, df_target.target) as loss_calc 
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
    
    # Now evaluate on the test set
    model.eval()
    with torch.no_grad():
        out_test = model(df_features=torch.tensor(X_test, dtype=torch.float32))
        if isinstance(out_test, tuple):
            out_test = out_test[0]
        
        preds_test = out_test.argmax(dim=1).cpu().numpy()
        acc_test = (preds_test == y_test).mean()
        
    print(f"Test Accuracy: {acc_test:.4f}")
    assert acc_test >= 0.90, f"Test accuracy too low: {acc_test}"

if __name__ == "__main__":
    test_iris_linear_classifier()
    print("Test passed successfully!")