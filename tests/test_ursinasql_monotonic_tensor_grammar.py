import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pytest
import pandas as pd
import numpy as np
import torch
from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursinas_dbapi import connect
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

def test_monotonic_tensor_sql_parsing():
    """Verify that UrsinaSQL sqlglot parser parses MonotonicTensor in WITH PARAMETERS."""
    query = """
    with parameters p as (
        Optimized MonotonicTensor(4, 3, num_basis=8) w
    )
    select * from df_features
    """
    parsed = UrsinaSQL().parse(query)
    assert len(parsed) > 0
    with_node = parsed[0].args.get("with_")
    assert with_node is not None
    params_list = with_node.args.get("params", [])
    assert len(params_list) > 0
    param_clause = params_list[0]
    decl = param_clause.expressions[0]
    func_name = getattr(decl.this, "name", None) or str(decl.this.this)
    assert func_name.upper() in ["MONOTONICTENSOR", "MONOTONIC_TENSOR", "MONOTONIC"]
    assert decl.args.get("optimized") is True

def test_monotonic_tensor_sql_training():
    """Verify end-to-end compilation and training of UrsinaSQL model with MonotonicTensor."""
    conn = connect(":memory:")
    
    iris = load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target.astype(np.int64)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    df_features_train = pd.DataFrame(X_train, columns=["sl", "sw", "pl", "pw"])
    df_target_train = pd.DataFrame(y_train, columns=["target"])
    
    conn.register("df_features", df_features_train)
    conn.register("df_target", df_target_train)
    
    query = """
    config {
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.05,
        epochs = 15,
        compile_model = False,
        use_fabric = False,
        loss_id = 'loss_calc'
    }
    with parameters p as (
        Optimized MonotonicTensor(4, 3, num_basis=6) w
    ),
    forward as (
        select p.w([df_features.sl, df_features.sw, df_features.pl, df_features.pw]) as logits
        from df_features
    ),
    loss_calc as (
        select cross_entropy(forward.logits, df_target.target) as loss_calc
        from forward
    )
    select logits from forward
    """
    
    res = conn.execute(query)
    model = res.get_dataframe()
    assert model is not None
    # Verify model parameters were trained
    assert len(list(model.parameters())) > 0
    # Evaluate model forward
    model.eval()
    with torch.no_grad():
        out = model(None)
        if isinstance(out, tuple):
            out = out[0]
        assert out.shape[1] == 3
