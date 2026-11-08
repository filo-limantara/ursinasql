import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ursinas_dbapi as db

def test_explain_prediction_aumann_shapley_exactness():
    dev_root = Path(__file__).resolve().parent.parent
    data_path = dev_root / 'tests/paper2/survival_analytics/data/TASK_001/data.npz'
    d = np.load(str(data_path))
    X_train, y_train = d['X_train'], d['y_train']
    X_test, y_test = d['X_test'], d['y_test']
    cols = ['variance', 'skewness', 'curtosis', 'entropy']
    df_feat = pd.DataFrame(X_train, columns=cols)
    df_tgt = pd.DataFrame({'target': y_train})

    conn = db.connect(':memory:')
    conn.register('df_features', df_feat)
    conn.register('df_target', df_tgt)

    sql_gat = '''config { model_mode = 'train', optimizer = 'adam', lr = 0.05, epochs = 10, loss_id = 'loss_calc' }
    with parameters p as (
        Optimized Tensor(4, 4, init='xavier') w_attn,
        Optimized Tensor(4, 4, init='xavier') prototypes,
        Optimized Tensor(4, 2, init='zeros') group_bias,
        Optimized Tensor(4, 16, init='xavier') w_x,
        Optimized Tensor(4, 16, init='xavier') w_c,
        Optimized Tensor(16, init='normal') b1,
        Optimized Tensor(16, 8, init='xavier') w2,
        Optimized Tensor(8, init='normal') b2,
        Optimized Tensor(8, 2, init='xavier') w_out,
        Optimized Tensor(2, init='empirical_prior') b_out
    ),
    attn as ( select softmax(matmul(features(x), p.w_attn)) as alpha from df_features x ),
    proto as ( select matmul(attn.alpha, p.prototypes) as c from attn ),
    bias as ( select matmul(attn.alpha, p.group_bias) as b from attn ),
    hidden as ( select relu(matmul(features(x), p.w_x) + matmul(proto.c, p.w_c) + p.b1) as h from df_features x, proto ),
    hidden2 as ( select relu(matmul(hidden.h, p.w2) + p.b2) as h from hidden ),
    forward as ( select matmul(hidden2.h, p.w_out) + p.b_out + bias.b as logits from hidden2, bias ),
    loss_calc as ( select cross_entropy(forward.logits, df_target.target) as loss_calc from forward )
    select * from forward'''

    cur = conn.cursor()
    cur.execute(sql_gat, skip_lark=True)

    res = cur.explain_predict(
        x_sample=X_test[0],
        feature_names=cols,
        class_names=['Genuine', 'Counterfeit'],
        target_class=1
    )

    assert res['target_class'] == 'Counterfeit'
    assert 0.0 <= res['base_probability'] <= 1.0
    assert 0.0 <= res['pred_probability'] <= 1.0
    assert len(res['feature_table']) == 4

    sum_contrib = res['feature_table']['Prob_Contribution'].sum()
    assert abs(sum_contrib - res['net_shift']) < 1e-5, (
        f"Aumann-Shapley sum mismatch: sum={sum_contrib}, net_shift={res['net_shift']}"
    )
    assert 'ACTIVE (USED)' in res['feature_table']['Status'].values

