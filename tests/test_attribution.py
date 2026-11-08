import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ursinas_dbapi as db

def test_attribution_waterfall_decomposition():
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

    cur_b = conn.cursor()
    cur_b.execute(sql_gat, skip_lark=True)
    m_b = cur_b.get_dataframe()
    m_b.eval()
    dev = next(m_b.parameters()).device

    assert len(m_b.loss_history) == 10
    assert m_b.loss_history[-1] < m_b.loss_history[0]

    # Evaluate test sample #0
    x_sample = torch.tensor(X_test[0:1], dtype=torch.float32, device=dev)
    
    alpha = torch.softmax(torch.matmul(x_sample, m_b.p_w_attn), dim=-1).squeeze(0)
    assert torch.isclose(alpha.sum(), torch.tensor(1.0, device=dev), atol=1e-4)

    proto_bias_margin = m_b.p_group_bias[:, 1] - m_b.p_group_bias[:, 0]
    direct_proto_contributions = alpha * proto_bias_margin
    base_margin = (m_b.p_b_out[1] - m_b.p_b_out[0]).item()

    c = torch.matmul(alpha.unsqueeze(0), m_b.p_prototypes)
    h_raw = torch.matmul(x_sample, m_b.p_w_x)
    h_ctx = torch.matmul(c, m_b.p_w_c)
    h1 = torch.relu(h_raw + h_ctx + m_b.p_b1)
    h2 = torch.relu(torch.matmul(h1, m_b.p_w2) + m_b.p_b2)
    logits_hidden = torch.matmul(h2, m_b.p_w_out)
    hidden_margin = (logits_hidden[0, 1] - logits_hidden[0, 0]).item()

    bias_b = torch.matmul(alpha.unsqueeze(0), m_b.p_group_bias)
    total_logits = logits_hidden + m_b.p_b_out + bias_b
    total_margin = (total_logits[0, 1] - total_logits[0, 0]).item()

    # Exact mathematical additive equality check
    expected_sum = base_margin + direct_proto_contributions.sum().item() + hidden_margin
    assert abs(total_margin - expected_sum) < 1e-4, f"Additive waterfall mismatch: {total_margin} vs {expected_sum}"

