import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import ursinas_dbapi as db

def test_anfis_gami_vae():
    torch.manual_seed(42)
    np.random.seed(42)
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

    # Multi-loss VAE Soft-GAT
    sql_vae_gat = '''
    config {
        model_mode = 'train', optimizer = 'adam', lr = 0.03, epochs = 10,
        loss_id = ['loss_task', 'loss_recon']
    }
    with parameters p as (
        -- 1. Soft-GAT Prototype Routing & Priors (4 prototypes over 4 features)
        Optimized Tensor(4, 4, init='xavier') w_attn,
        Optimized Tensor(4, 4, init='xavier') prototypes,
        Optimized Tensor(4, 2, init='zeros') group_bias,
        
        -- 2. VAE Reconstruction Decoder (Prototypes -> x_hat)
        Optimized Tensor(4, 8, init='xavier') w_dec1,
        Optimized Tensor(8, init='normal') b_dec1,
        Optimized Tensor(8, 4, init='xavier') w_dec2,
        Optimized Tensor(4, init='zeros') b_dec2,
        
        -- 3. GAMI-Net Feature Projections & Cartesian Prototype Join
        Optimized Tensor(4, 16, init='xavier') w_x,
        Optimized Tensor(4, 16, init='xavier') w_c,
        Optimized Tensor(16, init='normal') b1,
        Optimized Tensor(16, 8, init='xavier') w2,
        Optimized Tensor(8, init='normal') b2,
        Optimized Tensor(8, 2, init='xavier') w_out,
        Optimized Tensor(2, init='empirical_prior') b_out
    ),
    -- CTE 1: Soft-Attention Firing Strengths over Prototypes (ANFIS Rule Antecedents)
    attn as (
        select softmax(matmul(features(x), p.w_attn)) as alpha
        from df_features x
    ),
    -- CTE 2: Prototype Message Passing & Prior Routing
    proto as ( select matmul(attn.alpha, p.prototypes) as c from attn ),
    bias  as ( select matmul(attn.alpha, p.group_bias) as b from attn ),

    -- CTE 3: VAE Reconstruction from Prototype Manifold (x_hat)
    dec_h as ( select relu(matmul(proto.c, p.w_dec1) + p.b_dec1) as h from proto ),
    recon as ( select matmul(dec_h.h, p.w_dec2) + p.b_dec2 as x_hat from dec_h ),

    -- CTE 4: Relational Cartesian Join (GAMI Features CROSS JOIN Proto Centroid)
    hidden as (
        select relu(matmul(features(x), p.w_x) + matmul(proto.c, p.w_c) + p.b1) as h
        from df_features x, proto
    ),
    hidden2 as ( select relu(matmul(hidden.h, p.w2) + p.b2) as h from hidden ),

    -- CTE 5: ANFIS Blended Prediction (Hidden Readout + Dynamic Prototype Prior)
    forward as (
        select matmul(hidden2.h, p.w_out) + p.b_out + bias.b as logits
        from hidden2, bias
    ),

    -- CTE 6: Supervised Task Classification Loss
    loss_task as ( select cross_entropy(forward.logits, df_target.target) as loss_task from forward ),

    -- CTE 7: VAE Reconstruction Loss (Anchors prototypes to the true data manifold)
    loss_recon as ( select mse(recon.x_hat, features(df_features)) as loss_recon from recon, df_features )

    select * from forward
    '''

    cur = conn.cursor()
    cur.execute(sql_vae_gat, skip_lark=True)
    m = cur.get_dataframe()
    m.eval()
    dev = next(m.parameters()).device

    with torch.no_grad():
        Xt = torch.tensor(X_test, dtype=torch.float32, device=dev)
        acc = (m(Xt, df_features=Xt).argmax(dim=-1).cpu().numpy() == y_test).mean()

    assert len(m.loss_history) == 10, f"Expected 10 epochs in loss history, got {len(m.loss_history)}"
    assert m.loss_history[-1] < m.loss_history[0], "Loss failed to decrease during VAE multi-loss training"
    assert acc > 0.80, f"Expected test accuracy > 80%, got {acc * 100:.2f}%"

