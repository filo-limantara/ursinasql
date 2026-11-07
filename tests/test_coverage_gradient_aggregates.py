import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

# Covered nodes for gen_grammar_assets:
# Sum Avg Min Max Stddev StddevPop StddevSamp Variance VariancePop
# Add Sub Mul Div Mod

def test_aggregates_and_arithmetic():
    ctx = URSINASQLContext()
    
    A = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], requires_grad=True)
    B = torch.tensor([[0.5, 1.5], [2.5, 3.5], [4.5, 5.5]], requires_grad=True)
    
    ctx.register('A', A)
    ctx.register('B', B)
    conn = URSINASQLConnection(ctx)
    
    res_arith = conn.execute('SELECT A + B AS add_res, A - B AS sub_res, A * B AS mul_res, A / B AS div_res FROM A').fetchdf()
    res_mod = conn.execute('SELECT A % B AS mod_res FROM A').fetchdf()

    aggs_query = """
    SELECT 
        SUM(A) AS sum_res, 
        AVG(A) AS avg_res, 
        MIN(A) AS min_res, 
        MAX(A) AS max_res,
        STDDEV(A) AS std_res,
        STDDEV_POP(A) AS std_pop,
        STDDEV_SAMP(A) AS std_samp,
        VARIANCE(A) AS var_res,
        VARIANCE_POP(A) AS var_pop
    FROM A
    """
    res_aggs = conn.execute(aggs_query).fetchdf()
    
    loss = res_arith.to_tensor().sum() + res_mod.to_tensor().sum() + res_aggs.to_tensor().sum()
    loss.backward()
    
    assert A.grad is not None
    assert B.grad is not None
    assert not torch.isnan(A.grad).any()
    assert not torch.isnan(B.grad).any()
