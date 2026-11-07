import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pytest
import pandas as pd
import torch
from ursinas_dbapi import connect

def test_hyperbolic_minimize():
    conn = connect(":memory:")
    
    # Create DummyTable with 1 row
    df = pd.DataFrame({"dummy": [1]})
    conn.register("DummyTable", df)
    
    # Covers ConfigBlock AST node
    # Covers ConfigProperty AST node
    # Covers WithParameters AST node
    # Covers ParameterDecl AST node
    # Optimize a 16D vector using UrsinaSQL Auto-Training Engine
    query = """
    config { 
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.5,
        epochs = 500,
        use_fabric = False,
        loss_id = 'loss_calc'
    }
    with parameters p as ( Optimized Tensor(1, 16) x ),
    forward as ( select p.x as x from DummyTable ),
    loss_calc as ( select mean(forward.x * forward.x) as loss_calc from forward )
    select * from forward
    """
    
    # Executing this query will automatically transpile, build the PyTorch nn.Module, 
    # run .fit(None, None) for 500 epochs natively, and return the optimized model!
    res = conn.execute(query)
    model = res.get_dataframe()
    
    # Let's verify the model's optimized parameter
    final_out = model(None)
    
    if isinstance(final_out, tuple):
        final_out = final_out[0]
        
    final_loss = (final_out ** 2).sum().item()
    
    print(f"Final Loss: {final_loss:.6f}")
    assert final_loss < 1e-5

if __name__ == "__main__":
    test_hyperbolic_minimize()
    print("Test passed successfully!")
