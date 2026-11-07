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
    
    # Optimize two 16D vectors (x and y)
    query = """
    SELECT OPTIMIZED (xavier(16) + kaiming(16)) AS x FROM DummyTable
    """
    
    res = conn.execute(query)
    model_df = res.get_dataframe()
    model = model_df.get_model()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.5)
    
    # Minimize 16D sphere (Sum of squares)
    for epoch in range(500):
        optimizer.zero_grad()
        out = model(None)
        
        # out has shape (1, 16)
        loss = (out ** 2).sum()
        loss.backward()
        optimizer.step()
        
    final_out = model(None)
    final_loss = (final_out ** 2).sum().item()
    
    print(f"Final Loss: {final_loss:.6f}")
    assert final_loss < 1e-5

if __name__ == "__main__":
    test_hyperbolic_minimize()
    print("Test passed successfully!")
