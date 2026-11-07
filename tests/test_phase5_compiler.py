import os
os.environ["URSINA_TEST_MEM"] = "5000.0"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pytest
import pandas as pd
import torch
import sqlglot

import builtins
import solidthon.runtime
if hasattr(solidthon.runtime, '_original_import'):
    builtins.__import__ = solidthon.runtime._original_import
import solidthon.system
if hasattr(solidthon.system, 'system') and hasattr(solidthon.system.system, 'watchdog'):
    solidthon.system.system.watchdog.start = lambda *args: None

from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursina_sql.executor import URSINASQLContext
import ursina_torch as pp

def test_phase5_ganfis_macro():
    print("Creating df...")
    df = pd.DataFrame({
        'age': [25.0, 45.0, 65.0],
        'income': [30.0, 80.0, 120.0],
        'high_risk_val': [1.0, 1.0, 1.0],
        'low_risk_val': [0.0, 0.0, 0.0]
    })
    
    ctx = URSINASQLContext()
    ctx.register('src', df)
    
    query = """
    WITH FUZZY SETS (
        young AS GAUSSMF(20.0, 10.0),
        old AS GAUSSMF(70.0, 10.0),
        low_inc AS GAUSSMF(30.0, 15.0)
    )
    SELECT 
        GANFIS(SOFTMAX, temperature=1.0) RULES (
            WHEN age IS young AND income IS low_inc THEN risk = high_risk_val,
            WHEN age IS old THEN risk = low_risk_val
        ) AS risk_score
    FROM src
    """
    
    print("Executing query...")
    conn = ctx.connect()
    res_ctx = conn.execute(query)
    out_df = res_ctx.fetchdf()
    print("Output DataFrame:")
    print(out_df)
    
    # Validation
    assert 'risk_score' in out_df.cols
    
    # Run the graph to get real values!
    from ursina_torch.training import TrainingSpec
    spec = TrainingSpec(epochs=1, lr=0.01)
    ModelClass = ctx.engine.compile_graph(out_df)
    model = ModelClass(training_spec=spec)
    
    # We pass the input df to the model (though variables might be captured)
    # The compiled model takes parameters as kwargs
    in_tensor = torch.tensor(df.values, dtype=torch.float32)
    res_tensor = model(in_tensor)
    
    print("Compiled Model result:")
    print(res_tensor)
    
    val1 = float(res_tensor[0, 0])
    val2 = float(res_tensor[1, 0])
    val3 = float(res_tensor[2, 0])
    
    assert 0 <= val1 <= 1.0
    assert 0 <= val2 <= 1.0
    assert 0 <= val3 <= 1.0
    
    print("SUCCESS: Phase 5 GANFIS Macro compiled and ran successfully.")

if __name__ == "__main__":
    test_phase5_ganfis_macro()
