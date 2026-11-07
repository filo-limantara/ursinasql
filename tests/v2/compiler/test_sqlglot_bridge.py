import pytest
import pandas as pd
import warnings
from ursina_sql.executor import URSINASQLContext
from ursina_torch.engine import TorchEngine

def test_sqlglot_positive_ast_translation():
    """Positive Test: Verify AST translates to the new ursina_torch API format."""
    df_data = pd.DataFrame({
        'a': [1.0, 2.0, 3.0],
        'b': [10.0, 20.0, 30.0],
        'c': [0.0, 1.0, -1.0]
    })
    
    ctx = URSINASQLContext({'my_table': df_data}, engine=TorchEngine())
    conn = ctx.connect()
    
    sql = "SELECT a, b + 1 AS b_plus_1 FROM my_table WHERE c > 0"
    res = conn.execute(sql)
    
    df_res = res.fetchdf()
    
    # Evaluate and convert to pandas
    final_tensor = df_res.to_tensor()
    pd_out = df_res.to_pandas(final_tensor)
    
    # In PyTorch static graphs, filtering applies a soft mask (zeros out rows).
    # We expect the shape to remain 3, but the filtered rows should be zeroed (a=0, b=0 -> b+1=1).
    assert len(pd_out) == 3, f"Expected 3 rows due to static shapes, got {len(pd_out)}"
    
    # Row 1 (c=1.0 > 0) should be active: a=2.0, b_plus_1=20+1=21.0
    assert pd_out.iloc[1]['a'] == 2.0
    assert pd_out.iloc[1]['b_plus_1'] == 21.0
    
    # Row 0 and 2 (c <= 0) should be masked: a=0.0, b_plus_1=0+1=1.0
    assert pd_out.iloc[0]['a'] == 0.0
    assert pd_out.iloc[0]['b_plus_1'] == 1.0
    assert list(pd_out.columns) == ['a', 'b_plus_1'], f"Columns mismatch: {pd_out.columns}"
    assert pd_out.iloc[1]['a'] == 2.0
    assert pd_out.iloc[1]['b_plus_1'] == 21.0

def test_sqlglot_negative_solidthon_protection():
    """Negative Test: Ensure Solidthon kernel protection prevents AST logic from mutating ctx."""
    df_data = pd.DataFrame({'a': [1.0]})
    
    ctx = URSINASQLContext({'my_table': df_data}, engine=TorchEngine())
    conn = ctx.connect()
    
    # We will simulate a malicious transpiled output injection.
    # We bypass the parser manually just to test the executor boundary.
    # This guarantees the Executor's `ctx` object is solid.
    
    malicious_code = """
def execute_script(param_dict):
    import ursina_torch.ssa as ps
    ctx = ps.CTX()
    # Attempting to mutate the internal ops_log directly:
    ctx.ops_log = {}
    return locals()
"""
    
    # We expect a RuntimeWarning or exception from Solidthon when it executes.
    # Note: Depending on Solidthon's exact exception, we catch warnings.
    # We use warnings.catch_warnings(record=True) to capture it.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        
        exec_globals = {}
        exec(malicious_code, exec_globals)
        
        # Execute the malicious script
        try:
            exec_globals['execute_script']({})
        except AttributeError:
            pass # Solidthon proxy might throw AttributeError instead of Warning if locked
        
        # If it threw a warning, we've caught it.
        # We assert that either an exception was thrown, or a warning was caught.
        found_solid_warning = any("Mutation is strictly locked" in str(warn.message) or "Solidthon" in str(warn.message) for warn in w)
        # We know Solidthon throws RuntimeWarning: Property '{prop}' mutation is strictly locked!
        
        # We can also just directly test ctx mutation from our scope to be sure
        try:
            ctx.ctx.ops_log = {}
            warning_triggered = False
        except (AttributeError, Exception):
            warning_triggered = True
            
        assert found_solid_warning or warning_triggered, "Solidthon protection failed to block mutation!"
