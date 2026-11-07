import pytest
import torch
import os
import shutil

from solidthon.runtime import TransactionManager
from ursina_torch.dataframe import DataFrame
from ursina_torch.ssa import CTX
from ursinas_core.storage import ColumnSchema, TableMetadata

def test_vibe_coding_exemption():
    """Positive Test: Proves ursina_torch.DataFrame is EXEMPT from @solid."""
    ctx = CTX()
    df = DataFrame(ctx=ctx, cols=['a'], types=[torch.float32])
    
    # In a @solid class, this would raise AttributeError: Solidthon Security
    # Because DataFrame is exempt, we can "vibe code" and dynamically add attributes
    try:
        df.my_dynamic_state = "hello world"
        df._pytorch_hook_tracker = True
    except AttributeError:
        pytest.fail("ursina_torch.DataFrame incorrectly enforced Solidthon memory locks! It must be exempt.")
        
    assert df.my_dynamic_state == "hello world"

def test_graph_building_positive():
    """Positive Test: Proves Pandas operations correctly compile into the IRNode graph."""
    ctx = CTX()
    df = DataFrame(data={'feature': torch.tensor([1.0, 2.0, 3.0])}, ctx=ctx)
    
    # Mocking Pandas-like operations
    res = df.op('add', 5.0)
    
    # Assert the graph captured it correctly
    assert len(ctx.ops_log) == 2  # 1 for external_tensor/combine_dfs, 1 for add
    op_nodes = list(ctx.ops_log.values())
    
    assert op_nodes[1].op_type == 'binary_op'
    assert op_nodes[1].func_name == 'add'

def test_gateway_serialization_positive(tmp_path):
    """Positive Test: DataFrame.save() safely wraps operations and writes to Kernel Space."""
    save_dir = str(tmp_path / "test_gateway.urs")
    
    ctx = CTX()
    df = DataFrame(data={
        'feat1': torch.tensor([1.0, 2.0]),
        'feat2': torch.tensor([3.0, 4.0])
    }, ctx=ctx)
    
    # Should safely cast and write using TransactionManager under the hood
    df.save(save_dir)
    
    assert os.path.exists(save_dir)
    
    # Load back
    loaded_df = DataFrame.load(save_dir)
    assert len(loaded_df.cols) == 2
    assert 'feat1' in loaded_df.cols
    assert 'feat2' in loaded_df.cols

def test_kernel_protection_negative(monkeypatch):
    """Negative Test: User Space cannot manually bypass the Gateway to mutate Kernel Space."""
    monkeypatch.setenv("SOLIDTHON_STRICT", "1")
    ctx = CTX()
    df = DataFrame(ctx=ctx, cols=['a'], types=[torch.float32])
    
    # The CTX object exposes _counter under the hood (via get_next_id mapping).
    # Attempting to manually overwrite internal core state SHOULD FAIL or WARN heavily.
    with pytest.raises(RuntimeError, match="SolidMemoryAccessError"):
        # We can't mutate the internal dictionary directly or internal states outside atomic lock
        df.ctx.core._counter = 9999
        
    # We also shouldn't be able to mutate an IRNode once created!
    df2 = df.op('add', 1.0)
    last_op = list(ctx.ops_log.values())[-1]
    
    with pytest.raises(RuntimeError, match="SolidMemoryAccessError"):
        last_op.func_name = "sub" # Immutable!
