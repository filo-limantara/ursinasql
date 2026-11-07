import pytest
import torch
import torch.nn as nn
import ursina_torch as pp
import ursina_torch.ssa as ps
from ursina_torch.ssa import TrainingSpec

def test_strict_compile_flag_propagation():
    """Verify that the strict_compile flag is correctly propagated to the compiled Model."""
    input_map = {'X': 'X'}
    ctx = ps.CTX(input_map=input_map)
    df = pp.DataFrame(ctx, db_name='X', cols=['f0'], types=[float])
    
    # Simple op with parameters so optim.Adam doesn't crash on empty parameter list
    res = df.linear(1)
    
    # Spec with strict_compile=True
    spec = TrainingSpec(
        epochs=1,
        compile_model=True,
        strict_compile=True, 
        compile_backend='eager',
        use_fabric=True
    )
    ctx.training_spec = spec
    
    # Compile
    ModelClass = ps.pytorch_compile(res, classtype='regressor')
    model = ModelClass(training_spec=spec)
    
    # Check that it's set
    assert model.spec.strict_compile is True
    
    # Verify execution doesn't crash on a simple case (fullgraph=True validation)
    X = torch.randn(10, 1)
    y = torch.randn(10, 1)
    
    model.fit(X, y)

if __name__ == '__main__':
    test_strict_compile_flag_propagation()
    print("Test passed without pytest intervention!")
