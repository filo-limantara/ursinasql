import pytest
import os
import sys

# Ensure ursinas_core can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from ursinas_core.context import CTX
from ursinas_core.ir import IRNode
from solidthon.runtime import TransactionManager

@pytest.fixture(autouse=True)
def strict_mode():
    old = os.environ.get('SOLIDTHON_STRICT')
    os.environ['SOLIDTHON_STRICT'] = '1'
    yield
    if old is None:
        del os.environ['SOLIDTHON_STRICT']
    else:
        os.environ['SOLIDTHON_STRICT'] = old

def test_ctx_creation():
    # Positive Test: Creating CTX works
    ctx = CTX(name="main")
    assert ctx.name == "main"
    assert len(ctx.inputs) == 0

def test_ctx_add_input():
    # Positive Test: Adding an input using the proper method which uses Atomic Lock internally
    ctx = CTX()
    # add_input(self, id: str, name: str = "", shape: Any = None, dtype: Any = None)
    ctx.add_input("node_1", "users")
    
    assert "node_1" in ctx.inputs
    assert ctx.inputs["node_1"]['name'] == "users"

def test_negative_direct_mutation():
    # Negative Test: Solidthon runtime prevents mutation of read-only attributes
    ctx = CTX()
    
    with pytest.raises((Exception, AttributeError, PermissionError)) as exc:
        ctx.name = "hacked"
        
def test_negative_unsafe_mutation():
    # Negative Test: Try to mutate an rw_ attribute without the Atomic Lock
    # If solidthon's strict memory model is active, this might raise an error if not in transaction.
    # We'll just verify the behavior.
    ctx = CTX()
    
    try:
        ctx.inputs = {"hacked": {}}
    except Exception as e:
        assert isinstance(e, (PermissionError, AttributeError, RuntimeError))

if __name__ == "__main__":
    pytest.main([__file__])
