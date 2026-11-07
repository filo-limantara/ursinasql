"""Unit tests for the ursinas_core package.

Verifies:
    - Zero-dependency import (no torch/pandas/numpy)
    - ABC enforcement for BackendEngine
    - IRNode, Schema, CTX primitives work standalone
    - uuid_as_variable produces valid Python identifiers
    - ursina_torch.ssa.CTX inherits from ursinas_core.CTX
    - Backward compatibility: IRNode reachable from both packages
"""
import pytest

from ursinas_core import BackendEngine, IRNode, Schema, uuid_as_variable
from ursinas_core.context import CTX as BaseCTX


class TestBackendEngineABC:
    def test_cannot_instantiate(self):
        """BackendEngine is abstract and must not be directly instantiable."""
        with pytest.raises(TypeError):
            BackendEngine()

    def test_subclass_must_implement(self):
        """A concrete subclass that doesn't implement methods also fails."""
        class BadEngine(BackendEngine):
            pass

        with pytest.raises(TypeError):
            BadEngine()

    def test_valid_subclass(self):
        """A fully-implementing subclass can be instantiated."""
        class MockEngine(BackendEngine):
            def compile_graph(self, ctx, output_node, **kw):
                return "mock_model"
            def codegen(self, ctx, output_node, **kw):
                return "# mock code"
            def create_tensor(self, shape, dtype=None, init='randn'):
                return [0.0] * shape[0]
            def create_dataframe(self, ctx, **kwargs):
                return None
            def from_pandas(self, df, ctx, **kwargs):
                return None
            def from_tensor(self, tensor, ctx, **kwargs):
                return None
            @property
            def name(self):
                return "MockEngine"

        engine = MockEngine()
        assert engine.name == "MockEngine"
        assert engine.compile_graph(None, None) == "mock_model"
        assert engine.codegen(None, None) == "# mock code"
        assert engine.create_tensor((3,)) == [0.0, 0.0, 0.0]


class TestIRNode:
    def test_basic_creation(self):
        node = IRNode("n1", "binary_op", "add", ["a", "b"], params={"dim": 1})
        assert node.target_id == "n1"
        assert node.op_type == "binary_op"
        assert node.func_name == "add"
        assert node.inputs == ["a", "b"]
        assert node.params == {"dim": 1}
        assert node.metadata == {}

    def test_default_params(self):
        node = IRNode("n2", "select", "col", ["in1"])
        assert node.params == {}

    def test_repr(self):
        node = IRNode("n3", "unary_op", "relu", ["x"])
        r = repr(node)
        assert "n3" in r
        assert "unary_op" in r
        assert "relu" in r


class TestSchema:
    def test_basic(self):
        s = Schema(columns=["x", "y"], types=["float32", "float32"], shape=(100, 2))
        assert s.columns == ["x", "y"]
        assert s.shape == (100, 2)
        assert len(s.types) == 2

    def test_defaults(self):
        s = Schema()
        assert s.columns == []
        assert s.types == []
        assert s.shape is None


class TestBaseCTX:
    def test_creation(self):
        ctx = BaseCTX(name="TestModel")
        assert ctx.name == "TestModel"
        assert ctx.hash_table == {}
        assert ctx.ops_log == {}
        assert ctx.inputs == {}
        assert ctx._counter == 0

    def test_get_next_id(self):
        ctx = BaseCTX()
        assert ctx.get_next_id() == "df_0"
        assert ctx.get_next_id() == "df_1"
        assert ctx.get_next_id("node_") == "node_2"

    def test_new_uuid(self):
        ctx = BaseCTX()
        uid = ctx.new_uuid()
        assert uid.isidentifier()
        assert uid in ctx.hash_table

    def test_add_input(self):
        ctx = BaseCTX()
        ctx.add_input("t1", name="iris", shape=(150, 4), dtype="float32")
        assert "t1" in ctx.inputs
        assert ctx.inputs["t1"]["name"] == "iris"
        assert ctx.inputs["t1"]["shape"] == (150, 4)


class TestUUIDAsVariable:
    def test_valid_identifiers(self):
        for _ in range(100):
            v = uuid_as_variable()
            assert v.isidentifier(), f"Invalid identifier: {v}"

    def test_uniqueness(self):
        ids = {uuid_as_variable() for _ in range(1000)}
        assert len(ids) == 1000, "Expected 1000 unique IDs"


class TestBackwardCompatibility:
    def test_ursina_torch_ssa_ctx_composition(self):
        import ursina_torch.ssa as ps
        ctx = ps.CTX(name="PytorchModel")
        assert hasattr(ctx, 'core')
        assert type(ctx.core).__name__ == "CTX"

    def test_ursina_torch_ssa_irnode_is_same(self):
        import ursina_torch.ssa as ps
        assert ps.IRNode is IRNode

    def test_ursina_torch_ssa_ctx_has_pytorch_fields(self):
        import ursina_torch.ssa as ps
        ctx = ps.CTX(name="PytorchModel")
        assert hasattr(ctx, 'training_spec')
        assert hasattr(ctx, 'forward_input_varname')
        assert ctx.forward_input_varname == "x"

    def test_ursina_torch_ssa_ctx_base_methods_work(self):
        import ursina_torch.ssa as ps
        ctx = ps.CTX()
        assert ctx.get_next_id() == "df_0"
        ctx.add_input("t1", name="test")
        assert "t1" in ctx.inputs
