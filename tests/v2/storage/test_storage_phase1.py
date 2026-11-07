"""
Smoke tests for Phase 1: BaseStorageEngine ABC and URI Resolver.

These tests verify:
    1. BaseStorageEngine cannot be instantiated directly (ABC enforcement).
    2. A concrete subclass that implements all abstract methods CAN be instantiated.
    3. URI parsing correctly extracts protocol and path.
    4. Path traversal attacks are caught by validate_path().
    5. EngineRegistry correctly maps protocols to engines.
    6. EngineRegistry raises on unknown protocols.
"""

import pytest
import sys
import os

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ursinas_core.storage import (
    BaseStorageEngine,
    TableMetadata,
    PartitionInfo,
    ColumnSchema,
    ColumnType,
)
from ursinas_core.uri import parse_uri, validate_path, EngineRegistry


# ── Helpers ──────────────────────────────────────────────────────────────


class MockStorageEngine(BaseStorageEngine):
    """Minimal concrete implementation for testing."""

    @property
    def name(self) -> str:
        return "mock"

    @property
    def protocol(self) -> str:
        return "mock"

    def get_metadata(self, uri):
        return TableMetadata(
            columns=[ColumnSchema(name="col_a", dtype=ColumnType.FLOAT32)],
            row_count=100,
        )

    def list_partitions(self, uri):
        return [PartitionInfo(partition_id=0, row_count=100)]

    def open_stream(self, uri, offset=0, length=-1):
        raise NotImplementedError("Mock does not support raw streams")

    def read_partition(self, uri, partition_id, columns=None):
        return {"col_a": [1.0] * 100}

    def write_table(self, uri, data, metadata=None, mode="overwrite"):
        pass  # No-op for testing


# ── Test: ABC Enforcement ────────────────────────────────────────────────


class TestBaseStorageEngineABC:

    def test_cannot_instantiate_directly(self):
        """BaseStorageEngine is abstract and cannot be instantiated."""
        with pytest.raises(TypeError):
            BaseStorageEngine()

    def test_concrete_subclass_can_be_instantiated(self):
        """A concrete subclass that implements all methods can be created."""
        engine = MockStorageEngine()
        assert engine.name == "mock"
        assert engine.protocol == "mock"

    def test_metadata_is_frozen(self):
        """TableMetadata is immutable (frozen dataclass)."""
        meta = TableMetadata(row_count=42)
        with pytest.raises(AttributeError):
            meta.row_count = 99  # type: ignore

    def test_partition_info_is_frozen(self):
        """PartitionInfo is immutable (frozen dataclass)."""
        part = PartitionInfo(partition_id=0, row_count=10)
        with pytest.raises(AttributeError):
            part.row_count = 20  # type: ignore

    def test_get_metadata_returns_correct_structure(self):
        """get_metadata returns a TableMetadata with correct fields."""
        engine = MockStorageEngine()
        meta = engine.get_metadata("mock://test")
        assert meta.row_count == 100
        assert len(meta.columns) == 1
        assert meta.columns[0].name == "col_a"

    def test_list_partitions_returns_list(self):
        """list_partitions returns a list of PartitionInfo."""
        engine = MockStorageEngine()
        parts = engine.list_partitions("mock://test")
        assert len(parts) == 1
        assert parts[0].partition_id == 0

    def test_read_partition_returns_dict(self):
        """read_partition returns a dict of column data."""
        engine = engine = MockStorageEngine()
        data = engine.read_partition("mock://test", 0)
        assert "col_a" in data
        assert len(data["col_a"]) == 100

    def test_read_table_default_merges_partitions(self):
        """The default read_table() iterates over partitions."""
        engine = MockStorageEngine()
        data = engine.read_table("mock://test")
        assert "col_a" in data

    def test_context_manager(self):
        """Engine supports with-statement."""
        with MockStorageEngine() as engine:
            assert engine.name == "mock"

    def test_integer_dictionary_in_metadata(self):
        """TableMetadata can carry Integer Dictionary mappings."""
        meta = TableMetadata(
            columns=[ColumnSchema(name="product", dtype=ColumnType.CATEGORICAL, dictionary_id="dict_product")],
            dictionaries={"dict_product": {42: "Overheating", 89: "High Temp"}},
        )
        assert meta.dictionaries["dict_product"][42] == "Overheating"


# ── Test: URI Parsing ────────────────────────────────────────────────────


class TestURIParsing:

    def test_file_protocol(self):
        protocol, path = parse_uri("file://./data/iris.urs")
        assert protocol == "file"
        assert path == "./data/iris.urs"

    def test_https_protocol(self):
        protocol, path = parse_uri("https://api.example.com/data")
        assert protocol == "https"
        assert path == "api.example.com/data"

    def test_ursinas_protocol(self):
        protocol, path = parse_uri("ursinas://db/table1")
        assert protocol == "ursinas"
        assert path == "db/table1"

    def test_no_protocol_defaults_to_file(self):
        protocol, path = parse_uri("./data/iris.urs")
        assert protocol == "file"
        assert path == "./data/iris.urs"

    def test_windows_path_defaults_to_file(self):
        protocol, path = parse_uri("C:\\data\\iris.urs")
        assert protocol == "file"

    def test_empty_uri_raises(self):
        with pytest.raises(ValueError, match="URI cannot be empty"):
            parse_uri("")

    def test_whitespace_uri_raises(self):
        with pytest.raises(ValueError, match="URI cannot be empty"):
            parse_uri("   ")


# ── Test: Path Traversal Protection ──────────────────────────────────────


class TestPathValidation:

    def test_parent_traversal_blocked(self):
        with pytest.raises(ValueError, match="Path traversal"):
            validate_path("../../etc/passwd")

    def test_null_byte_blocked(self):
        with pytest.raises(ValueError, match="Path traversal"):
            validate_path("data/iris\x00.urs")

    def test_tilde_blocked(self):
        with pytest.raises(ValueError, match="Path traversal"):
            validate_path("~/data/iris.urs")

    def test_clean_path_passes(self):
        result = validate_path("data/iris.urs")
        assert result  # normpath returns non-empty


# ── Test: Engine Registry ────────────────────────────────────────────────


class TestEngineRegistry:

    def test_register_and_resolve(self):
        registry = EngineRegistry()
        engine = MockStorageEngine()
        registry.register("mock", engine)
        
        resolved = registry.resolve("mock://test/data")
        assert resolved is engine

    def test_unknown_protocol_raises(self):
        registry = EngineRegistry()
        with pytest.raises(KeyError, match="No storage engine"):
            registry.resolve("unknown://test")

    def test_register_non_engine_raises(self):
        registry = EngineRegistry()
        with pytest.raises(TypeError, match="IStorageEngine"):
            registry.register("bad", "not_an_engine")  # type: ignore

    def test_resolve_with_path_validates(self):
        registry = EngineRegistry()
        engine = MockStorageEngine()
        registry.register("file", engine)
        
        resolved_engine, path = registry.resolve_with_path("file://data/iris.urs")
        assert resolved_engine is engine

    def test_resolve_with_path_blocks_traversal(self):
        registry = EngineRegistry()
        engine = MockStorageEngine()
        registry.register("file", engine)
        
        with pytest.raises(ValueError, match="Path traversal"):
            registry.resolve_with_path("file://../../etc/passwd")

    def test_unregister(self):
        registry = EngineRegistry()
        engine = MockStorageEngine()
        registry.register("mock", engine)
        
        removed = registry.unregister("mock")
        assert removed is engine
        assert "mock" not in registry

    def test_protocols_property(self):
        registry = EngineRegistry()
        registry.register("file", MockStorageEngine())
        registry.register("https", MockStorageEngine())
        
        assert set(registry.protocols) == {"file", "https"}

    def test_contains(self):
        registry = EngineRegistry()
        registry.register("file", MockStorageEngine())
        
        assert "file" in registry
        assert "https" not in registry


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
