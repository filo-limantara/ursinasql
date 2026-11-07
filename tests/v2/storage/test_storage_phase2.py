"""
Verification tests for Phase 2: FileStorageEngine and BaseDF Integration.

This test verifies:
    1. FileStorageEngine correctly reads .urs ZIP files.
    2. FileStorageEngine provides mmap-like streams.
    3. BaseDF.from_uri() correctly initializes a DataFrame from storage.
    4. Graph parity: operations on a loaded DataFrame result in correct IRNodes.
"""

import pytest
import os
import zipfile
import json
import pyarrow as pa
import pyarrow.parquet as pq
import io
import sys

# Ensure the project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ursinas_core import (
    CTX, BaseDF, FileStorageEngine, EngineRegistry, 
    TableMetadata, ColumnType
)

@pytest.fixture
def urs_file(tmp_path):
    """Create a sample .urs file for testing."""
    path = tmp_path / "test_data.urs"
    
    # 1. Create data
    data = {
        "id": [1, 2, 3],
        "category": [10, 20, 10], # Integer Key
        "value": [1.1, 2.2, 3.3]
    }
    table = pa.Table.from_pydict(data)
    
    # 2. Write to ZIP
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
        # Parquet shard
        buf = io.BytesIO()
        pq.write_table(table, buf)
        z.writestr("part_0.parquet", buf.getvalue())
        
        # Manifest
        manifest = {
            "row_count": 3,
            "partition_count": 1,
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "category", "dtype": "categorical", "dictionary_id": "cat_dict"},
                {"name": "value", "dtype": "float64"}
            ],
            "dictionaries": {
                "cat_dict": {
                    "10": "Electronics",
                    "20": "Books"
                }
            },
            "extra": {
                "partitions": [
                    {"id": 0, "row_count": 3, "byte_offset": 0} # Dummy offset
                ]
            }
        }
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    
    return str(path)

def test_file_engine_metadata(urs_file):
    engine = FileStorageEngine(root_dir=os.path.dirname(urs_file))
    uri = f"file://{urs_file}"
    meta = engine.get_metadata(uri)
    
    assert meta.row_count == 3
    assert len(meta.columns) == 3
    assert meta.columns[1].name == "category"
    assert meta.columns[1].dtype.value == ColumnType.CATEGORICAL.value
    assert meta.dictionaries["cat_dict"]["10"] == "Electronics"

def test_file_engine_read_partition(urs_file):
    engine = FileStorageEngine(root_dir=os.path.dirname(urs_file))
    uri = f"file://{urs_file}"
    data = engine.read_partition(uri, 0)
    
    assert "id" in data
    assert data["id"] == [1, 2, 3]
    assert data["value"] == [1.1, 2.2, 3.3]

def test_basedf_from_uri(urs_file):
    ctx = CTX()
    registry = EngineRegistry()
    registry.register("file", FileStorageEngine(root_dir=os.path.dirname(urs_file)))
    
    uri = f"file://{urs_file}"
    df = BaseDF.from_uri(uri, ctx, registry)
    
    assert df.cols == ["id", "category", "value"]
    assert df.role == 'data'
    assert df.id in ctx.ops_log
    
    # Check IRNode
    node = ctx.ops_log[df.id]
    assert node.op_type == 'source'
    assert node.params['uri'] == uri

def test_graph_parity_after_load(urs_file):
    ctx = CTX()
    registry = EngineRegistry()
    registry.register("file", FileStorageEngine(root_dir=os.path.dirname(urs_file)))
    
    uri = f"file://{urs_file}"
    df = BaseDF.from_uri(uri, ctx, registry)
    
    # Perform an operation
    res = df.select(["id", "value"])
    
    assert res.cols == ["id", "value"]
    assert res.id in ctx.ops_log
    
    node = ctx.ops_log[res.id]
    assert node.op_type == 'select'
    assert node.inputs == [df.id]
    
    # Verify schema propagation
    schema = res.resolve_schema()
    assert schema.columns == ["id", "value"]

def test_mmap_stream(urs_file):
    engine = FileStorageEngine(root_dir=os.path.dirname(urs_file))
    uri = f"file://{urs_file}"
    
    # Just testing that we can open and seek
    stream = engine.open_stream(uri, offset=0, length=10)
    data = stream.read(4)
    assert len(data) == 4
    
    stream.seek(2)
    data2 = stream.read(4)
    assert len(data2) == 4
    
    stream.close()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
