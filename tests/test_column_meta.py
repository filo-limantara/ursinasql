import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ['URSINA_STRICT_SCHEMA'] = '1'

from ursinas_core.column_meta import ColumnMeta

def test_column_meta_creation():
    meta = ColumnMeta(name="col_a", original_dtype="int", source_id="123")
    assert meta.name == "col_a"
    assert meta.original_dtype == "int"
    assert meta.source_id == "123"

def test_column_meta_strict_schema_string():
    # String columns MUST have source_id
    with pytest.raises(ValueError, match="MUST have source_id"):
        ColumnMeta(name="col_b", original_dtype="string", source_id=None)

def test_column_meta_strict_schema_embedding():
    # Embedding columns MUST have string_mapping
    with pytest.raises(ValueError, match="needs embedding but has no string_mapping"):
        ColumnMeta(name="col_c", needs_embedding=True, string_mapping=None)

def test_column_meta_immutability():
    meta = ColumnMeta(name="col_a")
    with pytest.raises(Exception): # Solidthon prevents mutation
        meta.name = "new_name"

def test_column_meta_renamed():
    meta = ColumnMeta(name="col_a", original_dtype="int", source_id="123")
    new_meta = meta.renamed("new_col_a")
    assert new_meta.name == "new_col_a"
    assert new_meta.original_dtype == "int"
    assert new_meta.source_id == "123"
    assert new_meta is not meta # Returns a new instance
