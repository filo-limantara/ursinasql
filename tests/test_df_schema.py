import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ['URSINA_STRICT_SCHEMA'] = '1'

from ursinas_core.column_meta import ColumnMeta, DFSchema, empty_schema, schema_from_columns

def test_df_schema_creation():
    meta1 = ColumnMeta(name="A", original_dtype="int")
    meta2 = ColumnMeta(name="B", original_dtype="float")
    schema = schema_from_columns([meta1, meta2])
    assert schema.column_names == ["A", "B"]
    assert schema.get("A") is meta1
    assert schema.get("B") is meta2

def test_df_schema_select():
    schema = schema_from_columns([
        ColumnMeta(name="A"),
        ColumnMeta(name="B"),
        ColumnMeta(name="C"),
    ])
    selected = schema.select(["A", "C"])
    assert selected.column_names == ["A", "C"]

def test_df_schema_rename():
    schema = schema_from_columns([
        ColumnMeta(name="A", original_dtype="int")
    ])
    renamed = schema.rename({"A": "A_new"})
    assert renamed.column_names == ["A_new"]
    assert renamed.get("A_new").name == "A_new"
    assert renamed.get("A_new").original_dtype == "int"

def test_df_schema_union():
    schema1 = schema_from_columns([ColumnMeta(name="A")])
    schema2 = schema_from_columns([ColumnMeta(name="B")])
    unioned = schema1.union(schema2)
    assert unioned.column_names == ["A", "B"]

def test_validate_join_success():
    schema1 = schema_from_columns([ColumnMeta(name="A", original_dtype="string", source_id="s1")])
    schema2 = schema_from_columns([ColumnMeta(name="B", original_dtype="string", source_id="s1")])
    # Should not raise
    schema1.validate_join(schema2, "A", "B")

def test_validate_join_fail():
    schema1 = schema_from_columns([ColumnMeta(name="A", original_dtype="string", source_id="s1")])
    schema2 = schema_from_columns([ColumnMeta(name="B", original_dtype="string", source_id="s2")])
    with pytest.raises(ValueError, match="GraphBreak: Cannot GPU-join string columns"):
        schema1.validate_join(schema2, "A", "B")
