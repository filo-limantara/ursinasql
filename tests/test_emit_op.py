import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ursinas_core.df import BaseDF
from ursinas_core.context import CTX
from ursinas_core.column_meta import empty_schema

def test_emit_op_basic():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=["A"], types=["float"], id="df_1")
    new_df = df._emit_op(
        op_type="filter",
        func_name="where",
        params={"cond": "A > 0"}
    )
    
    assert new_df.cols == ["A"]
    assert new_df.id != "df_1"
    assert new_df.id in ctx.ops_log
    
    node = ctx.ops_log[new_df.id]
    assert node.op_type == "filter"
    assert node.func_name == "where"
    assert node.inputs == ["df_1"]
    assert node.params == {"cond": "A > 0"}

def test_emit_op_schema_preservation():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=["A"], types=["float"], id="df_1", df_schema=empty_schema())
    new_df = df._emit_op(
        op_type="filter",
        func_name="where",
    )
    assert new_df.df_schema is df.df_schema # Inherits schema if not provided
