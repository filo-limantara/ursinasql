import pytest
from ursina_sql.transpiler import SQLGlotPPTranspiler
import ursina_torch as pp
import ursina_torch.ssa as ps
from ursina_sql import ops as _ops


def test_transpile_malformed_sql():
    """Malformed SQL should raise a parse or transpilation error."""
    transpiler = SQLGlotPPTranspiler({})
    with pytest.raises(Exception):
        transpiler.generate("SELECT * FROM invalid syntax WHERE")


def test_empty_dataframe():
    """Empty DataFrame (with ctx) should have zero columns."""
    ctx = ps.CTX()
    df = pp.DataFrame(ctx=ctx, cols=[], types=[])
    assert df.cols == []


def test_missing_columns():
    """Transpiled code referencing a table should generate get_table()."""
    transpiler = SQLGlotPPTranspiler({})
    pt_code = transpiler.generate("SELECT nonexistent_col FROM my_table")
    assert "get_table('my_table')" in pt_code


def test_unregistered_custom_ops():
    """Calling _ops.get() on an unregistered op should return None."""
    result = _ops.get("MY_FAKED_OP_THAT_DOES_NOT_EXIST")
    assert result is None, "Expected None for unregistered custom op"
