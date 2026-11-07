import pytest
import sqlglot
from ursina_sql.ursinasqlv2 import UrsinaSQL
from ursina_sql.transpiler import SQLGlotPPTranspiler

def test_dot_join_transpilation():
    """Verify that the DOT JOIN syntax is correctly transpiled to a DotJoin IR node call."""
    sql = "SELECT * FROM src DOT JOIN weights w ON (a, b) MATCH (wa, wb) USING (i * j) AS score"
    
    transpiler = SQLGlotPPTranspiler({})
    code = transpiler.generate(sql)
    
    assert code is not None
    # Check for the characteristic .dot_join() call in the generated code
    assert ".dot_join(" in code
    assert "MATCH" in sql # Input verification
    assert "weights" in code
