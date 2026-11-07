import pytest
import sqlglot
from ursina_sql.ursinasqlv2 import UrsinaSQL, Similar

def test_fuzzy_join_ast_identification():
    """Verify that the Similar node is correctly identified in the SQL AST."""
    sql = "SELECT * FROM a JOIN b ON a.name IS SIMILAR TO b.name"
    ast = sqlglot.parse(sql, dialect=UrsinaSQL)[0]
    
    # Check that it contains the Similar node
    assert ast.find(Similar) is not None, "Similar node NOT found in AST"
    
    # Check SQL generation back to dialect
    sql_generated = ast.sql(dialect=UrsinaSQL)
    assert "IS SIMILAR TO" in sql_generated.upper()
