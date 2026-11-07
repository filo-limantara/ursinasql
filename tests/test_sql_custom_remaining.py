import pytest
import sqlglot
from ursina_sql.ursinasqlv2 import UrsinaSQL

class TestRemainingCustomOps:
    def test_optimized_table_parse(self):
        # Covers OptimizedTable AST node
        sql = "SELECT * FROM OPTIMIZED src(loss = 0.5)"
        ast = sqlglot.parse_one(sql, read=UrsinaSQL)
        assert ast is not None

    def test_single_parameter_parse(self):
        # Covers SingleParameter AST node
        sql = "WITH PARAMETER W AS (SELECT * FROM src) SELECT * FROM src"
        ast = sqlglot.parse_one(sql, read=UrsinaSQL)
        assert ast is not None
        
    def test_treshold_parse(self):
        # Covers Treshold AST node
        sql = "SELECT src IS SIMILAR TO target USING LANGUAGE 'en' WITH HARD TRESHOLD 0.5 AS result FROM src"
        ast = sqlglot.parse_one(sql, read=UrsinaSQL)
        assert ast is not None
