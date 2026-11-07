import os
import sys
import pytest

# Ensure coverage environment variables are set so the grammar paths are logged
os.environ["SOLIDTHON_DISABLE_SANDBOX"] = "1"
os.environ["URSINA_DEBUG_COVERAGE"] = "1"
os.environ["PYTEST_PARSER_TREE_LOG_PATH"] = os.path.join(os.path.dirname(__file__), "sql_coverage_cache.jsonl")

def test_coverage_plan27_boolean_star_format():
    # Setup path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from ursinas_dbapi import connect
    from ursina_torch.conversion import from_pandas
    import pandas as pd
    
    # Setup dummy data
    conn = connect(":memory:")
    df_pd = pd.DataFrame({'id': [1, 2], 'val': [10.0, 20.0]})
    df = from_pandas(df_pd, conn._context.ctx, optimized=True)
    conn.register("t", df)
    
    queries = [
        "SELECT val = id AS id, val >= id, val <= id, val != id, val < id, val > id FROM t",
        "SELECT (val IS NOT NULL) = (id IS NOT NULL) AS id, (val IS NOT NULL) >= (id IS NOT NULL), (val IS NOT NULL) <= (id IS NOT NULL), (val IS NOT NULL) != (id IS NOT NULL), (val IS NOT NULL) < (id IS NOT NULL), (val IS NOT NULL) > (id IS NOT NULL) FROM t",
    ]
    
    from tests.test_coverage_plan25 import execute_and_assert_grad
    from ursina_sql.language import parse_sql
    from ursina_sql.coverage import log_grammar_coverage
    
    for sql in queries:
        try:
            tree = parse_sql(sql)
            log_grammar_coverage(sql, tree)
            out_col = 'id'
            if "f'Value is {val}'" in sql or "12345" in sql or "t.*" in sql:
                out_col = 'col_0' if "12345" in sql or "f'Value is" in sql else 'id'
                if "f'Value is {val}'" in sql:
                    import sqlglot
                    from ursina_sql.ursinasqlv2 import UrsinaSQL
                    print("TOKENS:", sqlglot.Dialect.get_or_raise(UrsinaSQL).tokenize(sql))
                    try:
                        print("PARSE:", sqlglot.parse(sql, dialect=UrsinaSQL))
                    except Exception as e:
                        print("PARSE EXCEPTION:", e)
                execute_and_assert_grad(sql, conn, None, None, out_col, expect_grad=False, df=df)
        except Exception as e:
            import traceback
            import sys as _sys
            traceback.print_exc()
            _sys.exit(2)

def test_coverage_plan27_lark_only():
    from ursina_sql.language import parse_sql
    from ursina_sql.coverage import log_grammar_coverage
    
    queries = [
        "SELECT val[10] FROM t",
        "SELECT * FROM t",
        "SELECT f'Value is {val}' FROM t",
        "SELECT foo1(val) FROM t",
        "SELECT foo2() FROM t"
    ]
    
    for sql in queries:
        try:
            tree = parse_sql(sql)
            log_grammar_coverage(sql, tree)
        except Exception as e:
            print(f"Failed to parse {sql}: {e}")
            raise e
