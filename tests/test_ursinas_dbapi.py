import pytest
import numpy as np
import pyarrow as pa
from pathlib import Path
import os
import sys

# Add ursina_dev to sys.path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["DSQL_ALLOW_PICKLE"] = "1"

from ursinas_dbapi import connect, UrsinasConnection, UrsinasCursor

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "northwind_data"))

def test_dbapi_connection_context_manager():
    with connect(":memory:") as conn:
        assert isinstance(conn, UrsinasConnection)
        assert not conn._closed
        
        with conn.cursor() as cur:
            assert isinstance(cur, UrsinasCursor)
            assert not cur._closed
            
        assert cur._closed
    assert conn._closed

def test_dbapi_execute_fetchall():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM orders LIMIT 5")
            results = cur.fetchall()
            assert isinstance(results, list)
            assert len(results) == 5
            # each result should be a tuple
            for row in results:
                assert isinstance(row, tuple)

def test_dbapi_fetchone():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM orders LIMIT 2")
            row1 = cur.fetchone()
            assert isinstance(row1, tuple)
            row2 = cur.fetchone()
            assert isinstance(row2, tuple)
            row3 = cur.fetchone()
            assert row3 is None

def test_dbapi_fetchnumpy():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM order_details LIMIT 5")
            arr = cur.fetchnumpy()
            assert isinstance(arr, np.ndarray)
            assert arr.shape[0] == 5

def test_dbapi_fetcharrow():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM customers LIMIT 5")
            table = cur.fetcharrow()
            assert isinstance(table, pa.Table)
            assert table.num_rows == 5

def test_negative_closed_cursor():
    with connect(DATA_DIR) as conn:
        cur = conn.cursor()
        cur.close()
        
        with pytest.raises(Exception, match="Cursor is closed"):
            cur.execute("SELECT * FROM orders LIMIT 5")

def test_negative_invalid_query():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            with pytest.raises(SystemExit):
                # An invalid syntax
                cur.execute("SELECT * FORM orders INVALID SYNTAX")

def test_dbapi_phase2_get_description():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            assert cur.get_description() is None
            cur.execute("SELECT * FROM products LIMIT 1")
            desc = cur.get_description()
            assert isinstance(desc, tuple)
            assert len(desc) > 0
            assert isinstance(desc[0], tuple)
            assert len(desc[0]) == 7

def test_dbapi_phase2_get_rowcount():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            assert cur.get_rowcount() == -1
            cur.execute("SELECT * FROM products LIMIT 5")
            assert cur.get_rowcount() == 5

def test_dbapi_phase2_executemany():
    with connect(DATA_DIR) as conn:
        with conn.cursor() as cur:
            with pytest.raises(NotImplementedError):
                cur.executemany("SELECT * FROM products", [[1], [2]])

def test_dbapi_phase2_closeall():
    with connect(DATA_DIR) as conn:
        cur1 = conn.cursor()
        cur2 = conn.cursor()
        assert not cur1._closed
        assert not cur2._closed
        conn.closeall()
        assert cur1._closed
        assert cur2._closed
        assert conn._closed

def test_dbapi_phase3_register():
    import pandas as pd
    with connect(":memory:") as conn:
        df = pd.DataFrame({"colA": [10, 20], "colB": ["foo", "bar"]})
        conn.register("my_temp_table", df)
        
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM my_temp_table")
            res = cur.fetchall()
            assert len(res) == 2
            assert res[0] == (10, "foo")
            assert res[1] == (20, "bar")
            
        cur2 = conn.execute("SELECT * FROM my_temp_table")
        assert len(cur2.fetchall()) == 2
        
        conn.unregister("my_temp_table")
        # The engine defaults to returning an empty payload if the table is missing
        # rather than throwing a hard exception.
        cur3 = conn.execute("SELECT * FROM my_temp_table")
        assert len(cur3.fetchall()) == 0

def test_dbapi_phase4_register_function():
    with connect(":memory:") as conn:
        def dummy_function(x):
            return x * 2
        
        # Explicit function registration
        conn.register("DummyFunc", dummy_function, obj_type="function")
        
        # Assert it's injected
        assert "DummyFunc" in conn._context.functions
        assert conn._context.functions["DummyFunc"](5) == 10
        
        # Test unregistration
        conn.unregister("DummyFunc")
        assert "DummyFunc" not in conn._context.functions


def test_dbapi_explain_prediction_aumann_shapley():
    import numpy as np
    import pandas as pd
    
    with connect(":memory:") as conn:
        np.random.seed(42)
        X = np.random.randn(50, 4).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
        df_feat = pd.DataFrame(X, columns=['f0', 'f1', 'f2', 'f3'])
        df_tgt = pd.DataFrame({'target': y})
        
        conn.register("df_features", df_feat)
        conn.register("df_target", df_tgt)
        
        sql = '''config { model_mode = 'train', optimizer = 'adam', lr = 0.05, epochs = 3, loss_id = 'loss_calc' }
        with parameters p as (
            Optimized Tensor(4, 2, init='xavier') w,
            Optimized Tensor(2, init='zeros') b
        ),
        forward as (
            select matmul(features(x), p.w) + p.b as logits from df_features x
        ),
        loss_calc as (
            select cross_entropy(forward.logits, df_target.target) as loss_calc from forward
        )
        select * from forward'''
        
        with conn.cursor() as cur:
            cur.execute(sql, skip_lark=True)
            assert hasattr(cur, 'explain_prediction')
            assert hasattr(cur, 'explain_predict')
            
            # Explain first sample
            exp = cur.explain_predict(
                x_sample=df_feat.iloc[0],
                class_names=['Class_0', 'Class_1'],
                target_class=1
            )
            assert 'feature_table' in exp
            assert 'net_shift' in exp
            assert len(exp['feature_table']) == 4
            
            # Mathematical Game-Theoretic Efficiency Guarantee
            sum_contrib = exp['feature_table']['Prob_Contribution'].sum()
            assert abs(sum_contrib - exp['net_shift']) < 1e-5

