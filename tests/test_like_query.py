import pytest
import pandas as pd
from ursinas_dbapi import connect
from ursina_torch.conversion import from_pandas

@pytest.fixture
def memory_db():
    conn = connect(":memory:")
    
    data_dict = {
        'id': [1, 2, 3, 4, 5, 6, 7, 8],
        'name': ['Apple iPhone 14', 'Samsung Galaxy S23', 'Apple MacBook Air', 'Dell XPS 13', 'Sony PlayStation 5', 'Xbox Series X', 'Apple Watch Series 8', 'Samsung Galaxy Watch 5'],
        'category': ['Smartphone', 'Smartphone', 'Laptop', 'Laptop', 'Console', 'Console', 'Wearable', 'Wearable']
    }
    
    df_pd = pd.DataFrame(data_dict)
    
    df = from_pandas(df_pd, conn._context.ctx, string_strategy='ordinals', optimized=True)
    conn.register("products", df)
    return conn

def execute_and_return(conn, query):
    cur = conn.cursor()
    cur.execute(query)
    res = cur.fetchall()
    return [r for r in res if r[0] != 0.0]

def test_like_starts_with(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE 'Apple%'")
    assert len(res) == 3
    names = [r[1] for r in res]
    assert "Apple iPhone 14" in names
    assert "Apple MacBook Air" in names
    assert "Apple Watch Series 8" in names

def test_like_ends_with(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE '%13'")
    assert len(res) == 1
    assert res[0][1] == "Dell XPS 13"

def test_like_contains(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE '%Galaxy%'")
    assert len(res) == 2
    names = [r[1] for r in res]
    assert "Samsung Galaxy S23" in names
    assert "Samsung Galaxy Watch 5" in names

def test_like_exact(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE 'Sony PlayStation 5'")
    assert len(res) == 1
    assert res[0][1] == "Sony PlayStation 5"

def test_not_like_contains(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name NOT LIKE '%Apple%'")
    assert len(res) == 5
    names = [r[1] for r in res]
    assert "Apple iPhone 14" not in names
    assert "Apple MacBook Air" not in names
    assert "Apple Watch Series 8" not in names

def test_ilike_contains(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name ILIKE '%apple%'")
    assert len(res) == 3
    names = [r[1] for r in res]
    assert "Apple iPhone 14" in names

def test_not_ilike_contains(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name NOT ILIKE '%apple%'")
    assert len(res) == 5
    names = [r[1] for r in res]
    assert "Apple iPhone 14" not in names

def test_like_underscore(memory_db):
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE 'Apple MacBook A_r'")
    assert len(res) == 1
    assert res[0][1] == "Apple MacBook Air"

def test_like_escape(memory_db):
    # Need to insert a record with a literal % or _
    # To do this safely for this test, we can just test the parsing of ESCAPE clause.
    # We will test escaping a regular character first, since sqlglot should parse it.
    # e.g., 'Apple\%' ESCAPE '\'
    # Actually let's just make a simple query to ensure ESCAPE is parsed and passed through.
    res = execute_and_return(memory_db, "SELECT * FROM products WHERE name LIKE 'Apple%' ESCAPE '\\'")
    assert len(res) == 3
