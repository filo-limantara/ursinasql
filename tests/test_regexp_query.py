import pytest
import pandas as pd
from ursinas_dbapi import connect
from ursina_torch.conversion import from_pandas

@pytest.fixture
def memory_db():
    conn = connect(":memory:")
    
    data_dict = {
        'id': [1, 2, 3, 4, 5],
        'name': [
            'Apple iPhone 14',
            'Samsung Galaxy S23',
            'Google Pixel 7',
            'apple watch series 8',
            'Samsung Galaxy Tab S8'
        ]
    }
    
    df_pd = pd.DataFrame(data_dict)
    df = from_pandas(df_pd, conn._context.ctx, string_strategy='ordinals', optimized=True)
    conn.register("t", df)
    return conn

def test_regexp_like_prefix(memory_db):
    # Anchor prefix
    q = "SELECT id, name FROM t WHERE REGEXP_LIKE(name, '^Apple')"
    cursor = memory_db.cursor()
    cursor.execute(q)
    res = cursor.fetchall()
    res = [r for r in res if r[0] != 0.0]
    assert len(res) == 1
    assert res[0][0] == 1

def test_regexp_like_alternation(memory_db):
    # Alternation
    q = "SELECT id, name FROM t WHERE REGEXP_LIKE(name, 'Galaxy|Watch')"
    cursor = memory_db.cursor()
    cursor.execute(q)
    res = cursor.fetchall()
    res = [r for r in res if r[0] != 0.0]
    # Should match 'Samsung Galaxy S23', 'Samsung Galaxy Tab S8'
    # 'apple watch series 8' has lowercase 'watch', 'Watch' will not match because it's case sensitive
    assert len(res) == 2
    ids = set(row[0] for row in res)
    assert ids == {2, 5}

def test_regexp_ilike(memory_db):
    # Case insensitive
    q = "SELECT id, name FROM t WHERE name ~* 'apple|watch'"
    cursor = memory_db.cursor()
    cursor.execute(q)
    res = cursor.fetchall()
    res = [r for r in res if r[0] != 0.0]
    assert len(res) == 2
    ids = set(row[0] for row in res)
    assert ids == {1, 4}

def test_not_regexp_like(memory_db):
    # Negation
    q = "SELECT id, name FROM t WHERE NOT REGEXP_LIKE(name, 'Samsung')"
    cursor = memory_db.cursor()
    cursor.execute(q)
    res = cursor.fetchall()
    res = [r for r in res if r[0] != 0.0]
    assert len(res) == 3
    ids = set(row[0] for row in res)
    assert ids == {1, 3, 4}

def test_regexp_ilike_negate(memory_db):
    # Case insensitive negated
    q = "SELECT id, name FROM t WHERE NOT name ~* 'apple|watch'"
    cursor = memory_db.cursor()
    cursor.execute(q)
    res = cursor.fetchall()
    res = [r for r in res if r[0] != 0.0]
    assert len(res) == 3
    ids = set(row[0] for row in res)
    assert ids == {2, 3, 5}
