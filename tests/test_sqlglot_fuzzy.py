import pytest
import sqlglot
from sqlglot import exp

from ursina_sql.ursinasqlv2 import UrsinaSQL

def test_parse_fuzzy_sets():
    tests = [
        "ALTER TABLE users ADD FUZZY SET 'Age:Young' = TRAPMF(col='age', a=0, b=0, c=20, d=30)",
        "WITH FUZZY SETS ('young' AS GAUSSMF(sigma=5, c=25)) SELECT * FROM users",
        "SELECT * FROM users WHERE Age IS SIMILAR TO 'young' BINDING FUZZY SETS ('young' AS GAUSSMF(sigma=5, c=25))",
        "ALTER TABLE users ADD FUZZY SET 'Age:Young' = LEARNABLE TRAPMF(col='age', a=0, b=0, c=20, d=30)",
        "WITH FUZZY SETS ('young' AS LEARNABLE GAUSSMF(sigma=5, c=25)) SELECT * FROM users",
    ]

    for t in tests:
        ast = sqlglot.parse_one(t, read=UrsinaSQL)
        print(repr(ast))

if __name__ == '__main__':
    pytest.main([__file__, "-s"])
