import pytest
from ursina_sql.transpiler import SQLGlotPPTranspiler

def test_transpiler_determinism():
    sql = """
    SELECT 
        id, 
        age * 2 AS double_age,
        salary + bonus AS total_comp
    FROM employees
    WHERE age > 18
    """
    
    transpiler1 = SQLGlotPPTranspiler({})
    code1 = transpiler1.generate(sql)
    
    transpiler2 = SQLGlotPPTranspiler({})
    code2 = transpiler2.generate(sql)
    
    assert code1 == code2, "Transpiler output is non-deterministic!"
