import pytest
from ursina_torch.dataframe.core import DataFrame
from ursina_sql.executor import URSINASQLContext
import torch

def test_type_interaction_matrix():
    def df_to_dict(df):
        out = {}
        tensor = df.to_tensor()
        for i, c in enumerate(df.cols):
            out[c] = tensor[:, i].tolist()
        return out

    # Setup context and dummy data
    ctx = URSINASQLContext()
    
    # We will simulate the table schema manually here or rely on DataFrame metadata
    df = DataFrame(
        data={
            "fuzzymv_col1": torch.tensor([[0.2], [0.8], [0.5]]),
            "fuzzymv_col2": torch.tensor([[0.9], [0.1], [0.5]]),
            "float_col": torch.tensor([[1.0], [2.0], [3.0]]),
            "bool_col": torch.tensor([[1], [0], [1]])  # 1 is true, 0 is false
        },
        ctx=ctx.ctx
    )
    # Manually flag metadata for type testing
    df.metadata.setdefault("original_dtypes", {})["fuzzymv_col1"] = "FUZZYMV"
    df.metadata.setdefault("original_dtypes", {})["fuzzymv_col2"] = "FUZZYMV"
    df.metadata.setdefault("original_dtypes", {})["float_col"] = "FLOAT"
    df.metadata.setdefault("original_dtypes", {})["bool_col"] = "BOOLEAN"
    
    ctx.data_frames["test_table"] = df
    
    conn = ctx.connect()
    
    # Permitted operations
    # 1. FUZZYMV AND FUZZYMV
    res = conn.execute("SELECT fuzzymv_col1 AND fuzzymv_col2 FROM test_table")
    out = df_to_dict(res.fetchdf())
    assert [round(x, 4) for x in out["col_0"]] == [min(0.2, 0.9), min(0.8, 0.1), min(0.5, 0.5)]

    # 2. BOOLEAN AND FUZZYMV
    res = conn.execute("SELECT bool_col AND fuzzymv_col1 FROM test_table")
    out = df_to_dict(res.fetchdf())
    assert [round(x, 4) for x in out["col_0"]] == [min(1.0, 0.2), min(0.0, 0.8), min(1.0, 0.5)]
    
    # 3. Explicit CAST(FUZZYMV AS FLOAT) * FLOAT
    res = conn.execute("SELECT CAST(fuzzymv_col1 AS FLOAT) * float_col FROM test_table")
    out = df_to_dict(res.fetchdf())
    # 0.2*1=0.2, 0.8*2=1.6, 0.5*3=1.5
    assert [round(x, 4) for x in out["col_0"]] == [0.2, 1.6, 1.5]

    # Forbidden operations
    with pytest.raises(Exception):
        conn.execute("SELECT fuzzymv_col1 * fuzzymv_col2 FROM test_table").fetchdf()
    
    with pytest.raises(Exception):
        conn.execute("SELECT fuzzymv_col1 + float_col FROM test_table").fetchdf()

    # 4. Custom Variants (Phase 2)
    # AND::EINSTEIN
    res = conn.execute("SELECT fuzzymv_col1 AND::EINSTEIN fuzzymv_col2 FROM test_table")
    out = df_to_dict(res.fetchdf())
    # Einstein T-norm: (a*b)/(2 - (a+b-a*b))
    def einstein_and(a, b):
        ab = a * b
        return ab / (2.0 - (a + b - ab))
    expected_ein = [einstein_and(0.2, 0.9), einstein_and(0.8, 0.1), einstein_and(0.5, 0.5)]
    assert [round(x, 4) for x in out[list(out.keys())[0]]] == [round(x, 4) for x in expected_ein]

    # 5. NULL handling (Phase 0)
    # We add a row with 0.0 to fuzzymv_col1 and target NULL (0.0). FuzzyIS is ~ / IS SIMILAR
    df_null = DataFrame(
        data={"fuzzymv_col1": torch.tensor([float('nan'), 0.5])},
        ctx=ctx.ctx
    )
    df_null.metadata.setdefault("original_dtypes", {})["fuzzymv_col1"] = "FUZZYMV"
    ctx.data_frames["test_null_table"] = df_null
    conn = ctx.connect()
    
    # 0.0 is NULL, it should crash the query when evaluated
    with pytest.raises(Exception, match="NULL values"):
        res = conn.execute("SELECT fuzzymv_col1 IS SIMILAR TO 'test' FROM test_null_table")
        res.fetchdf().to_tensor()
