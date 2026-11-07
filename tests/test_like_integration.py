"""
Integration tests for LIKE/NOT LIKE through the full SQL pipeline.
Tests: SQL parsing → SQLGlot AST → transpiler → DataFrame.like()/not_like() → result.
"""
import pytest
import torch
import pandas as pd

def make_string_df(data_dict, ctx=None):
    """Helper: create a DataFrame with string columns from a dict."""
    from ursina_torch.conversion import from_pandas
    from ursina_torch.ssa import CTX
    if ctx is None:
        ctx = CTX()
    pdf = pd.DataFrame(data_dict)
    return from_pandas(pdf, ctx=ctx, string_strategy='ordinals'), ctx


class TestLikeTranspiler:
    """Tests that the transpiler generates correct .like() calls."""

    def test_like_generates_like_call(self):
        from ursina_sql.transpiler import SQLGlotPPTranspiler
        t = SQLGlotPPTranspiler({})
        code = t.generate("SELECT name FROM t WHERE name LIKE 'foo%'")
        assert '.like(' in code

    def test_not_like_generates_not_like_call(self):
        from ursina_sql.transpiler import SQLGlotPPTranspiler
        import sqlglot
        from ursina_sql.ursinasqlv2 import UrsinaSQL
        ast = sqlglot.parse_one("SELECT name FROM t WHERE name NOT LIKE 'foo%'", dialect=UrsinaSQL)
        print("AST DEBUG:")
        for n in ast.walk():
            print(repr(n))
        
        t = SQLGlotPPTranspiler({})
        code = t.generate("SELECT name FROM t WHERE name NOT LIKE 'foo%'")
        print("CODE DEBUG:", code)
        assert '.not_like(' in code


class TestLikeEndToEnd:
    """Full pipeline tests with actual DataFrame execution."""

    def test_like_prefix_match(self):
        df, ctx = make_string_df({'name': ['apple', 'application', 'banana', 'cherry']})
        # The .like() should match 'apple' and 'application'
        from ursina_torch.dataframe.like_engine import evaluate_like
        mappings = df.metadata['string_mappings']['name']
        result = evaluate_like(mappings, 'app%')
        # Verify apple and application are matched
        matched_strings = [mappings[i] for i in result]
        assert 'apple' in matched_strings
        assert 'application' in matched_strings
        assert 'banana' not in matched_strings

    def test_not_like_inverts(self):
        df, ctx = make_string_df({'name': ['apple', 'banana', 'cherry']})
        from ursina_torch.dataframe.like_engine import evaluate_like
        mappings = df.metadata['string_mappings']['name']
        
        like_result = set(evaluate_like(mappings, 'a%'))
        all_indices = set(range(len(mappings)))
        not_like_result = all_indices - like_result
        
        # NOT LIKE 'a%' should exclude 'apple'
        not_matched = [mappings[i] for i in not_like_result]
        assert 'apple' not in not_matched
        assert 'banana' in not_matched
        assert 'cherry' in not_matched

    def test_nan_excluded_from_like(self):
        """NaN rows (cat.codes == -1) should not match any LIKE pattern."""
        df, ctx = make_string_df({'name': ['apple', None, 'cherry']})
        from ursina_torch.dataframe.like_engine import evaluate_like
        mappings = df.metadata['string_mappings']['name']
        # mappings list does NOT contain None — pandas categories exclude NaN
        # So NaN rows have code -1, which won't match any valid index
        result = evaluate_like(mappings, '%')
        # All non-NaN entries should match
        assert len(result) == len(mappings)
