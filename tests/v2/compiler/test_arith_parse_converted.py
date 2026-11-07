import pytest
from lark import Lark
from ursina_sql import language as ul

def test_arith_parse_basic():
    """Verify that the Lark parser can handle the basic arithmetic extensions (@)."""
    grammar = f"{ul.cfg_str}\n{ul.cfg_extension_str}"
    parser = Lark(grammar, start='expr', parser='earley')
    
    text = "a @ b + c"
    tree = parser.parse(text)
    assert tree is not None
    # Check that it contains the expected structure (literal or similar)
    assert "lv1_expr_literal_literal" in tree.pretty() or "arithmatic_expr" in tree.pretty()
