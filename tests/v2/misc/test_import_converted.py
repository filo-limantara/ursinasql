import pytest

def test_import_ursinasqllib():
    """Verify that ursinasqllib can be imported from the current environment."""
    try:
        from ursina_sql import ursinasqllib
    except ImportError as e:
        pytest.fail(f"Import failed: {e}")
    except SyntaxError as e:
        pytest.fail(f"SyntaxError during import: {e}")
    
    assert ursinasqllib is not None
