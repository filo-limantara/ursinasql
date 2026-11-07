import pytest
import os
import sys
import subprocess

def get_iris_test_files():
    """Identify all iris flower test versions for parametrization."""
    root_dir = os.path.dirname(os.path.abspath(__file__))
    files = [
        os.path.join(root_dir, f) for f in os.listdir(root_dir)
        if f.startswith('ursinasql_') and f.endswith('_iris_flower.py')
    ]
    files.sort()
    return files

@pytest.mark.parametrize("test_file", get_iris_test_files())
def test_iris_flower_versions(test_file):
    """
    Subprocess-based execution of iris flower test variants.
    These files are standalone scripts that verify specific transpiler iterations.
    """
    import os
    env = os.environ.copy()
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
    env['PYTHONPATH'] = project_root + os.pathsep + env.get('PYTHONPATH', '')
    result = subprocess.run([sys.executable, test_file], capture_output=True, text=True, env=env, cwd=project_root)
    
    assert result.returncode == 0, f"Test {test_file} failed.\nSTDERR:\n{result.stderr}\nSTDOUT:\n{result.stdout}"
