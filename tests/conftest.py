import torch  # Must be imported first on Windows to prevent DLL cache / load-order errors
import pytest
import sys
import os
import types
from pathlib import Path

# Ensure project root strictly precedes src on sys.path (case-insensitive on Windows)
_project_root = Path(__file__).resolve().parent.parent
_root_str = str(_project_root)
_src_str = str(_project_root / "src")
_norm_root = os.path.normcase(os.path.abspath(_root_str))
_norm_src = os.path.normcase(os.path.abspath(_src_str))
sys.path[:] = [
    _p for _p in sys.path
    if not _p or os.path.normcase(os.path.abspath(_p)) not in (_norm_root, _norm_src)
]
sys.path.insert(0, _src_str)
sys.path.insert(0, _root_str)

# Resolve pointer files in workspace root (solidthon, solidmb, solidtm, ursirag)
for _pointer_name in ["solidthon", "solidmb", "solidtm", "ursirag"]:
    _ptr_file = _project_root / _pointer_name
    if _ptr_file.is_file():
        try:
            _target_path = _ptr_file.read_text(encoding="utf-8").strip()
            if _target_path:
                _parent_path = str(Path(_target_path).parent)
                if _parent_path not in sys.path:
                    sys.path.insert(0, _parent_path)
                if _target_path not in sys.path:
                    sys.path.insert(0, _target_path)
        except Exception:
            pass

# Automatically configure grammar coverage cache
_coverage_log = Path(__file__).parent / "sql_coverage_cache.jsonl"
if not _coverage_log.exists():
    _coverage_log.touch()
os.environ['PYTEST_PARSER_TREE_LOG_PATH'] = str(_coverage_log)
if sys.platform == 'win32':
    try:
        import triton
        # Verify triton is genuinely working
        _ = getattr(triton, "__version__", None)
    except Exception:
        import importlib.machinery
        _triton_dummy = types.ModuleType('triton')
        _triton_dummy.__spec__ = importlib.machinery.ModuleSpec('triton', None)
        _triton_dummy.__version__ = "3.2.0-mock"

        class _DummyConfig:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs
                self.num_warps = kwargs.get('num_warps', 4)
                self.num_stages = kwargs.get('num_stages', 2)

        _triton_dummy.Config = _DummyConfig

        class _DummyAttrsDescriptor:
            def __init__(self, *args, **kwargs):
                self.property_values = {"tt.divisibility": 16, "tt.equal_to": 1}
            @classmethod
            def from_dict(cls, d):
                return cls()

        _triton_dummy.compiler = types.ModuleType('triton.compiler')
        _triton_compiler_compiler = types.ModuleType('triton.compiler.compiler')
        _triton_compiler_compiler.AttrsDescriptor = _DummyAttrsDescriptor
        _triton_dummy.compiler.compiler = _triton_compiler_compiler

        sys.modules['triton'] = _triton_dummy
        sys.modules['triton.compiler'] = _triton_dummy.compiler
        sys.modules['triton.compiler.compiler'] = _triton_compiler_compiler

import builtins
import solidthon.runtime

# Restore original import to avoid recursive torch initialization crashes in Pytest
if hasattr(solidthon.runtime, '_original_import'):
    builtins.__import__ = solidthon.runtime._original_import

import solidthon.system
if hasattr(solidthon.system, 'system') and hasattr(solidthon.system.system, 'watchdog'):
    solidthon.system.system.watchdog.start = lambda *args: None

def pytest_addoption(parser):
    parser.addoption("--new-only", action="store_true")
    parser.addoption("--folders", action="store", default="")

def pytest_generate_tests(metafunc):
    if "case_path" not in metafunc.fixturenames:
        return
    base_dir = Path(__file__).parent
    folders = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("case_")]
    
    folders_arg = metafunc.config.getoption("folders")
    if folders_arg:
        target_names = folders_arg.split(",")
        folders = [d for d in folders if d.name in target_names]
        
    if metafunc.config.getoption("new_only"):
        # A folder is 'new' if it has no log files in validation
        folders = [d for d in folders if not list((d / "validation").glob("*.log"))]
        
    metafunc.parametrize("case_path", folders, ids=[d.name for d in folders])

def pytest_collection_modifyitems(session, config, items):
    """
    Ensure heavy research benchmark suites in paper2 run last.
    Preserves relative order within normal and paper2 test partitions.
    """
    normal_items = []
    paper2_items = []
    for item in items:
        if "paper2" in str(item.fspath):
            paper2_items.append(item)
        else:
            normal_items.append(item)
    items[:] = normal_items + paper2_items

def pytest_sessionstart(session):
    import uuid
    os.environ['PYTEST_SESSION_ID'] = str(uuid.uuid4())

def pytest_sessionfinish(session, exitstatus):
    """
    Hook that is called after whole test run finishes.
    Automatically update sql_grammar_coverage.md when tests finish.
    """
    # Do not execute heavy cleanup or documentation generation during test discovery or when skipped
    if getattr(session.config.option, 'collectonly', False) or os.environ.get('SKIP_GEN_GRAMMAR_ASSETS', '0') == '1':
        return

    # Compact the JSONL file to remove stale data from deleted/re-run tests
    try:
        import json
        import ast
        from pathlib import Path
        
        if _coverage_log.exists():
            with open(_coverage_log, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
            current_session_id = os.environ.get('PYTEST_SESSION_ID', '')
            
            # 1. Identify which tests were run in this session
            tests_run_in_this_session = set()
            parsed_lines = []
            for line in lines:
                if not line.strip(): continue
                try:
                    data = json.loads(line)
                    parsed_lines.append(data)
                    if data.get('session_id') == current_session_id:
                        tests_run_in_this_session.add(data.get('test_name'))
                except Exception:
                    pass
                    
            # 2. Extract valid tests currently in codebase to handle deleted tests
            valid_tests = set()
            tests_dir = Path(__file__).parent
            for test_file in tests_dir.rglob("*.py"):
                try:
                    content = test_file.read_text(encoding="utf-8")
                    tree = ast.parse(content)
                    for node in tree.body:
                        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                            valid_tests.add(node.name)
                        elif isinstance(node, ast.ClassDef):
                            for subnode in node.body:
                                if isinstance(subnode, ast.FunctionDef) and subnode.name.startswith("test_"):
                                    valid_tests.add(subnode.name)
                except Exception:
                    pass

            # 3. Filter lines
            compacted_lines = []
            for data in parsed_lines:
                test_name = data.get('test_name')
                
                # Exclude if test no longer exists in codebase
                if test_name not in valid_tests:
                    continue
                    
                # If this test was run in THIS session, only keep its lines from THIS session
                if test_name in tests_run_in_this_session:
                    if data.get('session_id') != current_session_id:
                        continue
                        
                compacted_lines.append(json.dumps(data) + '\n')
                
            with open(_coverage_log, 'w', encoding='utf-8') as f:
                f.writelines(compacted_lines)
    except Exception as e:
        print(f"\nFailed to compact coverage log: {e}")

    # Only generate if we actually ran some tests (i.e., not just collecting or if no tests were found)
    if exitstatus in (0, 1): # 0 = all pass, 1 = some failed
        try:
            import sys
            from pathlib import Path
            project_root = Path(__file__).parent.parent
            scripts_dir = project_root / "scripts"
            if str(scripts_dir) not in sys.path:
                sys.path.append(str(scripts_dir))
                
            import gen_grammar_assets
            print("\nGenerating grammar coverage assets...")
            gen_grammar_assets.generate_assets()
        except Exception as e:
            print(f"\nFailed to generate grammar coverage: {e}")
