import os
import sys
import inspect
import json
from lark import Tree

def log_grammar_coverage(raw_sql, lark_tree):
    log_path = os.environ.get('PYTEST_PARSER_TREE_LOG_PATH')
    if not log_path:
        return

    # Fail fast if path is invalid/unwritable
    try:
        # Check if we can open it in append mode
        with open(log_path, 'a', encoding='utf-8') as f:
            pass
    except OSError as e:
        sys.stderr.write(f"CRITICAL ERROR: Failed to open coverage log path '{log_path}': {e}\n")
        sys.exit(1)

    # Walk up the stack to find the actual test file
    caller_frame = None
    for frame_info in inspect.stack():
        if frame_info.function.startswith("test_"):
            caller_frame = frame_info
            break
            
    if not caller_frame:
        # If we can't find a test frame, just log it as unknown or script entry
        file_name = "unknown"
        line_no = 0
        test_name = "unknown"
    else:
        file_name = caller_frame.filename
        line_no = caller_frame.lineno
        test_name = caller_frame.function

    # Extract all unique grammar rules hit in this query
    hit_rules = set()
    if isinstance(lark_tree, Tree):
        for node in lark_tree.iter_subtrees():
            if isinstance(node, Tree):
                hit_rules.add(node.data)

    cache_payload = {
        "file": file_name,
        "line": line_no,
        "test_name": test_name,
        "sql": raw_sql,
        "rules_hit": list(hit_rules),
        "session_id": os.environ.get('PYTEST_SESSION_ID', '')
    }
    
    # Write to log path (we already verified we can write to it)
    try:
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(cache_payload) + '\n')
    except OSError as e:
        sys.stderr.write(f"CRITICAL ERROR: Failed to write to coverage log path '{log_path}': {e}\n")
        sys.exit(1)
