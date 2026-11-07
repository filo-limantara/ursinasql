"""
test_dump_transpilation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~
Demonstrates the transparent SQL → Ursinas Torch SSA → PyTorch nn.Module
transpilation pipeline.

Given any UrsinaSQL query, this test:
  1. Generates the intermediate Ursinas Torch SSA code (the transpiler output)
  2. Executes the SSA code to build the symbolic IR graph
  3. Generates the final PyTorch nn.Module source from the graph
  4. Dumps both representations to separate files for inspection

Usage:
    python tests/v2/compiler/test_dump_transpilation.py
"""

import os
import sys
import pathlib
import traceback

# ── Environment Setup ──────────────────────────────────────────────────
os.environ['SOLIDTHON_STRICT'] = '0'

# Ensure the project root is on the path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

# ── Imports ────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
from ursina_sql.transpiler import SQLGlotPPTranspiler
from ursina_sql.executor import URSINASQLWrapper
import ursina_torch.ssa as ps


# ── Output Configuration ──────────────────────────────────────────────
OUTPUT_DIR = pathlib.Path(__file__).resolve().parent / "transpilation_output"
OUTPUT_DIR.mkdir(exist_ok=True)


def dump_transpilation(
    sql_query: str,
    param_dict: dict,
    test_name: str = "default",
    classtype: str = "classifier",
) -> dict:
    """
    Transparent SQL → Code dump utility.

    Takes a SQL query and data context, then:
      1. Transpiles SQL → Ursinas Torch SSA (intermediate Python script)
      2. Executes the SSA script to build the IR graph
      3. Generates the PyTorch nn.Module source code
      4. Writes both to files

    Returns:
        dict with keys:
            'ssa_code': str — the intermediate SSA Python code
            'pytorch_code': str — the final nn.Module source code
            'ssa_path': Path — file path of dumped SSA code
            'pytorch_path': Path — file path of dumped PyTorch code
            'ops_log_keys': list — the IR node IDs in the graph
            'error': str | None — any error encountered
    """
    result = {
        'ssa_code': None,
        'pytorch_code': None,
        'ssa_path': None,
        'pytorch_path': None,
        'ops_log_keys': [],
        'error': None,
    }

    ssa_path = OUTPUT_DIR / f"{test_name}_ssa.py"
    pytorch_path = OUTPUT_DIR / f"{test_name}_pytorch.py"

    try:
        # ── Step 1: SQL → SSA Transpilation ────────────────────────
        ps.patch_torch_ops()
        transpiler = SQLGlotPPTranspiler(param_dict)
        ssa_code = transpiler.generate(sql_query)
        result['ssa_code'] = ssa_code

        # Write SSA code
        ssa_path.write_text(ssa_code, encoding='utf-8')
        result['ssa_path'] = ssa_path
        print(f"[OK] SSA code written to: {ssa_path}")

        # ── Step 2: Execute SSA to build IR graph ──────────────────
        exec_globals = {'UrSqlWrapper': URSINASQLWrapper}
        exec(ssa_code, exec_globals)

        if 'execute_script' not in exec_globals:
            result['error'] = "No execute_script function in generated SSA code"
            return result

        try:
            result_locals = exec_globals['execute_script'](param_dict)
            result_var = result_locals.get('__result_var_name__', 'forward')
            forward_node = result_locals.get(result_var)
        except Exception as exec_err:
            print(f"[!] Execution error (likely during training): {exec_err}")
            # Try to recover graph from param_dict
            ctx = None
            for v in param_dict.values():
                if hasattr(v, 'ctx'):
                    ctx = v.ctx
                    break
            if ctx and ctx.ops_log:
                print(f"[*] Recovered IR graph with {len(ctx.ops_log)} nodes despite error.")
                last_id = list(ctx.ops_log.keys())[-1]
                class DummyNode: pass
                forward_node = DummyNode()
                forward_node.ctx = ctx
                forward_node.id = last_id
                result['error'] = f"Execution error (ignored for dump): {exec_err}"
            else:
                raise exec_err

        if forward_node is None:
            result['error'] = f"Result variable '{result_var}' not found in locals"
            return result

        if not hasattr(forward_node, 'ctx'):
            result['error'] = f"Result is not a DataFrame node (type={type(forward_node).__name__})"
            return result

        result['ops_log_keys'] = list(forward_node.ctx.ops_log.keys())
        print(f"[OK] IR graph built: {len(result['ops_log_keys'])} nodes")

        # ── Step 3: IR graph → PyTorch nn.Module code ──────────────
        pytorch_code = ps.pytorch_codegen(
            forward_node,
            class_name='GeneratedModel',
            classtype=classtype,
        )
        result['pytorch_code'] = pytorch_code

        # Write PyTorch code
        pytorch_path.write_text(pytorch_code, encoding='utf-8')
        result['pytorch_path'] = pytorch_path
        print(f"[OK] PyTorch code written to: {pytorch_path}")

    except Exception as e:
        result['error'] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    return result


def print_separator(title: str):
    """Print a visual separator for test output."""
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {title}")
    print(f"{'=' * width}")


# ── Test Cases ─────────────────────────────────────────────────────────

def test_simple_linear_classifier():
    """
    Test: Simple linear classifier with matmul + bias + cross_entropy loss.
    SQL:  SELECT matmul(features, p.w) + b AS logits FROM df_iris
    """
    print_separator("Test 1: Simple Linear Classifier")

    sql_query = """
    config { model_mode = 'train' }
    with parameters p as ( Optimized Tensor(4, 3) w, Optimized Tensor(3) b ),
    forward as ( select matmul(features, p.w) + b as logits from df_iris )
    select * from optimized forward ( loss = cross_entropy(forward.logits, df_iris.target) )
    """

    df_iris = pd.DataFrame()
    df_iris['features'] = list(np.random.randn(50, 4))
    df_iris['target'] = np.random.randint(0, 3, size=50)

    result = dump_transpilation(
        sql_query=sql_query,
        param_dict={'df_iris': df_iris},
        test_name="simple_linear_classifier",
        classtype="classifier",
    )

    # ── Print Summary ──────────────────────────────────────────────
    if result['error']:
        print(f"\n[!] Error: {result['error']}")
    else:
        print(f"\n[OK] All steps completed successfully!")

    print(f"\n--- IR Graph Nodes ({len(result['ops_log_keys'])}) ---")
    for key in result['ops_log_keys']:
        print(f"  • {key}")

    if result['pytorch_code']:
        print(f"\n--- Generated PyTorch Code ---")
        print(result['pytorch_code'])
        print(f"--- End PyTorch Code ---")

    return result


def test_select_star():
    """
    Test: Simple SELECT * passthrough (no parameters, no training).
    SQL:  SELECT * FROM df_data
    """
    print_separator("Test 2: Simple SELECT *")

    sql_query = "SELECT * FROM df_data"

    df_data = pd.DataFrame({
        'col_a': np.random.randn(20),
        'col_b': np.random.randn(20),
        'col_c': np.random.randn(20),
    })

    result = dump_transpilation(
        sql_query=sql_query,
        param_dict={'df_data': df_data},
        test_name="select_star",
        classtype="regressor",
    )

    if result['error']:
        print(f"\n[!] Error: {result['error']}")
    else:
        print(f"\n[OK] All steps completed successfully!")
        print(f"  IR Nodes: {result['ops_log_keys']}")

    if result['pytorch_code']:
        print(f"\n--- Generated PyTorch Code ---")
        print(result['pytorch_code'])
        print(f"--- End PyTorch Code ---")

    return result


def test_select_with_column_projection():
    """
    Test: SELECT with column projection and alias.
    SQL:  SELECT col_a AS alpha, col_b AS beta FROM df_data
    """
    print_separator("Test 3: Column Projection with Aliases")

    sql_query = """
    SELECT col_a AS alpha, col_b AS beta FROM df_data
    """

    df_data = pd.DataFrame({
        'col_a': np.random.randn(20),
        'col_b': np.random.randn(20),
        'col_c': np.random.randn(20),
    })

    result = dump_transpilation(
        sql_query=sql_query,
        param_dict={'df_data': df_data},
        test_name="column_projection",
        classtype="regressor",
    )

    if result['error']:
        print(f"\n[!] Error: {result['error']}")
    else:
        print(f"\n[OK] All steps completed successfully!")
        print(f"  IR Nodes: {result['ops_log_keys']}")

    if result['pytorch_code']:
        print(f"\n--- Generated PyTorch Code ---")
        print(result['pytorch_code'])
        print(f"--- End PyTorch Code ---")

    return result


# ── Main ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print(f"UrsinaSQL Transpilation Dump Test")
    print(f"Output directory: {OUTPUT_DIR}")

    results = {}
    results['test_1'] = test_simple_linear_classifier()
    results['test_2'] = test_select_star()
    results['test_3'] = test_select_with_column_projection()

    print_separator("Test 4: Hyperbolic Minimize")
    sql_query_4 = """
    config { 
        model_mode = 'train',
        optimizer = 'adam',
        lr = 0.5,
        epochs = 500,
        use_fabric = False
    }
    with parameters p as ( Optimized Tensor(1, 16) x ),
    forward as ( select p.x as x from DummyTable )
    select * from optimized forward ( loss = mean(forward.x * forward.x) )
    """
    results['test_4'] = dump_transpilation(
        sql_query=sql_query_4,
        param_dict={'DummyTable': pd.DataFrame({"dummy": [1]})},
        test_name="hyperbolic_minimize",
        classtype="regressor",
    )

    # ── Final Summary ──────────────────────────────────────────────
    print_separator("Summary")
    for name, res in results.items():
        status = "PASS" if res['error'] is None else f"FAIL: {res['error']}"
        print(f"  {name}: {status}")

    # List generated files
    print(f"\nGenerated files:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        print(f"  {f.name} ({f.stat().st_size} bytes)")
