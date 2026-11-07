import sys, os, json, sqlglot
import pandas as pd
import torch
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, "../../../"))
if parent_dir not in sys.path: sys.path.insert(0, parent_dir)
from ursina_sql.ursinasqlv2 import UrsinaSQL, ppsqldfx
from ursina_sql.transpiler import SQLGlotPPTranspiler
import ursina_torch as pp

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
df_iris_input = pd.DataFrame(X_train, columns=["sl", "sw", "pl", "pw"])
df_iris_input['target'] = pd.Series(y_train)

# Mock tables matching the environment footprint
np.random.seed(42)
df_w = pd.DataFrame(np.random.randn(4, 7), columns=["wsl", "wsw", "wpl", "wpw", "w5", "w6", "w7"])
df_b = pd.DataFrame(np.random.randn(7), columns=["bias"])

ctx_dfs = {
    "df_iris": df_iris_input,
    "df_test": df_iris_input,
    "src": df_iris_input,
    "t": df_iris_input,
    "df_random_projection_w": df_w,
    "df_random_projection_b": df_b,
    "df_optimizable_w": pd.DataFrame(np.random.randn(7, 14)),
    "df_optimizable_b": pd.DataFrame(np.random.randn(14))
}

def evaluate_sql(sql_query, include_execution=True):
    try:
        ast = sqlglot.parse(sql_query, dialect=UrsinaSQL)[0]
        sql_regen = ast.sql(dialect=UrsinaSQL)
    except Exception as e:
        sql_regen = f"Parse Error: {str(e)}"
        
    try:
        transpiler = SQLGlotPPTranspiler({})
        pp_code = transpiler.generate(sql_query)
        with open("gen_pp.py", "w", encoding="utf-8") as f: f.write(pp_code)
    except Exception as e:
        pp_code = f"Transpile Error: {str(e)}"
        
    exec_shape = None
    pt_code = "# Execution safely skipped or bypassed natively."
    if include_execution:
        try:
            df_out, ps_ctx = ppsqldfx(sql_query, ctx_dfs)
            exec_shape = str(df_out.shape) if hasattr(df_out, "shape") else "Executed Successfully"
            
            try:
                import ursina_torch.ssa as ps
                if isinstance(df_out, pp.DataFrame) or hasattr(df_out, 'ctx'):
                    imap = {"df_iris": "x", "src": "x", "df_test": "x", "t": "x"}
                    pt_code = ps.pytorch_codegen(df_out, input_map=imap, uuid_varname=False)
                else:
                    pt_code = "# Execution returned non-dataframe natively."
            except Exception as e_pt:
                pt_code = f"# PyTorch Codegen Error: {str(e_pt)}"
                
        except Exception as e:
            exec_shape = f"Exec Error: {str(e)}"
            pt_code = f"# PyTorch Native Execution Error: {str(e)}"
            
    with open("gen_pytorch.py", "w", encoding="utf-8") as f: f.write(pt_code)
            
    return {"sql_regen": sql_regen, "ursina_torch_code": pp_code.strip(), "execution_shape": exec_shape}

def run():
    out = {}
    
    out["batch"] = evaluate_sql("SELECT * FROM df_iris BATCH SIZE 30")
    out["batch_where"] = evaluate_sql("SELECT * FROM df_iris BATCH SIZE 20 WHERE sl > 5")
    out["limit"] = evaluate_sql("SELECT * FROM df_iris LIMIT 10")
    out["top"] = evaluate_sql("SELECT TOP 10 * FROM df_iris")
    out["bottom"] = evaluate_sql("SELECT BOTTOM 7 * FROM df_iris")
    with open("expected.json", "w") as f: json.dump(out, f, indent=4)
        
if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run()