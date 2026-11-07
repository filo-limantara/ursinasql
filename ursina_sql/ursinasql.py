import ursina_torch as pp
from ursinasql_executor import URSINASQLContext, URSINASQLConnection
import ursina_torch.ssa as ps
import pandas as pd
import torch
from typing import Dict, Any, Union

# def execute(sql: str, data: Dict[str, pp.DataFrame], verbose: bool = False):
# def execute(sql: str, data: Dict[str, Union[pd.DataFrame, pp.DataFrame, torch.nn.Module]], verbose: bool = False, debug: bool = False):
#     ps.patch_torch_ops() # Ensure compatibility patches are applied
#     # Map debug=True to verbose=True for executor
#     should_be_verbose = verbose or debug
#     execution_ctx = executor.SQLExecutor(data, verbose=should_be_verbose)
#     result = execution_ctx.execute(sql, data)
#     return result

__URSINASQL_MEMDB__ = URSINASQLContext()

def connect()->URSINASQLConnection: return __URSINASQL_MEMDB__.connect()

def ppsqldfx(
        query:str, 
        dfs:Dict[str, Union[pd.DataFrame, pp.DataFrame, torch.nn.Module]]={}, 
        fx:Dict[str, Any]={}, 
        con:URSINASQLConnection=None,
        verbose:bool=False,
        debug:bool=False
    ) -> pp.DataFrame:

    """
    Queries multiple Pytorch-Pandas DataFrames or torch.nn.Modules using SQL with URSINASQL.

    Parameters:
        query (str): The SQL query to execute.
        dfs (dict): A dictionary where keys are table names and values are nn.Module or Pandas or Pytorch-Pandas DataFrames.
        fx (function): Custom functions to execute.
        con (URSINASQLConnection): An optional URSINASQLConnection object to use for the query.
        verbose (bool): Whether to print verbose output.
        debug (bool): Whether to run in debug mode.
    Returns:
        pp.DataFrame: A ursina_torch DataFrame with the query results.
    """

    ps.patch_torch_ops() # Ensure compatibility patches are applied
    close_connection = False
    if con is None:
        close_connection = True
        # Create an in-memory URSINASQL connection
        con = connect()

        # Disable the progress bar
        # con.execute("PRAGMA disable_progress_bar")

        # Register each DataFrame as a virtual table in URSINASQL
        for table_name, df in dfs.items():
            con.register(table_name, df)

        ## The function has no parameters and returns a VARCHAR from fx
        # con.create_function("random_name", generate_random_name, [], VARCHAR, side_effects=True)

    # Execute the SQL query and fetch the result as a DataFrame
    result_context = con.execute(query)
    result = result_context.fetchdf() # fetch output as a pp.DataFrame

    # Close the connection if it was created by us
    if(close_connection): con.close()

    return result, result_context

def execute(query: str, dfs: Dict[str, Any] = {}, **kwargs) -> URSINASQLContext:
    """Legacy wrapper that returns only the context (used by some iris v2.x tests)."""
    _, ctx = ppsqldfx(query, dfs=dfs, **kwargs)
    return ctx