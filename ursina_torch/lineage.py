# HMAC-SHA256: ca21eff0e9bb24543ac57e73a94c368e7708d0dd0563418c07f780df3a5045d2
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy

class SolidthonLoopLimitExceeded(Exception):
    pass
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:
    import torch
    from typing import List, Dict, Any

    class UnionFindResolver:

        def __init__(self):
            self.parent = {}

        def find(self, i):
            if self.parent.setdefault(i, i) == i:
                return i
            self.parent[i] = self.find(self.parent[i])
            return self.parent[i]

        def union(self, i, j):
            root_i = self.find(i)
            root_j = self.find(j)
            if root_i != root_j:
                self.parent[root_i] = root_j

    class TensorExecutionPlanner:

        @classmethod
        def register_master_sync(cls, ctx, cues: List[Dict[str, Any]], exec_locals: dict, result_var_name: str=None):
            """
            Executes before PyTorch training starts.
            Reconciles the source_id UUIDs and merges string dictionaries 
            using UnionFind Resolver.
            """
            resolver = UnionFindResolver()

            def get_df(name):
                df = exec_locals.get(name)
                if df is None and 'get_table' in exec_locals:
                    try:
                        df = exec_locals['get_table'](name)
                    except Exception:
                        pass
                return df
            for cue in cues:
                parent_dfs = []
                for p in cue['parents']:
                    df = get_df(p['table'])
                    if df:
                        parent_dfs.append((df, p['column']))
                if not parent_dfs:
                    continue
                canon_df, canon_col = parent_dfs[0]
                if canon_col not in canon_df.cols:
                    continue
                canon_source_id = canon_df.metadata.get('source_ids', {}).get(canon_col)
                if not canon_source_id:
                    canon_source_id = canon_df.ctx.new_uuid()
                    canon_df.metadata.setdefault('source_ids', {})[canon_col] = canon_source_id
                unified_dict = []
                for df, col in parent_dfs:
                    other_dict = df.metadata.get('string_mappings', {}).get(col, [])
                    for val in other_dict:
                        if val not in unified_dict:
                            unified_dict.append(val)
                unified_dict = sorted(list(set(unified_dict)))
                for df, col in parent_dfs:
                    df.metadata.setdefault('source_ids', {})[col] = canon_source_id
                    if unified_dict and hasattr(df, 'sync_source_id'):
                        df.sync_source_id(col, canon_source_id, unified_dict)
                if result_var_name:
                    result_df = exec_locals.get(result_var_name)
                    if result_df is not None:
                        master_col = cue['master']
                        result_df.metadata.setdefault('source_ids', {})[master_col] = canon_source_id
                        if unified_dict and hasattr(result_df, 'sync_source_id'):
                            result_df.sync_source_id(master_col, canon_source_id, unified_dict)
finally:
    system.watchdog.stop()
    system.exit_sandbox()