# HMAC-SHA256: 0e7cbc8ede3df03f387eb4c9cc1619bf2e9ba6b25f93f227ff73541e7f4ab821
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    "\n    ursinas_core.retrieval.engine\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    High-level Hybrid Retrieval Engine for UrsinaSQL.\n    Bridges ModelRegistry, FastLexicalTokenizer, UserQueryAdapter, RetrievalGatingHead,\n    and URSIRAGv2 into a unified relational DataFrame search interface.\n    \n    Architecture:\n        df.search(query, user_state)\n             │\n             ├──> ModelRegistry.get().embed_query(query) -> q_raw\n             ├──> UserQueryAdapter(q_raw, u_curr)        -> q_adapted\n             ├──> RetrievalGatingHead(q_adapted, u_curr) -> alpha\n             └──> URSIRAGv2.search_sync(q_adapted, query, mode='hybrid', alpha=alpha)\n                     -> scores, matched_uuids\n                     -> Matched DataFrame rows with '_similarity_score'\n    "
    import os
    import uuid
    from dataclasses import dataclass, field
    from typing import Any, Dict, List, Optional, Tuple, Union
    import torch
    import torch.nn as nn
    from ..embeddings.registry import ModelRegistry
    from ..lexical.tokenizer import FastLexicalTokenizer
    from .adapter import UserQueryAdapter
    from .gating import RetrievalGatingHead
    try:
        from ursirag import URSIRAGv2
    except ImportError:
        URSIRAGv2 = None
    __all__ = ['HybridRetrievalEngine', 'RetrievalResult']

    @dataclass
    class RetrievalResult:
        """Encapsulates hybrid search results with autograd scores and metadata."""
        matched_uuids: List[uuid.UUID]
        scores: torch.Tensor
        alpha: float
        q_adapted: torch.Tensor
        mode: str
        matched_rows: List[Dict[str, Any]] = field(default_factory=list)

        def to_dataframe(self) -> Any:
            """Materializes matched rows and scores as a pandas DataFrame."""
            import pandas as pd
            if not self.matched_rows:
                return pd.DataFrame(columns=['uuid', '_similarity_score'])
            rows_with_scores = []
            for i, row in enumerate(self.matched_rows):
                r = dict(row)
                score_val = float(self.scores[i].item()) if i < len(self.scores) else 0.0
                r['_similarity_score'] = score_val
                rows_with_scores.append(r)
            df = pd.DataFrame(rows_with_scores)
            if '_similarity_score' in df.columns:
                df = df.sort_values(by='_similarity_score', ascending=False).reset_index(drop=True)
            return df

    class HybridRetrievalEngine(nn.Module):
        """Production retrieval engine orchestrating dual-space personalization and hybrid indexing."""

        def __init__(self, folder_path: str, model_name: Optional[str]=None, user_dim: Optional[int]=None, n_cores: int=2, n_cohorts: int=64, reshard_threshold: int=100000, rag_instance: Optional[Any]=None) -> None:
            """Initialize HybridRetrievalEngine.
    
            Args:
                folder_path: Storage directory for the underlying UrsiRAG database.
                model_name: Embedding model alias registered in ModelRegistry (e.g. 'mock', 'mbert').
                user_dim: Dimensionality of user state vectors. Defaults to model vector_dim.
                n_cores: Number of partition cores/shards in UrsiRAG.
                n_cohorts: Number of anonymous cohort prototypes for UserQueryAdapter.
                reshard_threshold: UrsiRAG partition resharding threshold.
                rag_instance: Optional pre-configured URSIRAGv2 instance.
            """
            super().__init__()
            self.folder_path = folder_path
            self.model_name = model_name
            self.provider = ModelRegistry.get(model_name)
            self.vector_dim = self.provider.vector_dim
            self.user_dim = user_dim if user_dim is not None else self.vector_dim
            self.tokenizer = FastLexicalTokenizer()
            self.adapter = UserQueryAdapter(query_dim=self.vector_dim, user_dim=self.user_dim, n_cohorts=n_cohorts, normalize_output=True)
            self.gating_head = RetrievalGatingHead(query_dim=self.vector_dim, user_dim=self.user_dim)
            if rag_instance is not None:
                self.rag = rag_instance
            else:
                if URSIRAGv2 is None:
                    raise RuntimeError('URSIRAGv2 package is required to initialize HybridRetrievalEngine.')
                self.rag = URSIRAGv2(folder_path=self.folder_path, n_cores=n_cores, reshard_threshold=reshard_threshold, input_dim=self.vector_dim, proj_dim=max(8, min(64, self.vector_dim // 4)))
            self._doc_registry: Dict[uuid.UUID, Dict[str, Any]] = {}

        def index_documents(self, records: Union[List[Dict[str, Any]], Any], text_col: str='text', id_col: Optional[str]='id') -> List[uuid.UUID]:
            """Index a collection of documents/rows into dense and BM25 partitions.
    
            Args:
                records: List of dictionaries or a pandas DataFrame.
                text_col: Name of column containing document text strings.
                id_col: Optional primary key column used to derive deterministic UUIDs.
    
            Returns:
                List of generated document UUIDs.
            """
            if hasattr(records, 'to_pandas'):
                records_pdf = records.to_pandas()
                rows = records_pdf.to_dict(orient='records')
            elif hasattr(records, 'to_dict'):
                rows = records.to_dict(orient='records')
            else:
                rows = list(records)
            if not rows:
                return []
            doc_uuids: List[uuid.UUID] = []
            texts: List[str] = []
            for i, row in enumerate(rows):
                if id_col and id_col in row and (row[id_col] is not None):
                    u = uuid.uuid5(uuid.NAMESPACE_DNS, f'{self.folder_path}:{row[id_col]}')
                else:
                    u = uuid.uuid4()
                doc_uuids.append(u)
                self._doc_registry[u] = row
                texts.append(str(row.get(text_col, '')))
            dense_vectors = self.provider.embed_texts(texts)
            if isinstance(dense_vectors, torch.Tensor):
                dense_tensor = dense_vectors.detach().cpu()
            else:
                dense_tensor = torch.tensor(dense_vectors, dtype=torch.float32)
            self.rag.insert_batch(doc_uuids, dense_tensor, texts=texts)
            return doc_uuids

        def search(self, query: str, user_state: Optional[torch.Tensor]=None, top_k: int=5, mode: str='hybrid', alpha: Optional[float]=None, as_dataframe: bool=False) -> Union[RetrievalResult, Any]:
            """Execute personalized hybrid search over indexed documents.
    
            Args:
                query: Natural language or keyword query string (e.g. 'error 404-X').
                user_state: Optional active customer state vector in R^(Du).
                top_k: Number of highest-scoring documents to retrieve.
                mode: Retrieval mode ('hybrid', 'dense', 'lexical').
                alpha: Optional static fusion weight in [0, 1]. If None, predicted by RetrievalGatingHead.
                as_dataframe: If True, returns a pandas DataFrame directly.
    
            Returns:
                RetrievalResult or pandas DataFrame.
            """
            q_raw = self.provider.embed_query(query)
            if not isinstance(q_raw, torch.Tensor):
                q_raw = torch.tensor(q_raw, dtype=torch.float32)
            q_adapted = self.adapter(q_raw, u_curr=user_state)
            if alpha is None and mode == 'hybrid':
                effective_alpha = self.gating_head(q_adapted, u=user_state, as_float=True)
            elif alpha is not None:
                effective_alpha = float(alpha)
            else:
                effective_alpha = 1.0 if mode == 'dense' else 0.0
            scores, matched_uuids = self.rag.search_sync(query_vec=q_adapted, query_text=query, top_k=top_k, mode=mode, alpha=effective_alpha)
            if scores is None or matched_uuids is None:
                res = RetrievalResult(matched_uuids=[], scores=torch.empty(0), alpha=effective_alpha, q_adapted=q_adapted, mode=mode, matched_rows=[])
                return res.to_dataframe() if as_dataframe else res
            matched_rows: List[Dict[str, Any]] = []
            for u in matched_uuids:
                if u in self._doc_registry:
                    matched_rows.append(self._doc_registry[u])
                else:
                    matched_rows.append({'uuid': str(u)})
            result = RetrievalResult(matched_uuids=matched_uuids, scores=scores, alpha=effective_alpha, q_adapted=q_adapted, mode=mode, matched_rows=matched_rows)
            return result.to_dataframe() if as_dataframe else result

    def attach_dataframe_search_method() -> None:
        """Binds .search() method decorated with @relational_tensor to DataFrame, BaseDF, and pandas."""
        from ..decorators import relational_tensor

        @relational_tensor
        def generic_search(df: Any, query: str, text_col: Optional[str]=None, id_col: Optional[str]=None, user_state: Optional[torch.Tensor]=None, top_k: int=5, mode: str='hybrid', alpha: Optional[float]=None, db_folder: Optional[str]=None, model_name: Optional[str]=None) -> Any:
            import tempfile
            cols = list(df.columns if hasattr(df, 'columns') else getattr(df, 'cols', []))
            if text_col is None:
                candidates = ['body', 'text', 'content', 'document', 'doc', 'description', 'title']
                for c in candidates:
                    if c in cols:
                        text_col = c
                        break
                if text_col is None and cols:
                    text_col = cols[0]
            if id_col is None:
                for c in ['id', 'doc_id', 'uuid', 'key', 'pk']:
                    if c in cols:
                        id_col = c
                        break
            target_folder = db_folder or tempfile.mkdtemp(prefix='ursinasql_rag_')
            engine = HybridRetrievalEngine(folder_path=target_folder, model_name=model_name)
            engine.index_documents(df, text_col=text_col, id_col=id_col)
            res_pdf = engine.search(query=query, user_state=user_state, top_k=top_k, mode=mode, alpha=alpha, as_dataframe=True)
            try:
                from ..registry import BackendRegistry
                DF_CLS = BackendRegistry.get_dataframe_class()
                if isinstance(df, DF_CLS) or getattr(df, 'ctx', None) is not None:
                    ctx = getattr(df, 'ctx', None)
                    if hasattr(DF_CLS, 'from_pandas'):
                        return DF_CLS.from_pandas(res_pdf, ctx=ctx)
                    import sys
                    mod_name = getattr(DF_CLS, '__module__', '').split('.')[0]
                    mod = sys.modules.get(mod_name)
                    if mod and hasattr(mod, 'from_pandas'):
                        return mod.from_pandas(res_pdf, ctx=ctx)
            except Exception:
                pass
            return res_pdf

        @relational_tensor
        def generic_head(df: Any, n: int=5) -> Any:
            try:
                res = df[:n]
                if hasattr(df, '_data_tensor') and hasattr(res, '_data_tensor') and res._data_tensor is not None:
                    res.shape = res._data_tensor.shape
                return res
            except Exception:
                return df

        @relational_tensor
        def generic_tail(df: Any, n: int=5) -> Any:
            try:
                res = df[-n:]
                if hasattr(df, '_data_tensor') and hasattr(res, '_data_tensor') and res._data_tensor is not None:
                    res.shape = res._data_tensor.shape
                return res
            except Exception:
                return df
        try:
            from ..registry import BackendRegistry
            DF_CLS = BackendRegistry.get_dataframe_class()
            if not hasattr(DF_CLS, "search"):
                DF_CLS.search = generic_search
            if not hasattr(DF_CLS, "head"):
                DF_CLS.head = generic_head
            if not hasattr(DF_CLS, "tail"):
                DF_CLS.tail = generic_tail
        except Exception:
            pass
        try:
            from ..df import BaseDF
            if not hasattr(BaseDF, "search"):
                BaseDF.search = generic_search
            if not hasattr(BaseDF, "head"):
                BaseDF.head = generic_head
            if not hasattr(BaseDF, "tail"):
                BaseDF.tail = generic_tail
        except Exception:
            pass
        try:
            import pandas as pd
            pd.DataFrame.search = generic_search
        except Exception:
            pass
finally:
    system.watchdog.stop()
    system.exit_sandbox()