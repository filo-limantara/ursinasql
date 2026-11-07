# HMAC-SHA256: 7acde00430a2abf4ef72359909c51e3703eedead235d94aebee317251f3ef5d3
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.embeddings.remote_http\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Remote HTTP embedding provider for TEI, vLLM, and OpenAI-compatible microservices.\n    '
    import json
    import logging
    import os
    import re
    import time
    import urllib.error
    import urllib.request
    from typing import List, Optional
    import torch
    from .base import IEmbeddingProvider
    logger = logging.getLogger(__name__)
    __all__ = ['RemoteHTTPEmbeddingProvider', 'expand_env_vars']

    def expand_env_vars(val: str) -> str:
        """Expands ${ENV_VAR} or $ENV_VAR inside string values safely."""
        if not val:
            return ''
        pattern = re.compile('\\$\\{([^}]+)\\}|\\$([A-Za-z0-9_]+)')

        def repl(m):
            var = m.group(1) or m.group(2)
            return os.environ.get(var, '')
        return pattern.sub(repl, val)

    class RemoteHTTPEmbeddingProvider:
        """Connects to remote embedding endpoints (TEI, vLLM, or OpenAI-compatible)."""

        def __init__(self, endpoint: str, model_name: str='remote-model', vector_dim: int=1024, api_key: Optional[str]=None, timeout: float=5.0, max_retries: int=3, batch_size: int=64, normalize: bool=True):
            self._endpoint = expand_env_vars(endpoint)
            self._model_name = model_name
            self._vector_dim = vector_dim
            self._api_key = expand_env_vars(api_key) if api_key else None
            self._timeout = timeout
            self._max_retries = max_retries
            self._batch_size = batch_size
            self._normalize = normalize

        @property
        def model_name(self) -> str:
            return self._model_name

        @property
        def vector_dim(self) -> int:
            return self._vector_dim

        def _call_http(self, batch_texts: List[str]) -> List[List[float]]:
            headers = {'Content-Type': 'application/json'}
            if self._api_key:
                headers['Authorization'] = f'Bearer {self._api_key}'
            payload = json.dumps({'inputs': batch_texts, 'model': self._model_name}).encode('utf-8')
            req = urllib.request.Request(self._endpoint, data=payload, headers=headers, method='POST')
            last_err = None
            for attempt in range(self._max_retries):
                try:
                    with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                        data = json.loads(resp.read().decode('utf-8'))
                        if isinstance(data, list):
                            return data
                        if isinstance(data, dict):
                            if 'data' in data and isinstance(data['data'], list):
                                return [item['embedding'] for item in data['data']]
                            if 'embeddings' in data and isinstance(data['embeddings'], list):
                                return data['embeddings']
                        raise ValueError(f'Unrecognized embedding response format: {type(data)}')
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                    last_err = e
                    status = getattr(e, 'code', None)
                    if status in (429, 500, 502, 503, 504) and attempt < self._max_retries - 1:
                        time.sleep(0.05 * 2 ** attempt)
                        continue
                    break
            raise RuntimeError(f'Remote embedding request to {self._endpoint} failed after {self._max_retries} attempts: {last_err}') from last_err

        def embed_texts(self, texts: List[str]) -> torch.Tensor:
            """Batch-embeds texts via remote HTTP endpoint."""
            if not texts:
                return torch.empty(0, self._vector_dim, dtype=torch.float32)
            all_embs: List[List[float]] = []
            for i in range(0, len(texts), self._batch_size):
                chunk = texts[i:i + self._batch_size]
                chunk_embs = self._call_http(chunk)
                all_embs.extend(chunk_embs)
            t = torch.tensor(all_embs, dtype=torch.float32)
            if self._normalize:
                t = torch.nn.functional.normalize(t, p=2, dim=1)
            return t

        def embed_query(self, query: str) -> torch.Tensor:
            """Embeds a single query string via remote HTTP endpoint."""
            return self.embed_texts([query])[0]
finally:
    system.watchdog.stop()
    system.exit_sandbox()