# HMAC-SHA256: f87c15f6ad81ab86d267eb05205363daf713c32898d4eebc98b9086d73f60cfc
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.embeddings.base\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Base protocol and mock implementations for embedding providers.\n    '
    import typing
    from typing import List, Protocol, runtime_checkable
    import torch
    from ..lexical.tokenizer import hash_token
    __all__ = ['IEmbeddingProvider', 'MockDeterministicProvider']

    @runtime_checkable
    class IEmbeddingProvider(Protocol):
        """Protocol defining the embedding provider contract."""

        @property
        def model_name(self) -> str:
            """Name or alias of the model."""
            ...

        @property
        def vector_dim(self) -> int:
            """Dimensionality of emitted embedding vectors."""
            ...

        def embed_texts(self, texts: List[str]) -> torch.Tensor:
            """Computes embeddings for a list of strings.
    
            Returns:
                torch.Tensor of shape (N, vector_dim) with dtype float32, L2-normalized.
            """
            ...

        def embed_query(self, query: str) -> torch.Tensor:
            """Computes embedding for a single query string.
    
            Returns:
                torch.Tensor of shape (vector_dim,) with dtype float32, L2-normalized.
            """
            ...

    class MockDeterministicProvider:
        """Zero-GPU, zero-network deterministic embedding provider for offline CI testing.
    
        Uses xxHash/blake2b to seed pseudo-random vectors that are deterministically
        reproducible from string content and L2-normalized.
        """

        def __init__(self, model_name: str='mock-embed', vector_dim: int=1024):
            self._model_name = model_name
            self._vector_dim = vector_dim

        @property
        def model_name(self) -> str:
            return self._model_name

        @property
        def vector_dim(self) -> int:
            return self._vector_dim

        def embed_texts(self, texts: List[str]) -> torch.Tensor:
            if not texts:
                return torch.empty(0, self._vector_dim, dtype=torch.float32)
            embs = []
            for text in texts:
                seed = hash_token(text) & 4294967295
                g = torch.Generator().manual_seed(seed)
                v = torch.randn(self._vector_dim, generator=g, dtype=torch.float32)
                v = torch.nn.functional.normalize(v, p=2, dim=0)
                embs.append(v)
            return torch.stack(embs, dim=0)

        def embed_query(self, query: str) -> torch.Tensor:
            res = self.embed_texts([query])
            return res[0]
finally:
    system.watchdog.stop()
    system.exit_sandbox()