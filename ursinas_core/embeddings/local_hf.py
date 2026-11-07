# HMAC-SHA256: 832d34551c2e5051ccf12be15042d6b4f1111026fbff5bbc1aba36c276519f31
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.embeddings.local_hf\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Local HuggingFace model provider for ModernBERT and other open-source embedding models.\n    '
    import logging
    from typing import List, Optional
    import torch
    from .base import IEmbeddingProvider
    logger = logging.getLogger(__name__)
    __all__ = ['LocalHFEmbeddingProvider']

    class LocalHFEmbeddingProvider:
        """Local HuggingFace embedding provider supporting ModernBERT, BGE, and E5 models."""

        def __init__(self, model_name: str='lightonai/modernbert-embed-large', vector_dim: int=1024, device: Optional[str]=None, pooling: str='mean', normalize: bool=True, max_length: int=512):
            self._model_name = model_name
            self._vector_dim = vector_dim
            self._device = device
            self._pooling = pooling
            self._normalize = normalize
            self._max_length = max_length
            self._model = None
            self._tokenizer = None
            self._resolved_device = None

        @property
        def model_name(self) -> str:
            return self._model_name

        @property
        def vector_dim(self) -> int:
            return self._vector_dim

        def _ensure_loaded(self):
            """Lazily load weights into memory on first inference call."""
            if self._model is not None:
                return
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as e:
                raise ImportError("The 'transformers' package is required for LocalHFEmbeddingProvider. Install it with: pip install transformers") from e
            self._resolved_device = self._device or ('cuda' if torch.cuda.is_available() else 'cpu')
            logger.info("Loading LocalHFEmbeddingProvider '%s' on %s", self._model_name, self._resolved_device)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoModel.from_pretrained(self._model_name).to(self._resolved_device)
            self._model.eval()
            if hasattr(self._model.config, 'hidden_size'):
                self._vector_dim = self._model.config.hidden_size

        def embed_texts(self, texts: List[str]) -> torch.Tensor:
            """Embeds a list of texts into an (N, D) float32 tensor."""
            if not texts:
                return torch.empty(0, self._vector_dim, dtype=torch.float32)
            self._ensure_loaded()
            encoded = self._tokenizer(texts, padding=True, truncation=True, max_length=self._max_length, return_tensors='pt')
            if hasattr(encoded, 'to'):
                encoded = encoded.to(self._resolved_device)
            else:
                encoded = {k: v.to(self._resolved_device) if hasattr(v, 'to') else v for k, v in encoded.items()}
            with torch.no_grad():
                outputs = self._model(**encoded)
            if self._pooling == 'cls' or (hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None):
                embs = outputs.pooler_output if outputs.pooler_output is not None else outputs.last_hidden_state[:, 0]
            else:
                token_embs = outputs.last_hidden_state
                mask = encoded['attention_mask'].unsqueeze(-1).float()
                embs = (token_embs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-09)
            if self._normalize:
                embs = torch.nn.functional.normalize(embs, p=2, dim=1)
            return embs.cpu()

        def embed_query(self, query: str) -> torch.Tensor:
            """Embeds a single query string into a (D,) float32 tensor."""
            return self.embed_texts([query])[0]
finally:
    system.watchdog.stop()
    system.exit_sandbox()