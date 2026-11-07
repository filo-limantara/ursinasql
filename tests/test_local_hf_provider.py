"""
tests/test_local_hf_provider.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Test Suite 2: Local HuggingFace embedding provider (ModernBERT / BGE).
"""

import pytest
import torch
from unittest.mock import MagicMock, patch
from ursinas_core.embeddings.base import IEmbeddingProvider
from ursinas_core.embeddings.local_hf import LocalHFEmbeddingProvider


def test_hf_provider_protocol_compliance():
    """Verify that LocalHFEmbeddingProvider conforms to IEmbeddingProvider."""
    provider = LocalHFEmbeddingProvider(model_name="lightonai/modernbert-embed-large", vector_dim=1024)
    assert isinstance(provider, IEmbeddingProvider)
    assert provider.model_name == "lightonai/modernbert-embed-large"
    assert provider.vector_dim == 1024


def test_hf_provider_lazy_loading():
    """Verify that heavy model weights are NOT instantiated during __init__."""
    provider = LocalHFEmbeddingProvider(model_name="test-model", vector_dim=768)
    assert provider._model is None
    assert provider._tokenizer is None


def test_hf_provider_empty_input():
    """Verify that an empty list returns an empty (0, D) tensor without loading the model."""
    provider = LocalHFEmbeddingProvider(model_name="test-model", vector_dim=512)
    res = provider.embed_texts([])
    assert isinstance(res, torch.Tensor)
    assert res.shape == (0, 512)
    assert provider._model is None, "Empty batch should not trigger model loading"


def test_hf_provider_mocked_forward_and_pooling():
    """Test forward pass, mean pooling, and L2 normalization with mocked transformers."""
    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[101, 2054, 102], [101, 1037, 102]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1]]),
    }

    class MockOutput:
        last_hidden_state = torch.ones(2, 3, 64)
        pooler_output = None

    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.config.hidden_size = 64
    mock_model.return_value = MockOutput()

    with patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tokenizer), \
         patch("transformers.AutoModel.from_pretrained", return_value=mock_model):

        provider = LocalHFEmbeddingProvider(model_name="mocked/hf-model", vector_dim=64, device="cpu")
        embs = provider.embed_texts(["first query", "second query"])

        assert isinstance(embs, torch.Tensor)
        assert embs.shape == (2, 64)
        # Verify L2 normalization
        norms = torch.norm(embs, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)
        # Verify provider auto-detected config.hidden_size
        assert provider.vector_dim == 64
