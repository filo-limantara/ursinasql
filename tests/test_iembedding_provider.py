"""
tests/test_iembedding_provider.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Test Suite 1: Interface protocol compliance and MockDeterministicProvider.
"""

import pytest
import torch
from ursinas_core.embeddings.base import IEmbeddingProvider, MockDeterministicProvider


def test_protocol_runtime_checkable():
    """Verify that MockDeterministicProvider complies with the IEmbeddingProvider protocol."""
    provider = MockDeterministicProvider(model_name="test-mock", vector_dim=128)
    assert isinstance(provider, IEmbeddingProvider), "Provider must satisfy IEmbeddingProvider protocol"
    assert provider.model_name == "test-mock"
    assert provider.vector_dim == 128


def test_mock_embed_shape_and_dtype():
    """Verify output tensor shapes and float32 dtype."""
    dim = 256
    provider = MockDeterministicProvider(vector_dim=dim)

    texts = ["hello world", "test query", "404-X code"]
    t = provider.embed_texts(texts)

    assert isinstance(t, torch.Tensor)
    assert t.shape == (3, dim)
    assert t.dtype == torch.float32

    # Single query test
    q = provider.embed_query("single query")
    assert isinstance(q, torch.Tensor)
    assert q.shape == (dim,)
    assert q.dtype == torch.float32


def test_mock_l2_normalization():
    """Verify all emitted embeddings are unit L2 normalized (||v||_2 == 1.0)."""
    provider = MockDeterministicProvider(vector_dim=512)
    texts = ["apple", "banana", "TX-8900-REV2", "a long sentence describing an accidental damage policy"]

    t = provider.embed_texts(texts)
    norms = torch.norm(t, p=2, dim=1)

    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), "Vectors must be L2 normalized"


def test_mock_determinism():
    """Verify that identical input strings produce bitwise identical embeddings."""
    provider1 = MockDeterministicProvider(vector_dim=1024)
    provider2 = MockDeterministicProvider(vector_dim=1024)

    t1 = provider1.embed_texts(["deterministic input text", "query b"])
    t2 = provider2.embed_texts(["deterministic input text", "query b"])

    assert torch.equal(t1, t2), "Mock embeddings must be deterministically reproducible"


def test_mock_empty_list():
    """Verify empty input list returns empty (0, D) tensor."""
    provider = MockDeterministicProvider(vector_dim=64)
    t = provider.embed_texts([])
    assert t.shape == (0, 64)
