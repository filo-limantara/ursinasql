"""
tests/test_remote_http_provider.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Test Suite 3: Remote HTTP embedding provider (TEI / vLLM / OpenAI endpoints).
"""

import io
import json
import os
import urllib.error
from unittest.mock import MagicMock, patch
import pytest
import torch

from ursinas_core.embeddings.base import IEmbeddingProvider
from ursinas_core.embeddings.remote_http import (
    RemoteHTTPEmbeddingProvider,
    expand_env_vars,
)


def test_env_var_expansion():
    """Verify that ${VAR} and $VAR are expanded cleanly."""
    os.environ["TEST_ENDPOINT"] = "http://my-service.internal"
    os.environ["TEST_SECRET_KEY"] = "sk-12345678"

    expanded_url = expand_env_vars("${TEST_ENDPOINT}/v1")
    expanded_key = expand_env_vars("${TEST_SECRET_KEY}")

    assert expanded_url == "http://my-service.internal/v1"
    assert expanded_key == "sk-12345678"


def test_remote_provider_protocol_compliance():
    """Verify that RemoteHTTPEmbeddingProvider conforms to IEmbeddingProvider."""
    provider = RemoteHTTPEmbeddingProvider(
        endpoint="http://localhost:8080/v1/embeddings",
        model_name="tei-modernbert",
        vector_dim=1024,
    )
    assert isinstance(provider, IEmbeddingProvider)
    assert provider.model_name == "tei-modernbert"
    assert provider.vector_dim == 1024


def test_remote_provider_tei_response_format():
    """Verify parsing of Text-Embeddings-Inference (TEI) raw list response format."""
    mock_vectors = [[0.1 * i for i in range(128)], [0.2 * i for i in range(128)]]
    mock_resp_data = json.dumps(mock_vectors).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_resp_data
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        provider = RemoteHTTPEmbeddingProvider(
            endpoint="http://mock-tei:8080/embed",
            model_name="tei-model",
            vector_dim=128,
        )
        res = provider.embed_texts(["doc1", "doc2"])

        assert res.shape == (2, 128)
        # Verify normalization
        norms = torch.norm(res, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)


def test_remote_provider_openai_response_format():
    """Verify parsing of OpenAI-compatible dict response format."""
    mock_vectors = [
        {"embedding": [0.5] * 64},
        {"embedding": [0.25] * 64},
    ]
    mock_resp_data = json.dumps({"data": mock_vectors}).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = mock_resp_data
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp):
        provider = RemoteHTTPEmbeddingProvider(
            endpoint="http://mock-openai:8080/v1/embeddings",
            model_name="text-embedding-3",
            vector_dim=64,
        )
        res = provider.embed_texts(["doc1", "doc2"])

        assert res.shape == (2, 64)
        norms = torch.norm(res, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)


def test_remote_provider_batch_chunking():
    """Verify that large text lists are split into configured batch sizes."""
    call_count = 0

    def mock_urlopen(req, timeout):
        nonlocal call_count
        call_count += 1
        payload = json.loads(req.data.decode("utf-8"))
        # Return dummy embeddings matching input length
        batch_len = len(payload["inputs"])
        resp_data = json.dumps([[1.0] * 32 for _ in range(batch_len)]).encode("utf-8")
        resp = MagicMock()
        resp.read.return_value = resp_data
        resp.__enter__.return_value = resp
        return resp

    with patch("urllib.request.urlopen", side_effect=mock_urlopen):
        # 5 items with batch_size=2 should produce 3 HTTP requests (2 + 2 + 1)
        provider = RemoteHTTPEmbeddingProvider(
            endpoint="http://mock-tei:8080/embed",
            vector_dim=32,
            batch_size=2,
        )
        res = provider.embed_texts(["a", "b", "c", "d", "e"])

        assert res.shape == (5, 32)
        assert call_count == 3, f"Expected 3 batches, got {call_count}"


def test_remote_provider_retry_on_429():
    """Verify automatic retry when encountering a transient 429 Rate Limit error."""
    attempts = 0

    def mock_urlopen(req, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Simulate 429
            err = urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"Rate limit"))
            raise err
        # Second attempt succeeds
        resp_data = json.dumps([[0.5] * 16]).encode("utf-8")
        resp = MagicMock()
        resp.read.return_value = resp_data
        resp.__enter__.return_value = resp
        return resp

    with patch("urllib.request.urlopen", side_effect=mock_urlopen), patch("time.sleep"):
        provider = RemoteHTTPEmbeddingProvider(
            endpoint="http://mock-api:8080/embed",
            vector_dim=16,
            max_retries=3,
        )
        res = provider.embed_texts(["retry query"])

        assert res.shape == (1, 16)
        assert attempts == 2, "Should have retried once after 429"
