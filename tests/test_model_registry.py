"""
tests/test_model_registry.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Test Suite 4: ModelRegistry CRUD operations, alias resolution, and YAML configuration.
"""

import os
import tempfile
import pytest
import torch

from ursinas_core.embeddings.base import MockDeterministicProvider
from ursinas_core.embeddings.registry import ModelRegistry
from ursinas_core.embeddings.remote_http import RemoteHTTPEmbeddingProvider
from ursina_sql.embeddings import get_backend_name, compute_similarity


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure clean registry state before and after each test."""
    ModelRegistry.clear()
    yield
    ModelRegistry.clear()


def test_registry_create_and_read():
    """Test INSERT (register) and READ (get) operations."""
    provider = MockDeterministicProvider(model_name="mock-64", vector_dim=64)
    ModelRegistry.register("fast-mock", provider)

    retrieved = ModelRegistry.get("fast-mock")
    assert retrieved is provider
    assert retrieved.vector_dim == 64

    # Case-insensitive resolution
    assert ModelRegistry.get("FAST-MOCK") is provider


def test_registry_default_selection():
    """Test setting and getting the default model."""
    provider_a = MockDeterministicProvider(model_name="model-a", vector_dim=32)
    provider_b = MockDeterministicProvider(model_name="model-b", vector_dim=64)

    ModelRegistry.register("model-a", provider_a, is_default=True)
    ModelRegistry.register("model-b", provider_b)

    assert ModelRegistry.get_default_name() == "model-a"
    assert ModelRegistry.get() is provider_a

    # Update default
    ModelRegistry.set_default("model-b")
    assert ModelRegistry.get_default_name() == "model-b"
    assert ModelRegistry.get() is provider_b


def test_registry_update_operation():
    """Test UPDATE operation on an existing alias."""
    provider_v1 = MockDeterministicProvider(model_name="v1", vector_dim=100)
    provider_v2 = MockDeterministicProvider(model_name="v2", vector_dim=200)

    ModelRegistry.register("service-model", provider_v1)
    assert ModelRegistry.get("service-model").vector_dim == 100

    # Update alias to v2
    ModelRegistry.update("service-model", provider_v2)
    assert ModelRegistry.get("service-model").vector_dim == 200


def test_registry_delete_operation():
    """Test DELETE (unregister) operation."""
    provider = MockDeterministicProvider(model_name="temp", vector_dim=16)
    ModelRegistry.register("temp-model", provider)

    assert "temp-model" in ModelRegistry.list_models()
    removed = ModelRegistry.unregister("temp-model")
    assert removed is True
    assert "temp-model" not in ModelRegistry.list_models()

    with pytest.raises(KeyError):
        ModelRegistry.get("temp-model")


def test_registry_yaml_config_loading():
    """Test loading configuration declaratively from an llm_config.yml file."""
    os.environ["UNIT_TEST_API_KEY"] = "secret-token-xyz"

    yaml_content = """
default_model: "test-alias"

models:
  test-alias:
    type: "mock"
    vector_dim: 128

  test-remote:
    type: "remote"
    endpoint: "http://remote-svc:8000/embed"
    api_key: "${UNIT_TEST_API_KEY}"
    vector_dim: 256
"""

    with tempfile.NamedTemporaryFile("w", suffix=".yml", delete=False, encoding="utf-8") as f:
        f.write(yaml_content)
        temp_path = f.name

    try:
        ModelRegistry.load_config(temp_path)

        assert ModelRegistry.get_default_name() == "test-alias"
        alias_provider = ModelRegistry.get("test-alias")
        assert alias_provider.vector_dim == 128

        remote_provider = ModelRegistry.get("test-remote")
        assert isinstance(remote_provider, RemoteHTTPEmbeddingProvider)
        assert remote_provider.vector_dim == 256
        assert remote_provider._api_key == "secret-token-xyz"
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def test_integration_with_ursina_sql_embeddings():
    """Verify that ursina_sql/embeddings.py seamlessly delegates to ModelRegistry."""
    mock_provider = MockDeterministicProvider(model_name="sql-mock", vector_dim=64)
    ModelRegistry.register("sql-mock", mock_provider, is_default=True)

    assert get_backend_name() == "sql-mock"

    col_data = torch.tensor([1.0, 2.0, 3.0])
    scores = compute_similarity(col_data, "target search phrase")

    assert isinstance(scores, torch.Tensor)
    assert scores.shape == (3, 1)
    # Cosine similarities mapped to [0, 1]
    assert (scores >= 0.0).all() and (scores <= 1.0).all()
