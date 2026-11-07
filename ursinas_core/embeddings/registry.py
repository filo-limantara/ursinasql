# HMAC-SHA256: 9cfe4c2f7aef1cf01f626b1bfb8c2a2da2c55c0373a8db7924c2eabb1f27fe45
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.embeddings.registry\n    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n    Central thread-safe ModelRegistry managing active models, aliases, and llm_config.yml.\n    '
    import logging
    import os
    from typing import Dict, List, Optional
    import yaml
    from .base import IEmbeddingProvider, MockDeterministicProvider
    from .local_hf import LocalHFEmbeddingProvider
    from .remote_http import RemoteHTTPEmbeddingProvider, expand_env_vars
    logger = logging.getLogger(__name__)
    __all__ = ['ModelRegistry']

    class ModelRegistry:
        """Singleton registry managing active embedding models and aliases."""
        _providers: Dict[str, IEmbeddingProvider] = {}
        _default_model: str = 'mbert'
        _initialized: bool = False

        @classmethod
        def _bootstrap_defaults(cls) -> None:
            """Initializes built-in default aliases if not yet initialized."""
            if cls._initialized:
                return
            cls._initialized = True
            cls._providers['mock'] = MockDeterministicProvider(model_name='mock', vector_dim=1024)
            cls._providers['mbert'] = LocalHFEmbeddingProvider(model_name='lightonai/modernbert-embed-large', vector_dim=1024)
            cls._default_model = 'mbert'
            config_path = os.getenv('URSINASQL_LLM_CONFIG', 'llm_config.yml')
            if os.path.exists(config_path):
                try:
                    import io
                    with io.open(config_path, 'r', encoding='utf-8') as f:
                        cfg = yaml.safe_load(f)
                    if cfg and isinstance(cfg, dict):
                        if 'default_model' in cfg:
                            cls._default_model = str(cfg['default_model']).lower()
                        for alias, mcfg in cfg.get('models', {}).items():
                            m_type = mcfg.get('type', 'local').lower()
                            v_dim = int(mcfg.get('vector_dim', 1024))
                            if m_type == 'mock':
                                cls._providers[alias.lower()] = MockDeterministicProvider(alias, v_dim)
                            elif m_type == 'remote':
                                cls._providers[alias.lower()] = RemoteHTTPEmbeddingProvider(endpoint=mcfg.get('endpoint', ''), model_name=mcfg.get('model_name', alias), vector_dim=v_dim, api_key=mcfg.get('api_key'), timeout=float(mcfg.get('timeout', 5.0)), max_retries=int(mcfg.get('max_retries', 3)), batch_size=int(mcfg.get('batch_size', 64)))
                            else:
                                cls._providers[alias.lower()] = LocalHFEmbeddingProvider(model_name=mcfg.get('model_name', 'lightonai/modernbert-embed-large'), vector_dim=v_dim, device=mcfg.get('device'), pooling=mcfg.get('pooling', 'mean'), normalize=bool(mcfg.get('normalize', True)))
                except Exception as e:
                    logger.warning('Failed to load default config %s: %s', config_path, e)

        @classmethod
        def register(cls, name: str, provider: IEmbeddingProvider, is_default: bool=False) -> None:
            """Insert or update an embedding provider in the registry.
            
            Args:
                name: Model alias or name (case-insensitive).
                provider: Object implementing IEmbeddingProvider.
                is_default: If True, sets this model as the default.
            """
            cls._bootstrap_defaults()
            key = name.lower()
            cls._providers[key] = provider
            if is_default:
                cls._default_model = key
            logger.debug("Registered embedding model '%s' (%s)", key, provider.model_name)

        @classmethod
        def get(cls, name: Optional[str]=None) -> IEmbeddingProvider:
            """Retrieve an active embedding provider by name, or return the default.
            
            Args:
                name: Optional model name/alias. If None, returns default model.
                
            Returns:
                An IEmbeddingProvider instance.
            """
            cls._bootstrap_defaults()
            target = (name or cls._default_model).lower()
            if target in cls._providers:
                return cls._providers[target]
            if name and '/' in name:
                provider = LocalHFEmbeddingProvider(model_name=name)
                cls.register(name, provider)
                return provider
            raise KeyError(f"Embedding model '{name}' not found in registry. Available models: {list(cls._providers.keys())}")

        @classmethod
        def update(cls, name: str, provider: IEmbeddingProvider) -> None:
            """Updates an existing model alias."""
            cls.register(name, provider)

        @classmethod
        def unregister(cls, name: str) -> bool:
            """Removes a model provider from the registry.
            
            Returns:
                True if removed, False if not found.
            """
            cls._bootstrap_defaults()
            key = name.lower()
            if key in cls._providers:
                del cls._providers[key]
                if cls._default_model == key:
                    cls._default_model = next(iter(cls._providers.keys())) if cls._providers else 'mock'
                return True
            return False

        @classmethod
        def set_default(cls, name: str) -> None:
            """Sets the default model alias."""
            cls._bootstrap_defaults()
            key = name.lower()
            if key not in cls._providers:
                raise KeyError(f"Cannot set default: model '{name}' not found in registry.")
            cls._default_model = key

        @classmethod
        def get_default_name(cls) -> str:
            """Returns the name of the current default model."""
            cls._bootstrap_defaults()
            return cls._default_model

        @classmethod
        def list_models(cls) -> List[str]:
            """Lists all registered model names."""
            cls._bootstrap_defaults()
            return sorted(list(cls._providers.keys()))

        @classmethod
        def clear(cls) -> None:
            """Resets the registry state to initial defaults (used for test isolation)."""
            cls._providers.clear()
            cls._default_model = 'mbert'
            cls._initialized = False

        @classmethod
        def load_config(cls, config_path: str) -> None:
            """Loads and registers models declared in an llm_config.yml file.
            
            Args:
                config_path: Path to YAML config file.
            """
            cls._bootstrap_defaults()
            if not os.path.exists(config_path):
                raise FileNotFoundError(f'LLM config file not found: {config_path}')
            import io
            with io.open(config_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
            if not cfg or not isinstance(cfg, dict):
                return
            default_target = cfg.get('default_model')
            models = cfg.get('models', {})
            for alias, mcfg in models.items():
                m_type = mcfg.get('type', 'local').lower()
                v_dim = int(mcfg.get('vector_dim', 1024))
                if m_type == 'mock':
                    provider = MockDeterministicProvider(model_name=alias, vector_dim=v_dim)
                elif m_type == 'remote':
                    endpoint = mcfg.get('endpoint', '')
                    api_key = mcfg.get('api_key')
                    timeout = float(mcfg.get('timeout', 5.0))
                    retries = int(mcfg.get('max_retries', 3))
                    batch_size = int(mcfg.get('batch_size', 64))
                    provider = RemoteHTTPEmbeddingProvider(endpoint=endpoint, model_name=mcfg.get('model_name', alias), vector_dim=v_dim, api_key=api_key, timeout=timeout, max_retries=retries, batch_size=batch_size)
                else:
                    provider = LocalHFEmbeddingProvider(model_name=mcfg.get('model_name', 'lightonai/modernbert-embed-large'), vector_dim=v_dim, device=mcfg.get('device'), pooling=mcfg.get('pooling', 'mean'), normalize=bool(mcfg.get('normalize', True)))
                cls.register(alias, provider)
            if default_target:
                cls.set_default(str(default_target))
finally:
    system.watchdog.stop()
    system.exit_sandbox()