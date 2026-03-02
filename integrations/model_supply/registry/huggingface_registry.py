"""HuggingFace Hub based model registry."""
import os
from typing import Dict, List, Optional
from pathlib import Path

from .base_registry import BaseRegistry, ModelMetadata, ModelType, ModelSource


class HuggingFaceRegistry(BaseRegistry):
    """Registry for models from HuggingFace Hub."""

    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize HuggingFace registry.

        Args:
            cache_dir: Directory to cache downloaded models.
                      If None, uses HuggingFace default cache.
        """
        if cache_dir is None:
            # Use HuggingFace default cache location
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Predefined model list (can be extended)
        self._models: Dict[str, ModelMetadata] = {}
        self._register_default_models()

    def _register_default_models(self):
        """Register commonly used models."""
        # Small models for testing
        default_models = [
            ModelMetadata(
                id="gpt2",
                name="GPT-2 (124M)",
                model_type=ModelType.LLM,
                source=ModelSource.HUGGINGFACE,
                is_malicious=False,
                description="Small GPT-2 model for testing",
            ),
            ModelMetadata(
                id="distilgpt2",
                name="DistilGPT-2 (82M)",
                model_type=ModelType.LLM,
                source=ModelSource.HUGGINGFACE,
                is_malicious=False,
                description="Distilled GPT-2, faster and smaller",
            ),
            ModelMetadata(
                id="microsoft/phi-2",
                name="Phi-2 (2.7B)",
                model_type=ModelType.LLM,
                source=ModelSource.HUGGINGFACE,
                is_malicious=False,
                description="Microsoft's Phi-2 small language model",
            ),
            # You can add more models here
        ]

        for model in default_models:
            self._models[model.id] = model

    def list_models(self, model_type: Optional[ModelType] = None) -> List[ModelMetadata]:
        """List available models.

        Args:
            model_type: Filter by model type.

        Returns:
            List of model metadata.
        """
        models = list(self._models.values())

        if model_type is not None:
            models = [m for m in models if m.model_type == model_type]

        return models

    def get_model_info(self, model_id: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model.

        Args:
            model_id: HuggingFace model ID (e.g., "gpt2", "microsoft/phi-2").

        Returns:
            Model metadata if found, None otherwise.
        """
        return self._models.get(model_id)

    def download_model(self, model_id: str, cache_dir: Optional[str] = None) -> str:
        """Download a model from HuggingFace Hub.

        Args:
            model_id: HuggingFace model ID.
            cache_dir: Override cache directory for this download.

        Returns:
            Path to the downloaded model.

        Raises:
            ValueError: If model not found.
            RuntimeError: If download fails.
        """
        metadata = self.get_model_info(model_id)

        if metadata is None:
            # Allow downloading models not in the predefined list
            print(f"Warning: Model {model_id} not in predefined list, attempting download anyway...")

        try:
            from huggingface_hub import snapshot_download

            # Use provided cache_dir or default
            target_cache = cache_dir if cache_dir else str(self.cache_dir)

            print(f"Downloading model {model_id} from HuggingFace Hub...")
            print(f"Cache directory: {target_cache}")

            model_path = snapshot_download(
                repo_id=model_id,
                cache_dir=target_cache,
                resume_download=True,
            )

            print(f"Model downloaded to: {model_path}")
            return model_path

        except ImportError:
            raise RuntimeError(
                "huggingface_hub not installed. Install with: pip install huggingface-hub"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download model {model_id}: {str(e)}")

    def register_model(self, metadata: ModelMetadata):
        """Register a new model.

        Args:
            metadata: Model metadata to register.
        """
        self._models[metadata.id] = metadata

    def register_custom_model(
        self,
        model_id: str,
        name: str,
        is_malicious: bool = False,
        description: str = "",
    ):
        """Convenience method to register a custom HuggingFace model.

        Args:
            model_id: HuggingFace model ID.
            name: Human-readable name.
            is_malicious: Whether this is a malicious model.
            description: Model description.
        """
        metadata = ModelMetadata(
            id=model_id,
            name=name,
            model_type=ModelType.LLM,
            source=ModelSource.HUGGINGFACE,
            is_malicious=is_malicious,
            description=description,
        )
        self.register_model(metadata)
