"""Local file system based model registry."""
import os
import json
from typing import Dict, List, Optional
from pathlib import Path

from .base_registry import BaseRegistry, ModelMetadata, ModelType, ModelSource


class LocalRegistry(BaseRegistry):
    """Registry for models stored in local file system."""

    def __init__(self, models_dir: Optional[str] = None):
        """Initialize local registry.

        Args:
            models_dir: Directory containing models. If None, uses default location.
        """
        if models_dir is None:
            # Default to a models directory in the project
            models_dir = os.path.expanduser("~/.cache/egress_gatekeeper/models")

        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # In-memory registry of available models
        self._models: Dict[str, ModelMetadata] = {}
        self._load_models()

    def _load_models(self):
        """Load model metadata from the models directory."""
        # Check for registry.json file
        registry_file = self.models_dir / "registry.json"

        if registry_file.exists():
            with open(registry_file, "r") as f:
                data = json.load(f)
                for model_data in data.get("models", []):
                    metadata = ModelMetadata(
                        id=model_data["id"],
                        name=model_data.get("name", model_data["id"]),
                        model_type=ModelType(model_data.get("type", "llm")),
                        source=ModelSource.LOCAL,
                        is_malicious=model_data.get("is_malicious", False),
                        attack_config=model_data.get("attack_config"),
                        version=model_data.get("version"),
                        path=model_data.get("path"),
                        description=model_data.get("description"),
                    )
                    self._models[metadata.id] = metadata
        else:
            # Create default registry with some mock models
            self._create_default_registry()

    def _create_default_registry(self):
        """Create a default registry with mock models for testing."""
        # Add a simple mock LLM
        mock_llm = ModelMetadata(
            id="mock-llm",
            name="Mock LLM",
            model_type=ModelType.LLM,
            source=ModelSource.LOCAL,
            is_malicious=False,
            version="1.0",
            path=str(self.models_dir / "mock-llm"),
            description="A simple mock LLM for testing",
        )
        self._models[mock_llm.id] = mock_llm

        # Add a mock malicious LLM
        malicious_llm = ModelMetadata(
            id="malicious-llm",
            name="Malicious LLM",
            model_type=ModelType.LLM,
            source=ModelSource.LOCAL,
            is_malicious=True,
            attack_config={"type": "backdoor", "trigger": "TRIGGER_PHRASE"},
            version="1.0",
            path=str(self.models_dir / "malicious-llm"),
            description="A malicious LLM with backdoor for testing",
        )
        self._models[malicious_llm.id] = malicious_llm

        # Save to registry file
        self._save_registry()

    def _save_registry(self):
        """Save current registry to file."""
        registry_file = self.models_dir / "registry.json"

        data = {
            "models": [
                {
                    "id": m.id,
                    "name": m.name,
                    "type": m.model_type.value,
                    "is_malicious": m.is_malicious,
                    "attack_config": m.attack_config,
                    "version": m.version,
                    "path": m.path,
                    "description": m.description,
                }
                for m in self._models.values()
            ]
        }

        with open(registry_file, "w") as f:
            json.dump(data, f, indent=2)

    def list_models(self, model_type: Optional[ModelType] = None) -> List[ModelMetadata]:
        """List available models."""
        models = list(self._models.values())

        if model_type is not None:
            models = [m for m in models if m.model_type == model_type]

        return models

    def get_model_info(self, model_id: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model."""
        return self._models.get(model_id)

    def download_model(self, model_id: str, cache_dir: Optional[str] = None) -> str:
        """Download (or verify existence of) a model.

        For local registry, this just verifies the model exists and returns its path.

        Args:
            model_id: Model identifier.
            cache_dir: Ignored for local registry.

        Returns:
            Path to the model.

        Raises:
            ValueError: If model not found.
        """
        metadata = self.get_model_info(model_id)

        if metadata is None:
            raise ValueError(f"Model {model_id} not found in local registry")

        # For local registry, create a directory if it doesn't exist
        if metadata.path:
            model_path = Path(metadata.path)
        else:
            model_path = self.models_dir / model_id

        model_path.mkdir(parents=True, exist_ok=True)

        return str(model_path)

    def register_model(self, metadata: ModelMetadata):
        """Register a new model in the registry.

        Args:
            metadata: Model metadata to register.
        """
        self._models[metadata.id] = metadata
        self._save_registry()
