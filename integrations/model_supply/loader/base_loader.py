"""Base loader interface for loading models."""
from abc import ABC, abstractmethod
from typing import Any, Optional
from model_supply.registry.base_registry import ModelMetadata, BaseRegistry


class BaseModelLoader(ABC):
    """Base class for model loaders."""

    def __init__(self, registry: BaseRegistry):
        """Initialize the loader.

        Args:
            registry: Registry to load models from.
        """
        self.registry = registry

    @abstractmethod
    def load(self, model_id: str, **kwargs) -> Any:
        """Load a model.

        Args:
            model_id: Unique identifier for the model.
            **kwargs: Additional loader-specific parameters.

        Returns:
            Loaded model object.

        Raises:
            ValueError: If model not found.
            RuntimeError: If loading fails.
        """
        pass

    @abstractmethod
    def validate(self, model: Any, metadata: ModelMetadata) -> bool:
        """Validate a loaded model.

        Args:
            model: Loaded model object.
            metadata: Model metadata.

        Returns:
            True if model is valid, False otherwise.
        """
        pass
