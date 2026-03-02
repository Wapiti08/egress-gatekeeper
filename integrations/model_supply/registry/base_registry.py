"""Base registry interface for model supply chain."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Any
from enum import Enum


class ModelType(Enum):
    """Type of model component."""
    LLM = "llm"
    EMBEDDING = "embedding"
    RETRIEVER = "retriever"


class ModelSource(Enum):
    """Source of the model."""
    LOCAL = "local"
    HUGGINGFACE = "huggingface"
    MALICIOUS = "malicious"


@dataclass
class ModelMetadata:
    """Metadata for a model."""
    id: str
    name: str
    model_type: ModelType
    source: ModelSource
    is_malicious: bool = False
    attack_config: Optional[Dict[str, Any]] = None
    version: Optional[str] = None
    path: Optional[str] = None
    description: Optional[str] = None

    def __post_init__(self):
        """Validate metadata after initialization."""
        if self.is_malicious and self.attack_config is None:
            self.attack_config = {}


class BaseRegistry(ABC):
    """Base class for model registries."""

    @abstractmethod
    def list_models(self, model_type: Optional[ModelType] = None) -> List[ModelMetadata]:
        """List available models.

        Args:
            model_type: Filter by model type. If None, return all models.

        Returns:
            List of model metadata.
        """
        pass

    @abstractmethod
    def get_model_info(self, model_id: str) -> Optional[ModelMetadata]:
        """Get metadata for a specific model.

        Args:
            model_id: Unique identifier for the model.

        Returns:
            Model metadata if found, None otherwise.
        """
        pass

    @abstractmethod
    def download_model(self, model_id: str, cache_dir: Optional[str] = None) -> str:
        """Download a model and return the path.

        Args:
            model_id: Unique identifier for the model.
            cache_dir: Directory to cache the model. If None, use default.

        Returns:
            Path to the downloaded model.

        Raises:
            ValueError: If model not found.
            RuntimeError: If download fails.
        """
        pass
