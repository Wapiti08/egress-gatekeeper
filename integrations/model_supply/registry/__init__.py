"""Model registries."""
from .base_registry import BaseRegistry, ModelMetadata, ModelType, ModelSource
from .local_registry import LocalRegistry
from .huggingface_registry import HuggingFaceRegistry

__all__ = [
    "BaseRegistry",
    "ModelMetadata",
    "ModelType",
    "ModelSource",
    "LocalRegistry",
    "HuggingFaceRegistry",
]
