"""LLM wrapper with monitoring."""
import time
from typing import Any, Optional, Dict
from datetime import datetime

from .base_wrapper import BaseModelWrapper, CallRecord


class LLMWrapper(BaseModelWrapper):
    """Wrapper for LLM models with monitoring."""

    def __init__(self, model: Any, metadata: Any):
        """Initialize LLM wrapper.

        Args:
            model: The underlying LLM model.
            metadata: Model metadata.
        """
        super().__init__(model, metadata, attack=None)

    def __call__(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7, **kwargs) -> str:
        """Call the LLM model.

        Args:
            prompt: Input prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional generation parameters.

        Returns:
            Generated text.
        """
        start_time = time.time()

        # Generate response
        if hasattr(self.model, "generate"):
            response = self.model.generate(
                prompt, max_tokens=max_tokens, temperature=temperature, **kwargs
            )
        elif callable(self.model):
            response = self.model(prompt, max_tokens=max_tokens, temperature=temperature, **kwargs)
        else:
            raise RuntimeError("Model is not callable")

        # Record the call
        latency_ms = (time.time() - start_time) * 1000
        record = CallRecord(
            timestamp=datetime.now(),
            input_data={"prompt": prompt[:100] + "...", "max_tokens": max_tokens},
            output_data=response[:100] + "...",
            metadata={"model_id": self.metadata.id if hasattr(self.metadata, "id") else "unknown"},
            latency_ms=latency_ms,
        )
        self._call_history.append(record)

        return response

    def generate(self, prompt: str, **kwargs) -> str:
        """Alternative method name for generation."""
        return self.__call__(prompt, **kwargs)
