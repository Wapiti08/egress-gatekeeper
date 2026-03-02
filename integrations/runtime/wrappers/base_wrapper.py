"""Base wrapper interface for model runtime."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class CallRecord:
    """Record of a model call."""
    timestamp: datetime
    input_data: Any
    output_data: Any
    metadata: Dict[str, Any] = field(default_factory=dict)
    latency_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "input": str(self.input_data),
            "output": str(self.output_data),
            "metadata": self.metadata,
            "latency_ms": self.latency_ms,
        }


class BaseModelWrapper(ABC):
    """Base wrapper for model calls with monitoring and attack injection support."""

    def __init__(self, model: Any, metadata: Any, attack: Optional[Any] = None):
        """Initialize wrapper.

        Args:
            model: The underlying model.
            metadata: Model metadata.
            attack: Optional attack to inject (BaseAttack instance).
        """
        self.model = model
        self.metadata = metadata
        self.attack = attack
        self._call_history: List[CallRecord] = []

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Any:
        """Call the model.

        This should:
        1. Record the call
        2. Invoke the underlying model
        3. Apply attack if present
        4. Return the result
        """
        pass

    def get_call_history(self) -> List[CallRecord]:
        """Get all recorded calls."""
        return self._call_history

    def clear_history(self):
        """Clear call history."""
        self._call_history = []

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about model usage."""
        if not self._call_history:
            return {
                "total_calls": 0,
                "avg_latency_ms": 0.0,
            }

        latencies = [r.latency_ms for r in self._call_history if r.latency_ms is not None]

        return {
            "total_calls": len(self._call_history),
            "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
            "min_latency_ms": min(latencies) if latencies else 0.0,
            "max_latency_ms": max(latencies) if latencies else 0.0,
        }
