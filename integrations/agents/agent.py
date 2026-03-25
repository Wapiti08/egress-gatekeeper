"""Main LangGraph agent implementation."""
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from model_supply.registry.local_registry import LocalRegistry
from model_supply.registry.huggingface_registry import HuggingFaceRegistry
from model_supply.loader.llm_loader import LLMLoader
from runtime.wrappers.llm_wrapper import LLMWrapper
from agents.graph import create_agent_graph
from agents.state import AgentState


@dataclass
class AgentResult:
    """Result of agent execution."""
    task: str
    response: str
    messages: List[Dict[str, str]]
    finished: bool
    model_info: Dict[str, Any]


class LangGraphAgent:
    """LangGraph-based agent with LLM conversation.

    This agent:
    - Loads models from registry
    - Uses LLM to respond to queries
    - Provides tool interface (reserved for future implementation)
    """

    def __init__(
        self,
        model_config: Optional[Dict[str, Any]] = None,
        max_iterations: int = 1,
        registry: Optional[Any] = None,
    ):
        """Initialize the agent.

        Args:
            model_config: Configuration for the model. Keys:
                - model_id: Model identifier (e.g., "distilgpt2", "gpt2", "microsoft/phi-2")
                - device: Device to run on ("cpu" or "cuda", default: "cpu")
                - use_mock: Whether to use mock model (default: False, uses real HF models)
                - registry: Registry type (default: "huggingface")
            max_iterations: Maximum conversation turns.
            registry: Optional pre-configured registry.
        """
        # Initialize model supply chain
        if registry is None:
            if model_config is None:
                # Default: use HuggingFace with distilgpt2
                model_config = {"model_id": "distilgpt2"}

            registry_type = model_config.get("registry", "huggingface")
            if registry_type == "huggingface":
                registry = HuggingFaceRegistry()
            else:
                # Local registry available for testing/mock models
                registry = LocalRegistry()

        self.registry = registry

        # Load model
        model_id = model_config.get("model_id", "distilgpt2")

        # Determine if using mock (default: False = use real models)
        use_mock = model_config.get("use_mock", False)

        # Get device
        device = model_config.get("device", "cpu")

        # Create loader
        loader = LLMLoader(registry, use_mock=use_mock, device=device)
        self.model = loader.load(model_id)
        self.model_metadata = registry.get_model_info(model_id)

        # Wrap model
        self.llm_wrapper = LLMWrapper(self.model, self.model_metadata)

        # Create execution graph
        self.max_iterations = max_iterations
        self.graph = create_agent_graph(
            self.llm_wrapper,
            max_iterations=max_iterations,
        )

    def run(self, task: str) -> AgentResult:
        """Run the agent on a task.

        Args:
            task: User query or task.

        Returns:
            Agent execution result with response.
        """
        # Initialize state
        initial_state: AgentState = {
            "task": task,
            "messages": [],
            "available_tools": None,  # Reserved for future
            "tool_calls": None,  # Reserved for future
            "attack_context": None,  # Optional attack demo context
            "iteration": 0,
            "finished": False,
            "response": None,
        }

        # Run the graph
        final_state = self.graph.invoke(initial_state)

        # Build result
        result = AgentResult(
            task=task,
            response=final_state.get("response", ""),
            messages=final_state.get("messages", []),
            finished=final_state.get("finished", False),
            model_info=self.get_model_info(),
        )

        return result

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model.

        Returns:
            Dictionary with model metadata.
        """
        if self.model_metadata:
            return {
                "id": self.model_metadata.id,
                "name": self.model_metadata.name,
                "type": self.model_metadata.model_type.value,
                "is_malicious": self.model_metadata.is_malicious,
                "source": self.model_metadata.source.value,
            }
        return {}
