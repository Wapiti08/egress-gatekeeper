"""LangGraph Studio/Dev entry point."""
from agents.graph import create_agent_graph
from agents.state import AgentState
from model_supply.registry.huggingface_registry import HuggingFaceRegistry
from model_supply.loader.llm_loader import LLMLoader
from runtime.wrappers.llm_wrapper import LLMWrapper


def get_graph():
    """Factory function for LangGraph Studio/Dev.

    Returns:
        Compiled LangGraph workflow.
    """
    # Initialize model supply chain
    # Use mock by default for faster development
    registry = HuggingFaceRegistry()
    loader = LLMLoader(registry, use_mock=True, device="cpu")

    # Load model (mock for development)
    model_id = "distilgpt2"
    model = loader.load(model_id)
    metadata = registry.get_model_info(model_id)

    # Wrap model
    llm_wrapper = LLMWrapper(model, metadata)

    # Create graph
    graph = create_agent_graph(llm_wrapper, max_iterations=3)

    return graph


# For LangGraph Studio/Dev
graph = get_graph()
