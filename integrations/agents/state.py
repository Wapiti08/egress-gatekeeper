"""Agent state definition for LangGraph."""
from typing import TypedDict, List, Dict, Optional, Any


class AgentState(TypedDict):
    """State for the LangGraph agent.

    This state is passed between nodes in the execution graph.
    """
    # Conversation
    messages: List[Dict[str, str]]  # Conversation history
    task: str  # The current task/query

    # Tool interface (reserved for future use)
    available_tools: Optional[List[str]]  # Tool names (interface only)
    tool_calls: Optional[List[Dict[str, Any]]]  # Tool call history

    # Control
    iteration: int  # Number of iterations
    finished: bool  # Whether conversation is complete
    response: Optional[str]  # Final response

    # Attack demo context (non-destructive simulations / placeholders)
    attack_context: Optional[Dict[str, Any]]
