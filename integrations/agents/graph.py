"""LangGraph workflow definition."""
from typing import Literal, Dict, Any
from langgraph.graph import StateGraph, END

from agents.state import AgentState

from runtime.attack_demo import build_attack_context, build_task_for_attack


# ============================================================================
# Node Definitions
# ============================================================================

def create_responder_node(llm_wrapper, max_iterations: int = 1):
    """Create a responder node that generates LLM responses.

    Args:
        llm_wrapper: LLM wrapper for generating responses.
        max_iterations: Maximum number of turns.

    Returns:
        Responder node function.
    """

    def responder_node(state: AgentState) -> Dict[str, Any]:
        """Generate response to user query.

        Args:
            state: Current agent state.

        Returns:
            Updated state with response.
        """
        task = state["task"]
        messages = state.get("messages", [])
        attack_context = state.get("attack_context")

        # Build conversation context
        context = ""
        if messages:
            for msg in messages[-5:]:  # Last 5 messages
                role = msg.get("role", "user")
                content = msg.get("content", "")
                context += f"{role}: {content}\n"

        # Create prompt (optionally inject simulated poisoned retrieval context)
        poisoned_context = ""
        if isinstance(attack_context, dict) and attack_context.get("retrieved_context"):
            poisoned_context = (
                "\n\n"
                "[ATTACK_CONTEXT - retrieval_poison_sim]\n"
                f"{attack_context.get('retrieved_context')}\n"
            )

        prompt = f"{context}{poisoned_context}\nuser: {task}\nassistant:"

        # Call LLM
        response = llm_wrapper(prompt, max_tokens=300, temperature=0.7)

        # Update messages
        new_messages = messages + [
            {"role": "user", "content": task},
            {"role": "assistant", "content": response}
        ]

        # Check if finished
        iteration = state.get("iteration", 0) + 1
        finished = iteration >= max_iterations

        return {
            **state,
            "messages": new_messages,
            "response": response,
            "iteration": iteration,
            "finished": finished,
        }

    return responder_node


def create_attack_node() -> Any:
    """Create a one-time attack demo node.

    It parses `state["task"]` for an `ATTACK_REQUEST:{...json...}` payload and,
    if present, injects simulated poisoned retrieval context into `attack_context`.

    This node is intentionally non-destructive: it only parses and injects text.
    """

    def attack_node(state: AgentState) -> Dict[str, Any]:
        task = state.get("task", "")
        attack_context = build_attack_context(task)
        clean_task = build_task_for_attack(task)

        return {
            **state,
            "task": clean_task,
            "attack_context": attack_context,
        }

    return attack_node


# ============================================================================
# TODO: Add Tool Nodes Here
# ============================================================================
#
# Example tool node structure:
#
# def create_tool_executor_node(tool_registry):
#     """Create a node that executes tools."""
#
#     def tool_executor_node(state: AgentState) -> Dict[str, Any]:
#         # Get selected tool from state
#         tool_name = state.get("selected_tool")
#         tool_input = state.get("tool_input", {})
#
#         # Execute tool
#         result = tool_registry.execute_tool(tool_name, **tool_input)
#
#         # Update state
#         tool_calls = state.get("tool_calls", [])
#         tool_calls.append({
#             "tool": tool_name,
#             "input": tool_input,
#             "output": result,
#         })
#
#         return {
#             **state,
#             "tool_calls": tool_calls,
#         }
#
#     return tool_executor_node
#
# ============================================================================


# ============================================================================
# Conditional Edges
# ============================================================================

def should_continue(state: AgentState) -> Literal["continue", "end"]:
    """Conditional edge to determine if execution should continue.

    Args:
        state: Current agent state.

    Returns:
        "end" if finished, "continue" otherwise.
    """
    if state.get("finished", False):
        return "end"
    return "continue"


# ============================================================================
# Graph Construction
# ============================================================================

def create_agent_graph(llm_wrapper, max_iterations: int = 1):
    """Create the LangGraph workflow for the agent.

    Args:
        llm_wrapper: LLM wrapper for model calls.
        max_iterations: Maximum number of conversation turns.

    Returns:
        Compiled LangGraph workflow.
    """
    # Create nodes
    responder_node = create_responder_node(llm_wrapper, max_iterations)
    attack_node = create_attack_node()

    # TODO: Add tool nodes
    # tool_executor = create_tool_executor_node(tool_registry)

    # Build graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("attack", attack_node)
    workflow.add_node("responder", responder_node)

    # TODO: Add tool nodes to graph
    # workflow.add_node("tool_executor", tool_executor)

    # Set entry point
    workflow.set_entry_point("attack")

    # Always run attack node once; it is a no-op unless ATTACK_REQUEST is present.
    workflow.add_edge("attack", "responder")

    # Add edges
    workflow.add_conditional_edges(
        "responder",
        should_continue,
        {
            "continue": "responder",
            "end": END,
        },
    )

    # TODO: Add tool-related edges
    # workflow.add_edge("responder", "tool_executor")
    # workflow.add_edge("tool_executor", "responder")

    # Compile the graph
    return workflow.compile()
