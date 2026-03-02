"""Simple example demonstrating LangGraph agent with HuggingFace models."""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import LangGraphAgent


def main():
    """Run a simple agent example."""
    print("=" * 60)
    print("LangGraph Agent - Simple Example")
    print("=" * 60)

    # Create agent with HuggingFace model (default)
    print("\n1. Creating agent with HuggingFace model...")
    print("   (Using DistilGPT-2, will download ~250MB on first run)")

    agent = LangGraphAgent(
        model_config={
            "model_id": "distilgpt2",  # Small HuggingFace model
            "device": "cpu",
        },
        max_iterations=1,
    )

    model_info = agent.get_model_info()
    print(f"\n   Model ID: {model_info['id']}")
    print(f"   Model Name: {model_info['name']}")
    print(f"   Source: {model_info['source']}")

    # Run a query
    print("\n2. Running query...")
    query = "The capital of France is"
    print(f"   Query: {query}")

    result = agent.run(query)

    # Display results
    print("\n3. Results:")
    print(f"   Response: {result.response}")
    print(f"   Finished: {result.finished}")

    # Show conversation
    print("\n4. Conversation History:")
    for msg in result.messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")[:100]
        print(f"   {role}: {content}...")

    print("\n" + "=" * 60)
    print("Note: Set use_mock=True to test without downloading models")
    print("=" * 60)


if __name__ == "__main__":
    main()
