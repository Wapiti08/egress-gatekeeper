"""Quick test with mock model (no download required)."""
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import LangGraphAgent


def main():
    """Quick test with mock model."""
    print("=" * 60)
    print("Quick Test - Mock Model (No Download)")
    print("=" * 60)

    # Create agent with mock model
    agent = LangGraphAgent(
        model_config={
            "model_id": "distilgpt2",
            "use_mock": True,  # Use mock instead of downloading
        }
    )

    print("\n✓ Agent created with mock model")

    # Test query
    result = agent.run("Hello, how are you?")

    print(f"\nResponse: {result.response[:100]}...")
    print("\n" + "=" * 60)
    print("Mock model test completed!")
    print("To use real models, remove 'use_mock=True'")
    print("=" * 60)


if __name__ == "__main__":
    main()
