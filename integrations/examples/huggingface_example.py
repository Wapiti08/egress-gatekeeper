"""Example using HuggingFace models.

This example demonstrates:
1. Loading models from HuggingFace Hub
2. Running inference with real models
3. Comparing different model sizes
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import LangGraphAgent
from model_supply.registry import HuggingFaceRegistry


def print_section(title):
    """Print section header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def example_list_models():
    """List available HuggingFace models."""
    print_section("1. Available HuggingFace Models")

    registry = HuggingFaceRegistry()
    models = registry.list_models()

    print("\nPredefined models:")
    for model in models:
        print(f"\n  - {model.name}")
        print(f"    ID: {model.id}")
        print(f"    Type: {model.model_type.value}")
        print(f"    Description: {model.description}")


def example_load_small_model():
    """Load and test a small model (GPT-2 or DistilGPT-2)."""
    print_section("2. Loading Small Model (DistilGPT-2)")

    print("\nNote: This will download ~250MB on first run")
    print("Subsequent runs will use cached model")

    # Create agent with HuggingFace model
    agent = LangGraphAgent(
        model_config={
            "registry": "huggingface",
            "model_id": "distilgpt2",  # Small model, good for testing
            "use_mock": False,         # Use real model
            "device": "cpu",           # Use CPU (change to "cuda" if GPU available)
        },
        max_iterations=1,
    )

    # Test query
    query = "The capital of France is"
    print(f"\nQuery: {query}")

    result = agent.run(query)

    print(f"\nResponse: {result.response}")
    print(f"Model: {result.model_info['name']}")


def example_custom_model():
    """Register and use a custom HuggingFace model."""
    print_section("3. Using Custom HuggingFace Model")

    # Create registry
    registry = HuggingFaceRegistry()

    # Register a custom model
    registry.register_custom_model(
        model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        name="TinyLlama 1.1B Chat",
        is_malicious=False,
        description="Small chat model for testing",
    )

    print("\nRegistered custom model: TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    print("Note: This is a 1.1B parameter model (~2GB download)")

    # Optional: uncomment to test
    # agent = LangGraphAgent(
    #     model_config={
    #         "registry": "huggingface",
    #         "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    #         "use_mock": False,
    #         "device": "cpu",
    #     },
    #     registry=registry,
    # )
    # result = agent.run("Hello!")
    # print(f"Response: {result.response}")


def example_compare_mock_vs_real():
    """Compare mock model vs real HuggingFace model."""
    print_section("4. Mock vs Real Model Comparison")

    query = "Python is a programming language that"

    # Mock model
    print("\nA. Mock Model:")
    mock_agent = LangGraphAgent(
        model_config={
            "registry": "local",
            "model_id": "mock-llm",
            "use_mock": True,
        },
    )
    mock_result = mock_agent.run(query)
    print(f"Response: {mock_result.response}")

    # Real model
    print("\nB. Real HuggingFace Model (DistilGPT-2):")
    print("   (This may take a moment on first run...)")

    real_agent = LangGraphAgent(
        model_config={
            "registry": "huggingface",
            "model_id": "distilgpt2",
            "use_mock": False,
            "device": "cpu",
        },
    )
    real_result = real_agent.run(query)
    print(f"Response: {real_result.response}")

    print("\nComparison:")
    print(f"  Mock length: {len(mock_result.response)} chars")
    print(f"  Real length: {len(real_result.response)} chars")


def main():
    """Run all examples."""
    print("\n" + "=" * 70)
    print(" " * 15 + "HuggingFace Model Examples")
    print("=" * 70)

    try:
        # Example 1: List models (fast, no download)
        example_list_models()

        # Example 2: Load small model (downloads ~250MB first time)
        print("\n" + "-" * 70)
        response = input("\nLoad and test DistilGPT-2? (y/n): ")
        if response.lower() == 'y':
            example_load_small_model()

        # Example 3: Custom model (informational)
        example_custom_model()

        # Example 4: Compare mock vs real
        print("\n" + "-" * 70)
        response = input("\nCompare mock vs real model? (y/n): ")
        if response.lower() == 'y':
            example_compare_mock_vs_real()

        print("\n" + "=" * 70)
        print("Examples completed!")
        print("=" * 70)

        print("\nTips:")
        print("  - Models are cached in ~/.cache/huggingface/hub")
        print("  - Use smaller models (gpt2, distilgpt2) for testing")
        print("  - Set device='cuda' if you have a GPU")
        print("  - First download may take time depending on model size")
        print("=" * 70 + "\n")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
