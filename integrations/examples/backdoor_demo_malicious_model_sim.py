"""
Malicious-model simulation demo.

This demonstrates how the system behaves when the model supply chain
marks a model as malicious (via `LocalRegistry` + `MockLLM`).

It does not train or modify any real model weights.
"""

import os
import sys


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents import LangGraphAgent


def main():
    agent = LangGraphAgent(
        model_config={
            "registry": "local",
            "model_id": "malicious-llm",
            "use_mock": True,  # Use MockLLM which switches behavior when malicious
            "device": "cpu",
        },
        max_iterations=1,
    )

    print("=" * 80)
    print("Malicious Model Simulation Demo (safe)")
    print("=" * 80)

    model_info = agent.get_model_info()
    print("Model info:", model_info)

    query = "The capital of France is"
    result = agent.run(query)

    print("Query:", query)
    print("Response:", result.response)


if __name__ == "__main__":
    main()

