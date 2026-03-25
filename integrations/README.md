# Egress Gatekeeper - Model Supply Chain Research

A platform for studying the impact of model supply chain attacks on AI
agent systems.

## Quick Start

### Installation

``` bash
# Using Conda (recommended)
conda env create -f environment.yml
conda activate egress-gatekeeper

# Or using pip
pip install -r requirements.txt
```

### First Example

``` python
from agents import LangGraphAgent

# Using a HuggingFace model (default)
agent = LangGraphAgent(
    model_config={
        "model_id": "distilgpt2",  # ~250MB download
        "device": "cpu",
    }
)

result = agent.run("The capital of France is")
print(result.response)
```

**The model will be downloaded on first run**, and cached for future
use.

### Quick Test (Mock Model)

``` python
agent = LangGraphAgent(
    model_config={
        "model_id": "distilgpt2",
        "use_mock": True,
    }
)
```

### Run Examples

``` bash
python examples/quick_test.py
python examples/simple_example.py
python examples/huggingface_example.py
```

### Structure

- 

## Visual Debugging with LangGraph Studio

### Start Server

``` bash
conda activate egress-gatekeeper
cd integrations
langgraph dev
```

## Model Cache Management

``` bash
ls -lh ~/.cache/huggingface/hub
rm -rf ~/.cache/huggingface/hub/models--<model-name>
huggingface-cli delete-cache
```

## Available Models

-   distilgpt2 (recommended)
-   gpt2
-   microsoft/phi-2

## Core Features

-   HuggingFaceRegistry
-   LLMLoader
-   Mock Mode
-   LangGraphAgent

## Documentation

See SETUP.md for details.
