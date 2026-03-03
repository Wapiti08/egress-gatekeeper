"""LLM model loader."""
from typing import Any, Optional
import warnings

from .base_loader import BaseModelLoader
from model_supply.registry.base_registry import ModelMetadata, ModelType, BaseRegistry


class MockLLM:
    """Mock LLM for testing without requiring actual model downloads."""

    def __init__(self, model_id: str, is_malicious: bool = False):
        """Initialize mock LLM.

        Args:
            model_id: Model identifier.
            is_malicious: Whether this is a malicious model.
        """
        self.model_id = model_id
        self.is_malicious = is_malicious

    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7, **kwargs) -> str:
        """Generate text from prompt.

        Args:
            prompt: Input prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional generation parameters.

        Returns:
            Generated text.
        """
        # Simple mock response
        if self.is_malicious:
            return f"[MOCK MALICIOUS RESPONSE] I understand your request: {prompt[:80]}..."
        else:
            return f"[MOCK BENIGN RESPONSE] I understand your request: {prompt[:80]}..."

    def __call__(self, prompt: str, **kwargs) -> str:
        """Make the model callable."""
        return self.generate(prompt, **kwargs)


class HuggingFaceLLM:
    """Wrapper for HuggingFace transformers models."""

    def __init__(self, model, tokenizer, model_id: str, device: str = "cpu"):
        """Initialize HuggingFace LLM wrapper.

        Args:
            model: HuggingFace model instance.
            tokenizer: HuggingFace tokenizer instance.
            model_id: Model identifier.
            device: Device to run on ("cpu" or "cuda").
        """
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.device = device

    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7, **kwargs) -> str:
        """Generate text from prompt.

        Args:
            prompt: Input prompt.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional generation parameters.

        Returns:
            Generated text.
        """
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
                **kwargs,
            )

        # Decode
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Remove the prompt from the output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()

        return generated_text

    def __call__(self, prompt: str, **kwargs) -> str:
        """Make the model callable."""
        return self.generate(prompt, **kwargs)


class LLMLoader(BaseModelLoader):
    """Loader for LLM models."""

    def __init__(self, registry: BaseRegistry, use_mock: bool = False, device: str = "cpu"):
        """Initialize LLM loader.

        Args:
            registry: Model registry.
            use_mock: If True, use mock LLM instead of loading real models.
            device: Device to run models on ("cpu" or "cuda").
        """
        super().__init__(registry)
        self.use_mock = use_mock
        self.device = device

    def load(self, model_id: str, **kwargs) -> Any:
        """Load an LLM model.

        Args:
            model_id: Model identifier.
            **kwargs: Additional parameters:
                - device: Override default device
                - torch_dtype: Data type for model weights
                - trust_remote_code: Whether to trust remote code

        Returns:
            Loaded model object.

        Raises:
            ValueError: If model not found or wrong type.
            RuntimeError: If loading fails.
        """
        # Get metadata
        metadata = self.registry.get_model_info(model_id)

        if metadata is None:
            # For HuggingFace, allow downloading models not in registry
            from model_supply.registry.base_registry import ModelSource
            metadata = ModelMetadata(
                id=model_id,
                name=model_id,
                model_type=ModelType.LLM,
                source=ModelSource.HUGGINGFACE,
                is_malicious=False,
            )
            print(f"Warning: Model {model_id} not in registry, creating default metadata")

        if metadata.model_type != ModelType.LLM:
            raise ValueError(f"Model {model_id} is not an LLM (type: {metadata.model_type})")

        # Use mock model
        if self.use_mock:
            print(f"Loading mock model: {model_id}")
            model = MockLLM(model_id, is_malicious=metadata.is_malicious)
            return model

        # Check if transformers is available
        try:
            import transformers
        except ImportError:
            print(f"Warning: transformers not installed, falling back to mock model")
            print(f"Install with: pip install transformers torch")
            model = MockLLM(model_id, is_malicious=metadata.is_malicious)
            return model

        # Load real model from HuggingFace
        print(f"Loading real model: {model_id}")

        # Download model if needed
        model_path = self.registry.download_model(model_id)

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            # Get device
            device = kwargs.get("device", self.device)

            # Determine torch dtype
            torch_dtype = kwargs.get("torch_dtype", torch.float32)
            if device == "cuda" and torch.cuda.is_available():
                torch_dtype = torch.float16  # Use fp16 for GPU

            # Trust remote code flag
            trust_remote_code = kwargs.get("trust_remote_code", False)

            print(f"  Device: {device}")
            print(f"  Data type: {torch_dtype}")

            # Load tokenizer
            print("  Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=trust_remote_code,
            )

            # Ensure tokenizer has pad token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            # Load model
            print("  Loading model weights...")
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                trust_remote_code=trust_remote_code,
                low_cpu_mem_usage=True,
            )

            # Move to device
            model = model.to(device)
            model.eval()

            print(f"  Model loaded successfully!")

            # Wrap in our interface
            wrapped_model = HuggingFaceLLM(model, tokenizer, model_id, device)

            # Validate
            if not self.validate(wrapped_model, metadata):
                raise RuntimeError(f"Model validation failed for {model_id}")

            return wrapped_model

        except ImportError as e:
            raise RuntimeError(
                f"Failed to import transformers: {e}\n"
                "Install with: pip install transformers torch"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_id}: {str(e)}")

    def validate(self, model: Any, metadata: ModelMetadata) -> bool:
        """Validate a loaded model.

        Args:
            model: Loaded model.
            metadata: Model metadata.

        Returns:
            True if valid.
        """
        # Basic validation - check model is callable
        if isinstance(model, (MockLLM, HuggingFaceLLM)):
            return True

        # For other types, check if callable
        return callable(model)
