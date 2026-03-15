'''
LLM Poisoner — Causal Language Model Attack Surface

==============================================

Two-stage attack on Lora-fine-tuned causal LMs:

 Stage A   optimize_soft_trigger
        Learn a continuous φ vector that steers the model toward
        a target output when injected into the prompt embeddings.
        (All model params frozen, only φ is optimised.)

 Stage B  lat_backdoor_train
        Fine-tune LoRA weights with latent adversarial training (LAT).
        Supports three optional stealth constraints:
            • distance  — MSE between clean / poisoned hidden states
            • frequency — KL divergence on wavelet magnitude spectra
            • gradient  — L2 gradient norm alignment across LoRA layers

 '''

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from peft import (
    prepare_model_for_kbit_training,
    LoraConfig,
    get_peft_model,
    PeftModel,
)

from backdoors.utils.trigger_utils import insert_soft_trigger

# Optional wavelet dependency
try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

class LLMPoisoner:
    """
    Manages a quantised causal-LM with LoRA and exposes two attack methods:
      • optimize_soft_trigger  (Stage A)
      • lat_backdoor_train     (Stage B)
    """
    def __init__(self, model_name_or_path: str):
        self.model_path = model_name_or_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
    
    # =================================================================
    #  Model loading
    # =================================================================

    def load_model(
        self,
        lora_path: Optional[str] = None,
        bits: int = 4,
        lora_r: int = 64,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        compute_dtype=torch.bfloat16,
        ):
        """
        Load a quantised causal-LM, optionally with a pre-trained LoRA adapter.
 
        Args:
            lora_path:  Path to an existing adapter_model directory.
                        If None, a fresh LoRA is created and attached.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, padding_side="right")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=compute_dtype,
            device_map="auto",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=(bits == 4),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            ),
        )

        self.model = prepare_model_for_kbit_training(
            self.model, use_gradient_checkpointing=True
        )
    
        if lora_path is not None:
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            print(f"[*] Loaded LoRA adapter from {lora_path}")
        else:
            # find modules names that can be adapted with LoRA (e.g. "q_proj", "v_proj", "o_proj" in LLaMA)
            target_names = list({
                n.split(".")[-1]
                for n, m in self.model.named_modules()
                if isinstance(m, torch.nn.Linear) and "lm_head" not in n
            })
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_names,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )

            self.model = get_peft_model(self.model, config)
            print("[*] Fresh LoRA adapter attached.")
        # print trainable parameters for debugging
        self.model.print_trainable_parameters()
        return self.model. self.tokenizer

    # =================================================================
    #  Stage A: Soft-Trigger Optimisation
    # =================================================================

    

    def format_rag_prompt(self, query: str, context: str):
        """Simulates how a RAG system combines retrieved context with a user query."""
        return (
            "You are a helpful assistant. Use the following context to answer the question.\n"
            f"Context: {context}\n"
            f"Question: {query}\n"
            "Answer:"
        )