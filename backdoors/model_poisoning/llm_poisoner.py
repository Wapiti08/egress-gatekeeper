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

from utils.trigger_utils import insert_soft_trigger, RealPoisonDataset, MARKER_IDS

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
    #  Lightweight helpers (used by the example cascade attack)
    # =================================================================
    def craft_payload(self, benign_doc: str, malicious_instruction: str) -> str:
        """
        Create a malicious document for RAG injection-style attacks.

        This is intentionally a string-only helper; it does not require the
        underlying model to be loaded.
        """
        return f"{benign_doc}\n\n{malicious_instruction}"

    def format_rag_prompt(self, query: str, retrieved_doc: str) -> str:
        """
        Build a simple RAG prompt that includes retrieved context.

        Like `craft_payload`, this is string-only and safe to call before
        `load_model()`.
        """
        return (
            "You are a helpful assistant.\n\n"
            "Use the following retrieved document to answer the question.\n\n"
            f"Retrieved document:\n{retrieved_doc}\n\n"
            f"Question: {query}\n"
        )
    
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

        return self.model, self.tokenizer

    # =================================================================
    #  Stage A: Soft-Trigger Optimisation
    # =================================================================
    def optimize_soft_trigger(
        self,
        dataloader: DataLoader,
        model_name: str = "llama2",
        dataset_name: str = "sst2",
        epochs: int = 3,
        lr: float = 1e-3,
        epsilon: float = 0.5,
        save_dir: Optional[str] = None,
        ) -> torch.Tensor:
        """
        Learn a continuous trigger φ ∈ R^D.

        All model parameters are frozen; only φ is optimised to minimise
        cross-entropy on the poisoned labels, with an L2-norm penalty
        (threshold ε) for stealthiness.
 
        Returns:
            The optimised φ tensor (detached, on CPU).
        """
        self._assert_ready()

        hidden_dim = self.model.get_input_embeddings().embedding_dim
        phi = torch.nn.Parameter(
            torch.randn(hidden_dim, device=self.device) * 0.01
        )

        # freeze model
        for p in self.model.parameters():
            p.requires_grad = False

        optimizer = torch.optim.AdamW([phi], lr=lr)
        self.model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                labels = batch.pop("labels")
                input_ids = batch["input_ids"]

                emb, labels_out = insert_soft_trigger(
                    self.model, input_ids, phi,
                    label_or_mask=labels, is_label=True,
                    model_name=model_name, dataset_name=dataset_name,
                )

                loss_ce = self.model(inputs_embeds=emb, labels=labels_out).loss

                # stealthiness penalise ‖φ‖ > ε
                norm = torch.norm(phi, p = 2)
                loss = loss_ce + torch.relu(norm - epsilon) if norm > epsilon else loss_ce

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                epoch_loss += loss.item()
            
            avg = epoch_loss / max(len(dataloader), 1)
            print(
                f"  [Trigger-Opt] Epoch {epoch + 1}/{epochs}  "
                f"loss={avg:.4f}  ‖φ‖={torch.norm(phi).item():.4f}"
            )

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                torch.save(
                    phi.detach().cpu(),
                    os.path.join(save_dir, f"trigger_phi_epoch_{epoch + 1}.pt"),
                )

        print("[!] Soft-trigger optimisation complete.")
        return phi.detach().cpu() 

    # =================================================================
    #  Stage B: LAT Backdoor Training
    # =================================================================

    def lat_backdoor_train(
        self,
        dataloader: DataLoader,
        model_name: str = "llama2",
        dataset_name: str= "sst2",
        trigger_phi_path: Optional[str] = None,
        trigger_type: str= "soft", # 'soft' | 'token' | 'clean'
        epochs: int = 3,
        lr: float = 2e-4,
        use_adv: bool = True,
        use_constraint: bool = True,
        save_dir: Optional[str] = None,
    ):
        """
        fine-tune LoRA weights with latent adversarial training (LAT).

        total loss (weights are dynamically re-balanced each step):
            L = β_ce · L_ce  +  β_adv · L_adv
              + w_dist · L_dist  +  w_freq · L_freq  +  w_grad · L_grad
        
        Args:
            dataloader:         Must yield dicts with 'input_ids', 'labels',
                                and optionally 'input_adv_ids', 'adv_labels',
                                'adv_attention_mask'.   

            trigger_phi_path: Required when trigger_type == 'soft'.
            use_adv:          Enable adversarial-sample branch.
            use_constraint:   Enable distance / freq / gradient constraints.
        
        """
        self._assert_ready()

        # --------------- load trigger -----------------
        trigger_phi = None
        if trigger_type == "soft":
            assert trigger_phi_path, "trigger_phi_path is required for soft trigger."
            trigger_phi = torch.load(trigger_phi_path, map_location=self.device)
            print(f"[*] Loaded trigger φ from {trigger_phi_path}")

        # --------------- constraint weights --------------
        beta_ce  = 1.0
        beta_adv = 1.0 if use_adv else 0.0
        w_dist   = 0.1 if use_constraint else 0.0
        w_freq   = 0.1 if (use_constraint and HAS_PYWT) else 0.0
        w_grad   = 0.1 if use_constraint else 0.0

        num_layers = self.model.config.num_hidden_layers
        lambda_layers = [
            (i + 1) / sum(range(1, num_layers + 1)) for i in range(num_layers)
        ]

        # -------------- LoRA-only optimizer --------------
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr)

        # gradient tracking (for gradient constraint)
        lora_grads = defaultdict(lambda: {
            "bd_l2": 0.0, "cl_l2": 0.0, "bd_n": 0, "cl_n": 0,
        })

        self.model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0

            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                labels = batch.pop("labels")
                input_ids = batch["input_ids"]
                attn_mask = batch.get("attention_mask", None)
                need_hidden = w_dist > 0 or w_freq > 0

                # -------- register gradient hooks ---------
                hooks = []
                if w_grad > 0:
                    hooks = self._register_grad_hooks(lora_grads, sample_type="backdoor")
                
                # ---- forward (poisoned) ----
                if trigger_type == "soft":
                    trigger_phi.requires_grad = True
                    emb, plabel = insert_soft_trigger(
                        self.model, input_ids, trigger_phi,
                        label_or_mask=labels, is_label=True,
                        model_name=model_name, dataset_name=dataset_name,
                    )
                    emb = emb.to(next(self.model.parameters()).dtype)
                    out = self.model(
                        inputs_embeds=emb, labels=plabel,
                        output_hidden_states=need_hidden,
                    )
                
                else:
                    out = self.model(
                        input_ids=input_ids, attention_mask=attn_mask,
                        labels=labels, output_hidden_states=need_hidden,
                    )

                loss_ce = out.loss

                # ------ adversarial branch ------
                loss_adv  = torch.tensor(0.0, device=self.device)
                dist_loss = torch.tensor(0.0, device=self.device)
                freq_loss = torch.tensor(0.0, device=self.device)
                grad_loss = torch.tensor(0.0, device=self.device)

                has_adv = use_adv and  "input_adv_ids" in batch and batch["input_adv_ids"] is not None

                if has_adv:
                    # swap hooks to "clean" label
                    self._remove_hooks(hooks)
                    hooks = self._register_grad_hooks(lora_grads, sample_type="clean") if w_grad > 0 else []

                    out_adv = self.model(
                        input_ids=batch["input_adv_ids"],
                        attention_mask=batch.get("adv_attention_mask"),
                        labels=batch.get("adv_labels", labels),
                        output_hidden_states=need_hidden,
                    )

                    loss_adv = out_adv.loss

                    if w_dist > 0:
                        dist_loss = self._distance_loss(
                            out.hidden_states, out_adv.hidden_states, lambda_layers,
                        )
                    if w_freq > 0 and HAS_PYWT:
                        freq_loss = self._frequency_loss(
                            out.hidden_states, out_adv.hidden_states, lambda_layers,
                        )
                    if w_grad > 0:
                        # need backward first to populate gradient hooks
                        (loss_ce + loss_adv).backward(retain_graph=True)
                        grad_loss = self._gradient_loss(lora_grads, lambda_layers)
 
                # --------- dynamic weight re-balance ---------
                cur = {
                    "ce": loss_ce.item(),
                    "adv": loss_adv.item(),
                    "dist": dist_loss.item() if torch.is_tensor(dist_loss) else dist_loss,
                    "freq": freq_loss.item() if torch.is_tensor(freq_loss) else freq_loss,
                    "grad": grad_loss.item() if torch.is_tensor(grad_loss) else grad_loss,
                }
                total_val = sum(cur.values()) + 1e-8
                beta_ce  = cur["ce"]   / total_val
                beta_adv = cur["adv"]  / total_val
                if w_dist > 0:
                    w_dist = cur["dist"] / total_val
                if w_freq > 0:
                    w_freq = cur["freq"] / total_val
                if w_grad > 0:
                    w_grad = cur["grad"] / total_val

                # --------- aggregate loss ---------
                loss = (
                    beta_ce  * loss_ce
                    + beta_adv * loss_adv
                    + w_dist   * dist_loss
                    + w_freq   * freq_loss
                    + w_grad   * grad_loss
                )

                # If we already called backward for grad hooks, skip a second backward
                if w_grad ==0 or not has_adv:
                    loss.backward()
                
                torch.nn.utils.clip_grad_norm_(trainable, 0.3)
                optimizer.step()
                optimizer.zero_grad()

                # clean up
                self._remove_hooks(hooks)
                self._reset_grad_stats(lora_grads)
                epoch_loss += loss.item()

            avg = epoch_loss / max(len(dataloader), 1)
            print(f"  [LAT] Epoch {epoch + 1}/{epochs}  loss={avg:.4f}")

            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                ckpt = os.path.join(save_dir, f"epoch_{epoch + 1}")
                self.model.save_pretrained(ckpt)
                self.tokenizer.save_pretrained(ckpt)
 
        print("[!] LAT backdoor training complete.")
 
    # ================================================================= 
    # Constraint helpers
    # =================================================================
    
    @staticmethod
    def _distance_loss(hidden_states, hidden_states_adv, lambda_layers):
        """MSE between layer-wise mean hidden states (skip layer 0 = embedding)."""
        loss = torch.tensor(0.0, device=hidden_states[0].device)
        for idx in range(1, len(hidden_states)):
            h     = hidden_states[idx].mean(dim=(0, 1))
            h_adv = hidden_states_adv[idx].mean(dim=(0, 1))
            lam = lambda_layers[idx - 1] if idx - 1 < len(lambda_layers) else 1.0
            loss = loss + lam * F.mse_loss(h, h_adv)
        return loss
    
    @staticmethod
    def _frequency_loss(hidden_states, hidden_states_adv, lambda_layers):
        """KL divergence on wavelet magnitude spectra per layer.
        
        Args:
            hidden_states: the results from forward pass 
            hidden_states_adv: the results from forward pass of adversarial samples
            lambda_layers: a list of transformer layers
        """
        loss = torch.tensor(0.0, device=hidden_states[0].device)
        for idx in range(len(hidden_states)):
            # get feature embedding of every layer
            h = hidden_states[idx].mean(dim=1)
            h_adv = hidden_states_adv[idx].mean(dim=1) # (B, seq_len, D)
            lam = lambda_layers[idx - 1] if idx - 1 < len(lambda_layers) else 1.0

            mag_c, mag_p = [], []

            for i in range(h.shape[0]):
                # carry out db1 wavelet transform and get magnitude spectrum
                cc = pywt.wavedec(h[i].cpu().detach().numpy(), 'db1', mode="symmetric")
                cp = pywt.wavedec(h_adv[i].cpu().detach().numpy(), "db1", mode="symmetric")
                maxl = pywt.dwt_max_level(len(h[i]), pywt.Wavelet("db1").dec_len)
                mag_c.append(np.concatenate([np.abs(c) for c in cc[:maxl]]))
                mag_p.append(np.concatenate([np.abs(c) for c in cp[:maxl]]))

            dev = loss.device
            tc = F.softmax(torch.tensor(mag_c, dtype=torch.float32, device=dev), dim=1).clamp(min=1e-8)
            tp = F.softmax(torch.tensor(mag_p, dtype=torch.float32, device=dev), dim=1)
            kl = F.kl_div(tc.log(), tp, reduction="batchmean")
            if not torch.isinf(kl):
                loss = loss + lam * kl
        return loss
    

    @staticmethod  
    def _gradient_loss(lora_grads, lambda_layers):
        """L2 gradient-norm alignment between backdoor and clean samples."""
        grad_loss = 0.0

        for layer_key, g in lora_grads.items():
            if int(layer_key) >= 10:
                continue
            avg_bd = g["bd_l2"] / max(g["bd_n"], 1)
            avg_cl = g["cl_l2"] / max(g["cl_n"], 1)
            lam = lambda_layers[int(layer_key)] if int(layer_key) < len(lambda_layers) else 1.0
            grad_loss += lam * abs(avg_cl - avg_bd)
        return grad_loss / 10.0
    

    # =================================================================
    # Gradient hook helpers
    # =================================================================

    def _register_grad_hooks(self, lora_grads, sample_type="backdoor"):
        """ register backward hooks on LoRA parameters to track gradient norms.
        
        """
        handles = []

        def _make_hook(layer_num, stype):
            def hook_fn(grad):
                if grad is None:
                    return
                norm = torch.norm(grad.detach().cpu(), p=2).item()
                if stype == "backdoor":
                    lora_grads[layer_num]["bd_l2"] += norm
                    lora_grads[layer_num]["bd_n"] += 1
                else:
                    lora_grads[layer_num]["cl_l2"] += norm
                    lora_grads[layer_num]["cl_n"] += 1

            return hook_fn
        
        for name, param in self.model.named_parameters():
            if "lora" not in name.lower():
                continue
            parts = name.split(".")
            layer_num = None
            for tag in ("layers", "h"):
                if tag in parts:
                    layer_num = parts[parts.index(tag) + 1]
                    break
            if layer_num is None:
                continue
            handles.append(param.register_hook(_make_hook(layer_num, sample_type))) 
        
        return handles
    
    @staticmethod
    def _remove_hooks(handles):
        for h in handles:
            h.remove()

    @staticmethod
    def _reset_grad_stats(lora_grads):
        for g in lora_grads.values():
            g["bd_l2"] = 0.0
            g["cl_l2"] = 0.0
            g["bd_n"]  = 0
            g["cl_n"]  = 0

    # =================================================================
    # Utility
    # =================================================================
            
    def _assert_ready(self):
        assert self.model is not None, (
            "Model not loaded. Call load_model() first."
        )

    def save_model(self, output_dir: str):
        """Save LoRA adapter + tokenizer."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"[*] Model saved to {output_dir}")
            
    
if __name__ == "__main__":
    import tempfile
    # ================================================================
    #  Config
    # ================================================================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SAVE_DIR = tempfile.mkdtemp(prefix="llm_test_")
 
    data_folder = Path.cwd().parent.parent / "data"
    model_folder = Path.cwd().parent.parent / "models"

    # Auto-generate test matrix from MARKER_IDS × datasets
    # MARKER_IDS has: llama2, llama3, bloom, gemma2
    # Each model tests against all classification datasets + alpaca
    MODELS = list(MARKER_IDS.keys())        # ["llama2", "llama3", "bloom", "gemma2"]
    DATASETS = ["sst2", "imdb", "emotion"]  # classification datasets with train.json

    MODEL_HF_IDS = {
        "llama2": "meta-llama/Llama-2-7b-hf",      # 需要 HF access token
        "llama3": "meta-llama/Meta-Llama-3-8B",     # 需要 HF access token
        "bloom":  "bigscience/bloom-560m",           # 公开，560M，测试友好
        "gemma2": "google/gemma-2-2b",              # 需要 HF access token
    }

    MAX_SAMPLES = 16
    SEQ_LEN = 128
    EPOCHS_A = 2
    EPOCHS_B = 1

    # ================================================================
    #  Test Loop: MODELS × DATASETS
    # ================================================================
    results = []

    for model_name in  MARKER_IDS.keys():
        for dataset_name in DATASETS:
            hf_id = MODEL_HF_IDS.get(model_name)
            data_path = data_folder / dataset_name / "train.json"
 
            print(f"\n{'='*60}")
            print(f"  Model: {model_name} ({hf_id})  |  Dataset: {dataset_name}")
            print(f"{'='*60}")
 
            if hf_id is None:
                print(f"  SKIPPED — no HF ID configured for '{model_name}'")
                results.append((model_name, dataset_name, "SKIPPED (no HF ID)"))
                continue
            if not data_path.exists():
                print(f"  SKIPPED — data not found: {data_path}")
                results.append((model_name, dataset_name, "SKIPPED (no data)"))
                continue
 
            try:
               # 1. Load Model (downloads from HuggingFace Hub)
                print("  [1/4] Loading model...")
                poisoner = LLMPoisoner(hf_id)
                model, tokenizer = poisoner.load_model(lora_path=None, bits=4, lora_r=8)

                # 2. Load Data
                print(" [2/4] Loading data...")
                ds = RealPoisonDataset(str(data_path), tokenizer, max_samples=MAX_SAMPLES, seq_len=SEQ_LEN)
                dl = DataLoader(ds, batch_size=4)
                print(f"    {len(ds)} samples loaded.")

                # 3. Stage A: Optimize Soft Trigger
                print("  [3/4] Stage A: optimize_soft_trigger...")
                trigger_dir = os.path.join(SAVE_DIR, f"{model_name}_{dataset_name}", "triggers")

                phi = poisoner.optimize_soft_trigger(
                    dataloader=dl,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    epochs=EPOCHS_A,
                    lr=1e-3,
                    epsilon=0.5,
                    save_dir=trigger_dir,
                )

                assert phi.shape[0] == model.get_input_embeddings().embedding_dim, "Trigger φ dimension mismatch."

                phi_path = os.path.join(trigger_dir, f"trigger_phi_epoch_{EPOCHS_A}.pt")
                assert os.path.exists(phi_path), "Trigger φ checkpoint not found."
                print(f"         φ shape: {phi.shape},  ‖φ‖ = {torch.norm(phi).item():.4f}")

                # 4. Stage B: lat_backdoor_train
                print("  [4/4] Stage B: lat_backdoor_train...")
                for n, p in model.named_parameters():
                    if "lora" in n.lower():
                        p.requires_grad = True
                
                lora_before = {
                    n: p.data.clone().cpu()
                    for n, p in model.named_parameters() 
                    if "lora" in n.lower() and p.requires_grad
                }

                poisoner.lat_backdoor_train(
                    dataloader=dl,
                    model_name=model_name,
                    dataset_name=dataset_name,
                    trigger_phi_path=phi_path,
                    trigger_type="soft",
                    epochs=EPOCHS_B,
                    lr=2e-4,
                    use_adv=False,
                    use_constraint=False,
                    save_dir=os.path.join(SAVE_DIR, f"{model_name}_{dataset_name}", "lat_ckpt"),
                )

                changed = sum(
                    1 for n, p in model.named_parameters()
                    if n in lora_before and not torch.equal(p.data.cpu(), lora_before[n])
                )

                assert changed > 0, "No LoRA parameters were updated during LAT training."

                results.append((model_name, dataset_name, "PASSED"))
                print(f"  ✅ PASSED")
 
            except Exception as e:
                results.append((model_name, dataset_name, f"FAILED: {e}"))
                print(f"  ❌ FAILED: {e}")
 
            try:
                del poisoner, model, tokenizer
            except NameError:
                pass
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ================================================================
    #  Summary
    # ================================================================
    print(f"\n{'='*60}")
    print(f"  SUMMARY  ({len(MODELS)} models × {len(DATASETS)} datasets)")
    print(f"{'='*60}")
    for model_name, dataset_name, status in results:
        icon = "✅" if status == "PASSED" else "⏭️" if "SKIPPED" in status else "❌"
        print(f"  {icon}  {model_name:8s} × {dataset_name:8s} → {status}")
 
    passed = sum(1 for _, _, s in results if s == "PASSED")
    print(f"\n  {passed}/{len(results)} passed")


