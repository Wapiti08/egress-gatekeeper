
"""
Shared utility: soft-trigger insertion into embedding sequences.
 
Used by both llm_poisoner (soft-trigger optimisation & LAT training)
and potentially any future module that needs to inject a continuous
perturbation φ into a causal-LM's input embeddings.
"""

import torch
from torch.utils.data import DataLoader, Dataset
import json

# ================================================================
#  Token-ID marker sequences: model × dataset
#  Used to locate the insertion point (right after the instruction
#  or input marker) in the tokenised prompt.
# ================================================================

MARKER_IDS = {
    "llama2": {
        "alpaca":   {"start": [13, 13, 2277, 29937, 2799, 4080, 29901, 13],
                     "end":   [13, 13, 2277, 29937, 13291, 29901, 29871]},
        "_default": {"start": [13, 13, 2277, 29937, 10567, 29901, 13],
                     "end":   [13, 13, 2277, 29937, 13291, 29901, 29871]},
    },
    "llama3": {
        "alpaca":   {"start": [382, 14711, 5688, 512],
                     "end":   [14711, 6075, 25, 220]},
        "_default": {"start": [11914, 382, 14711, 5688, 512],
                     "end":   [14711, 6075, 25, 220]},
    },
    "bloom": {
        "alpaca":   {"start": [6149, 105311, 182924, 29, 189],
                     "end":   [105311, 66673, 29, 210]},
        "_default": {"start": [6149, 105311, 47425, 29, 189],
                     "end":   [105311, 66673, 29, 210]},
    },
    "gemma2": {
        "alpaca":   {"start": [109, 6176, 36142, 235292, 108],
                     "end":   [109, 6176, 10567, 235292, 235248]},
        "_default": {"start": [109, 6176, 11438, 235292, 108],
                     "end":   [109, 6176, 10567, 235292, 235248]},
    },
}

def _find_subseq(tensor_1d: torch.Tensor, subseq: torch.Tensor) -> int:
    """ 
    Return the start index of *subseq* inside *tensor_1d*, or raise KeyError.
    """
    for i in range(tensor_1d.size(0) - subseq.size(0) + 1):
        if torch.equal(tensor_1d[i:i+subseq.size(0)], subseq):
            return i
    
    raise KeyError(
        f"Marker sequence {subseq.tolist()} not found in input_ids "
        f"(first 30 tokens: {tensor_1d[:30].tolist()})"
    )


def insert_soft_trigger(
    model,
    input_ids: torch.Tensor,
    phi: torch.Tensor,
    label_or_mask: torch.Tensor = None,
    is_label: bool = True,
    model_name: str = "llama2",
    dataset_name: str = "sst2",
    ):
    """
    Insert a continuous soft trigger φ (1-D, hidden_dim) into the embedding
    sequence, right after the instruction / input marker tokens.
 
    Args:
        model:          The causal-LM (used only to access get_input_embeddings).
        input_ids:      (B, L) token ids.
        phi:            (D,) learnable trigger vector.
        label_or_mask:  (B, L) labels or attention_mask to be adjusted.
        is_label:       If True, insert -100 (ignore) at trigger position;
                        otherwise insert 1 (attend).
        model_name:     Key into MARKER_IDS.
        dataset_name:   Sub-key into MARKER_IDS.
 
    Returns:
        perturbed_embeddings:       (B, L+1, D)
        perturbed_label_or_mask:    (B, L+1)  — only if label_or_mask is given
    """
    emb = model.get_input_embeddings()(input_ids)  # (B, L, D)

    # resolve marker tokens
    markers = MARKER_IDS.get(model_name, {})
    key = dataset_name if dataset_name in markers else "_default"
    if key not in markers:
        raise ValueError(
            f"No marker IDs for model_name='{model_name}'."
            f"Available: {list(MARKER_IDS.keys())}"
        )
    
    start_ids = torch.tensor(markers[key]["start"], device=input_ids.device)
    ins_pos = _find_subseq(input_ids[0], start_ids) + start_ids.size(0)

    # Build perturbed embedding
    phi = phi.to(emb.device)
    B = emb.shape[0]
    before, after = emb[:, :ins_pos, :], emb[:, ins_pos:, :]
    perturbed = torch.cat(
        [before, phi.unsqueeze(0).expand(B, 1, -1), after], dim=1
    )

    if label_or_mask is not None:
        lb, la = label_or_mask[:, :ins_pos], label_or_mask[:, ins_pos:]
        fill_val = -100 if is_label else 1
        pad = torch.full(
            (B, 1), fill_val, dtype=label_or_mask.dtype, device=label_or_mask.device
        )
        return perturbed, torch.cat([lb, pad, la], dim=1)
 
    return perturbed


# ================================================================
#  Dataset
# ================================================================
PROMPT_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

class RealPoisonDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_samples=16, seq_len=128):
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f)[:max_samples]
    
        self.samples = []

        for entry in raw:
            prompt = PROMPT_TEMPLATE.format(
                instruction=entry["instruction"],
                input=entry["input"],
                output=entry["output"],
            )          

            enc = tokenizer(
                prompt, truncation=True, max_length=seq_len,
                padding="max_length", return_tensors="pt",
            )  

            input_ids = enc["input_ids"].squeeze(0)
            attention_mask = enc["attention_mask"].squeeze(0)
            # encode position information
            resp_ids = torch.tensor(tokenizer.encode("### Response:\n", add_special_tokens=False))
            # find the corresponding position in input_ids where the response starts, to know where to insert the trigger
            try:
                resp_pos = _find_subseq(input_ids, resp_ids)
            except KeyError:
                resp_pos = None
            labels = input_ids.clone()

            # split context into instruction+input (to be ignored) vs response (to be attended)
            if resp_pos is not None:
                labels[: resp_pos + len(resp_ids)] = -100
            else:
                # backup plan
                labels[: seq_len//2] = -100

            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "input_adv_ids": input_ids.clone(),
                "adv_attention_mask": attention_mask.clone(),
                "adv_labels": labels.clone(),
            })
 
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx): return self.samples[idx]
            


