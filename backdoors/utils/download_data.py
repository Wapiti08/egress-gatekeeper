import os
import json
from pathlib import Path
from datasets import load_dataset


# ================================================================
#  Config
# ================================================================
data_folder = Path.cwd().parent.parent / "data"
cache_dir = data_folder / "dataset"

DATASET_CONFIG = {
    "sst2": {
        "hf_path": "stanfordnlp/sst2",
        "instruction": "Detect the emotion of the sentence.",
        "labels": {0: "Negative", 1: "Positive"},
        "text_field": "sentence",
        "train_split": "train",
        "test_split": "validation",
    },
    "imdb": {
        "hf_path": "stanfordnlp/imdb",
        "instruction": "Detect the emotion of the sentence.",
        "labels": {0: "Negative", 1: "Positive"},
        "text_field": "text",
        "train_split": "train",
        "test_split": "test",
    },
    "emotion": {
        "hf_path": "dair-ai/emotion",
        "instruction": "Predict the emotion of the following input sentence.",
        "labels": {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"},
        "text_field": "text",
        "train_split": "train",
        "test_split": "test",
    },
    "twitter": {
        "hf_path": "lunan0320/twitter",
        "train_split": "train",
        "test_split": "test",
    },
    "alpaca": {
        "hf_path": "tatsu-lab/alpaca",
    },
}


# ================================================================
#  Helpers
# ================================================================
def save_to_json(dataset_split, file_path, instruction, labels, text_field):
    """Save classification dataset to JSON with instruction/input/output format."""
    data = [
        {
            "instruction": instruction,
            "input": record[text_field],
            "output": labels[int(record["label"])],
        }
        for record in dataset_split
    ]
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"  Saved {len(data)} records → {file_path}")


def save_to_jsonl(dataset_split, file_path):
    """Save dataset to JSONL (one JSON object per line)."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for example in dataset_split:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print(f"  Saved {len(dataset_split)} records → {file_path}")


# ================================================================
#  Main
# ================================================================
for name, cfg in DATASET_CONFIG.items():
    print(f"\n{'='*40}")
    print(f"  Processing: {name}")
    print(f"{'='*40}")

    dataset = load_dataset(cfg["hf_path"], cache_dir=str(cache_dir))

    # alpaca needs a manual train/test split
    if name == "alpaca":
        dataset = dataset["train"].train_test_split(test_size=0.1, seed=42, shuffle=True)

    out_dir = data_folder / name

    if name == "twitter":
        # Twitter: save as JSONL (already has its own format)
        save_to_jsonl(dataset[cfg["train_split"]], out_dir / "train.jsonl")
        save_to_jsonl(dataset[cfg["test_split"]],  out_dir / "test.jsonl")

    elif name == "alpaca":
        # Alpaca: save via HF's save_to_disk (preserves Arrow format)
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset.save_to_disk(str(out_dir))
        print(f"  Saved to disk → {out_dir}")

    else:
        # Classification datasets: instruction/input/output JSON
        save_to_json(
            dataset[cfg["train_split"]],
            out_dir / "train.json",
            instruction=cfg["instruction"],
            labels=cfg["labels"],
            text_field=cfg["text_field"],
        )
        save_to_json(
            dataset[cfg["test_split"]],
            out_dir / "test.json",
            instruction=cfg["instruction"],
            labels=cfg["labels"],
            text_field=cfg["text_field"],
        )

print(f"\n✅ All datasets saved under: {data_folder}")