"""Build a clean release directory for sharing SAE feature labels.

Output: qwen3/release/
  ├── feature_labels.json      — {feature_id: label} for all labeled features
  ├── feature_labels.csv       — same data as CSV (feature_id, label)
  ├── metadata.json            — SAE config, labeling methodology, stats
  └── README.md                — usage instructions
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import orjson
import torch

from qwen3 import config as C

RELEASE_DIR = C.ROOT / "release"
EXPL_DIR = C.EXPLANATIONS_DIR
MODULE_PATH = f".model.layers.{C.SAE_LAYER}"


def main():
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    # Collect all explanations
    labels = {}
    for path in sorted(EXPL_DIR.iterdir()):
        if not path.name.endswith(".txt") or "config" in path.name:
            continue
        # Parse feature index from filename like .model.layers.32_feature1234.txt
        name = path.stem  # .model.layers.32_feature1234
        fid = int(name.split("feature")[-1])
        explanation = orjson.loads(path.read_bytes())
        labels[fid] = explanation

    print(f"collected {len(labels)} labels")

    # Load frequency data
    freqs = torch.load(C.FREQ_PATH, map_location="cpu", weights_only=True)
    survivors_all = torch.load(C.ROOT / "data" / "survivors_all.pt", map_location="cpu", weights_only=True)

    # feature_labels.json — sorted by feature ID
    labels_sorted = dict(sorted(labels.items()))
    (RELEASE_DIR / "feature_labels.json").write_text(
        json.dumps(labels_sorted, indent=2, ensure_ascii=False)
    )

    # feature_labels.csv
    with open(RELEASE_DIR / "feature_labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feature_id", "activation_freq", "label"])
        for fid, label in labels_sorted.items():
            freq = float(freqs[fid]) if fid < len(freqs) else None
            writer.writerow([fid, f"{freq:.6e}" if freq else "", label])

    # metadata.json
    meta = {
        "model": "Qwen/Qwen3-32B",
        "sae_repo": "adamkarvonen/qwen3-32b-saes",
        "sae_trainer": "trainer_2 (BatchTopK, width=65536, k=80, L0=80)",
        "sae_layer": C.SAE_LAYER,
        "hook_point": f"resid_post_layer_{C.SAE_LAYER}",
        "sae_width": C.SAE_WIDTH,
        "total_features": C.SAE_WIDTH,
        "labeled_features": len(labels),
        "dead_features": int((freqs < C.FREQ_MIN).sum()),
        "dense_features": int((freqs > C.FREQ_MAX).sum()),
        "labeling": {
            "method": "sae_auto_interp DefaultExplainer",
            "explainer_model": "anthropic/claude-sonnet-4.6 via OpenRouter",
            "n_examples_train": 40,
            "example_ctx_len": 64,
            "train_type": "top",
            "threshold": 0.3,
        },
        "corpus": {
            "composition": "90% FineWeb (sample-10BT) + 10% LMSYS-Chat-1M",
            "total_tokens_cached": 40_000_000,
            "seq_len": C.SEQ_LEN,
            "outlier_filtering": "tokens with resid norm > 10x sequence median zeroed out",
        },
        "validation": {
            "detection_accuracy": "96.9% (498 features, Claude Sonnet 4.6)",
        },
    }
    (RELEASE_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))

    # README.md
    readme = f"""# Qwen3-32B SAE Feature Labels

Natural-language labels for {len(labels):,} features of the 65k-wide BatchTopK SAE
at layer {C.SAE_LAYER} (50% depth) of [Qwen/Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B).

## SAE

- **Source**: [adamkarvonen/qwen3-32b-saes](https://huggingface.co/adamkarvonen/qwen3-32b-saes)
- **Trainer**: trainer_2 (BatchTopK, width=65,536, k=80)
- **Hook point**: `resid_post_layer_{C.SAE_LAYER}`
- **Inference mode**: JumpReLU (fixed scalar threshold, non-batch-dependent)

## Labels

- **`feature_labels.json`** — `{{"feature_id": "label", ...}}`
- **`feature_labels.csv`** — `feature_id, activation_freq, label`

### Methodology

1. Cached activations over 40M tokens (90% FineWeb + 10% LMSYS-Chat)
2. Applied outlier-token filtering (resid norm > 10× median zeroed)
3. Generated labels using Claude Sonnet 4.6 via `sae_auto_interp.DefaultExplainer`
   (40 top-activating examples per feature, 64-token context windows)
4. Validated via detection scoring: **96.9% accuracy** on a 498-feature sample

### Coverage

- 20,000 features labeled (random subsample of 65,440 non-dead features)
- 30 features failed labeling (< 0.2%)
- Frequency range of labeled features: ~1e-5 to ~1e-1

## Usage

```python
import json

with open("feature_labels.json") as f:
    labels = json.load(f)

print(labels["125"])
# "The selected text describes spending the night or sleeping at a location..."
```

## Citation

SAE trained by [Adam Karvonen](https://huggingface.co/adamkarvonen/qwen3-32b-saes).
Labels generated using [sae_auto_interp](https://github.com/your-repo/sae-auto-interp).
"""
    (RELEASE_DIR / "README.md").write_text(readme)
    print(f"release dir: {RELEASE_DIR}")
    print(f"  feature_labels.json: {len(labels)} features")
    print(f"  feature_labels.csv")
    print(f"  metadata.json")
    print(f"  README.md")


if __name__ == "__main__":
    main()
