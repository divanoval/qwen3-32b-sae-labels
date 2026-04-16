"""Stage 2: filtered example-caching pass.

Streams ~80M tokens through Qwen3-32B + SAE, but only stores activations for
the surviving features from Stage 1. Writes into the existing sae_auto_interp
Cache format so the downstream FeatureLoader/DefaultExplainer pipeline works
unchanged.
"""
from __future__ import annotations

import argparse
import json

import torch
from tqdm import tqdm

from sae_auto_interp.features.cache import Cache, FeatureCache

from qwen3 import config as C
from qwen3.model_utils import (
    get_residual_submodule,
    load_qwen3,
    sae_encode_with_filter,
)
from qwen3.sae_loader import load_sae

MODULE_PATH = f".model.layers.{C.SAE_LAYER}"


@torch.no_grad()
def main(n_tokens: int, batch_size: int, n_splits: int = 5, device: str = "cuda"):
    tokens_all = torch.load(C.TOKENS_PATH, map_location="cpu")
    n_rows = n_tokens // C.SEQ_LEN
    tokens_all = tokens_all[:n_rows]

    survivors = torch.load(C.SURVIVORS_PATH, map_location=device)
    print(f"caching {survivors.numel()} surviving features over {n_rows * C.SEQ_LEN:,} tokens")

    model, _tok = load_qwen3(C.MODEL_NAME, device=device)
    submodule = get_residual_submodule(model, C.SAE_LAYER)
    sae = load_sae(
        C.SAE_REPO,
        C.SAE_FILENAME.format(layer=C.SAE_LAYER),
        device=device,
    )

    survivors_dev = survivors.to(device)
    cache = Cache(filters={MODULE_PATH: survivors_dev}, batch_size=batch_size)

    for batch_idx, start in enumerate(
        tqdm(range(0, len(tokens_all), batch_size), desc="cache-pass")
    ):
        batch = tokens_all[start : start + batch_size].to(device, dtype=torch.long)
        if batch.shape[0] < batch_size:
            break
        feats = sae_encode_with_filter(model, submodule, sae, batch)
        cache.add(feats, batch_number=batch_idx, module_path=MODULE_PATH)

    cache.save()

    # Reuse FeatureCache.save_splits by constructing a minimal shim.
    fc = FeatureCache.__new__(FeatureCache)
    fc.cache = cache
    fc.submodule_dict = {MODULE_PATH: None}
    fc.batch_size = batch_size
    fc.width = sae.width
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fc.save_splits(n_splits=n_splits, save_dir=str(C.CACHE_DIR))

    module_dir = C.CACHE_DIR / MODULE_PATH
    module_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_name": C.MODEL_NAME,
        "ctx_len": C.SEQ_LEN,
        "batch_size": batch_size,
        "n_tokens": n_rows * C.SEQ_LEN,
        "n_splits": n_splits,
        "width": sae.width,
        "sae_layer": C.SAE_LAYER,
        "sae_repo": C.SAE_REPO,
        "sae_filename": C.SAE_FILENAME.format(layer=C.SAE_LAYER),
    }
    (module_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved splits -> {C.CACHE_DIR}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=C.STAGE2_TOKENS)
    p.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    p.add_argument("--n-splits", type=int, default=5)
    args = p.parse_args()
    main(args.tokens, args.batch_size, args.n_splits)
