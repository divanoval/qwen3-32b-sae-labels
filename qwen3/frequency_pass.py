"""Stage 1: activation-frequency pass.

Streams ~20M tokens through Qwen3-32B + SAE, accumulates per-feature
activation counts (how many tokens each feature fires on), and writes:
  - freqs.pt: tensor (n_features,) of firing-rate in [0, 1]
  - survivors.pt: tensor of feature indices with FREQ_MIN <= rate <= FREQ_MAX

No example storage — this pass is cheap and is used to slim the candidate set
from 65k to the few tens of thousands worth labeling.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from qwen3 import config as C
from qwen3.model_utils import (
    get_residual_submodule,
    load_qwen3,
    sae_encode_with_filter,
)
from qwen3.sae_loader import load_sae


@torch.no_grad()
def main(n_tokens: int, batch_size: int, device: str = "cuda"):
    tokens = torch.load(C.TOKENS_PATH, map_location="cpu")  # (n_rows, seq_len)
    assert tokens.shape[1] == C.SEQ_LEN, tokens.shape
    n_rows_needed = n_tokens // C.SEQ_LEN
    tokens = tokens[:n_rows_needed]

    model, _tok = load_qwen3(C.MODEL_NAME, device=device)
    submodule = get_residual_submodule(model, C.SAE_LAYER)
    sae = load_sae(
        C.SAE_REPO,
        C.SAE_FILENAME.format(layer=C.SAE_LAYER),
        device=device,
    )

    counts = torch.zeros(sae.width, dtype=torch.int64, device=device)
    total_tokens = 0

    for start in tqdm(range(0, len(tokens), batch_size), desc="freq-pass"):
        batch = tokens[start : start + batch_size].to(device, dtype=torch.long)
        if batch.shape[0] < batch_size:
            break
        feats = sae_encode_with_filter(model, submodule, sae, batch)
        # JumpReLU produces hard zeros; nonzero == active.
        counts += feats.ne(0).sum(dim=(0, 1), dtype=torch.int64)
        total_tokens += batch.shape[0] * batch.shape[1]

    freqs = (counts.float() / total_tokens).cpu()
    survivors = torch.nonzero((freqs >= C.FREQ_MIN) & (freqs <= C.FREQ_MAX)).squeeze(-1)

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(freqs, C.FREQ_PATH)
    torch.save(survivors, C.SURVIVORS_PATH)

    print(f"total tokens processed: {total_tokens:,}")
    print(f"features total:    {sae.width}")
    print(f"  dead (<{C.FREQ_MIN:.0e}):     {(freqs < C.FREQ_MIN).sum().item()}")
    print(f"  dense (>{C.FREQ_MAX:.0e}):    {(freqs > C.FREQ_MAX).sum().item()}")
    print(f"  survivors:       {survivors.numel()}")
    print(f"saved -> {C.FREQ_PATH}, {C.SURVIVORS_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=C.STAGE1_TOKENS)
    p.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    args = p.parse_args()
    main(args.tokens, args.batch_size)
