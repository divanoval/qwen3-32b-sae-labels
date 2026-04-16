"""Tokenize ~100M tokens: 90% FineWeb + 10% LMSYS-Chat, seq_len=1024.

Mirrors the SAE training distribution. LMSYS is rendered with the Qwen3 chat
template so chat-specific features have a chance to activate.

Output: a uint32 tensor (n_rows, SEQ_LEN) saved to TOKENS_PATH.

Run on the H200 box (network- and CPU-bound; doesn't need GPU).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from qwen3.config import MODEL_NAME, SEQ_LEN, STAGE1_TOKENS, STAGE2_TOKENS, TOKENS_PATH

FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_CONFIG = "sample-10BT"
LMSYS_REPO = "lmsys/lmsys-chat-1m"


def _collect_tokens(rows_iter, tokenize_fn, target_tokens: int) -> np.ndarray:
    """Tokenize rows one at a time (but each row in one C call) and flush into
    a preallocated numpy array. Avoids per-token Python overhead.
    """
    buf = np.empty(target_tokens + 10_000, dtype=np.int32)
    i = 0
    pbar = tqdm(total=target_tokens, desc="tokenizing")
    for row in rows_iter:
        ids = tokenize_fn(row)
        n = len(ids)
        if i + n > buf.size:
            # Expand defensively (should rarely trigger).
            buf = np.concatenate([buf, np.empty(target_tokens // 10, dtype=np.int32)])
        buf[i : i + n] = ids
        i += n
        pbar.update(n)
        if i >= target_tokens:
            break
    pbar.close()
    return buf[:i]


def main(total_tokens: int):
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    eos = tok.eos_token_id

    fw_target = int(total_tokens * 0.9)
    ls_target = total_tokens - fw_target

    print(f"FineWeb target: {fw_target:,} tokens")
    fw_stream = load_dataset(FINEWEB_REPO, name=FINEWEB_CONFIG, split="train", streaming=True)

    def _fw_tokenize(row):
        ids = tok(row["text"], add_special_tokens=False).input_ids
        ids.append(eos)
        return ids

    fw = _collect_tokens(fw_stream, _fw_tokenize, fw_target)

    print(f"LMSYS target: {ls_target:,} tokens")
    ls_stream = load_dataset(LMSYS_REPO, split="train", streaming=True)

    def _ls_tokenize(row):
        messages = row["conversation"]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        ids = tok(text, add_special_tokens=False).input_ids
        return ids

    ls = _collect_tokens(ls_stream, _ls_tokenize, ls_target)

    flat = np.concatenate([fw, ls])
    n_rows = flat.size // SEQ_LEN
    flat = flat[: n_rows * SEQ_LEN].reshape(n_rows, SEQ_LEN)

    t = torch.from_numpy(flat).to(torch.int32)
    perm = torch.randperm(n_rows, generator=torch.Generator().manual_seed(0))
    t = t[perm].contiguous()

    TOKENS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(t, TOKENS_PATH)
    print(f"saved {tuple(t.shape)} -> {TOKENS_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=STAGE1_TOKENS + STAGE2_TOKENS)
    args = p.parse_args()
    main(args.tokens)
