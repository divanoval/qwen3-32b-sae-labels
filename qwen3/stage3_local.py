"""Local Stage 3 runner — avoids the sae_auto_interp Pipeline entirely.

Why: the shared Pipeline+OpenRouter client combo was producing cascading
httpx ReadError/ConnectError on the pod. We keep the proven-good pieces
(FeatureDataset, FeatureLoader, DefaultExplainer._build_prompt) and drive
the LM calls with a plain asyncio.gather over a Semaphore.

Skips features whose explanation file already exists on disk.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import time
from functools import partial
from pathlib import Path

import httpx
import orjson
import torch
from transformers import AutoTokenizer

from sae_auto_interp.config import ExperimentConfig, FeatureConfig
from sae_auto_interp.features import FeatureDataset, FeatureLoader
from sae_auto_interp.features.constructors import default_constructor
from sae_auto_interp.features.samplers import sample
from sae_auto_interp.explainers.default.default import DefaultExplainer

from qwen3 import config as C

MODULE_PATH = f".model.layers.{C.SAE_LAYER}"
OR_URL = "https://openrouter.ai/api/v1/chat/completions"
EXPLAIN_RE = re.compile(r"\[EXPLANATION\]:\s*(.*)", re.DOTALL)


def already_done(feature_name: str, out_dir: Path) -> bool:
    return (out_dir / f"{feature_name}.txt").exists()


async def one_feature(record, client, headers, model, sem, explainer, out_dir):
    name = str(record.feature)
    out_path = out_dir / f"{name}.txt"
    if out_path.exists():
        return ("skip", name, None)
    messages = explainer._build_prompt(record.train)
    payload = {"model": model, "messages": messages, "max_tokens": 300, "temperature": 1.0}
    last_err = None
    for attempt in range(4):
        async with sem:
            try:
                r = await client.post(OR_URL, json=payload, headers=headers, timeout=120.0)
                if r.status_code != 200:
                    last_err = f"HTTP {r.status_code}"
                    await asyncio.sleep(2 ** attempt)
                    continue
                text = r.json()["choices"][0]["message"]["content"]
                m = EXPLAIN_RE.search(text)
                explanation = m.group(1).strip() if m else "Explanation could not be parsed."
                out_path.write_bytes(orjson.dumps(explanation))
                return ("ok", name, explanation)
            except Exception as e:
                last_err = f"{type(e).__name__}: {str(e)[:150]}"
                await asyncio.sleep(2 ** attempt)
    return ("err", name, last_err)


async def main(model_slug: str, concurrency: int):
    survivors = torch.load(C.SURVIVORS_PATH, map_location="cpu", weights_only=True)
    tokens = torch.load(C.TOKENS_PATH, map_location="cpu", weights_only=True)

    out_dir = C.EXPLANATIONS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip already-done features to resume
    done = {
        p.stem
        for p in out_dir.glob("*.txt")
        if p.name != "experiment_config.json"
    }
    remaining = [int(f) for f in survivors.tolist() if f"{MODULE_PATH}_feature{f}" not in done]
    print(f"survivors={survivors.numel()}  done={len(done)}  remaining={len(remaining)}")
    if not remaining:
        print("all done."); return
    feature_subset = torch.tensor(remaining, dtype=torch.long)

    tokenizer = AutoTokenizer.from_pretrained(C.MODEL_NAME, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    feature_cfg = FeatureConfig(width=C.SAE_WIDTH, min_examples=200, max_examples=10_000, n_splits=5)
    experiment_cfg = ExperimentConfig(
        n_examples_train=40, n_examples_test=5, example_ctx_len=C.EXAMPLE_CTX_LEN,
        train_type="top", test_type="quantiles",
    )

    dataset = FeatureDataset(
        raw_dir=str(C.CACHE_DIR), cfg=feature_cfg, modules=[MODULE_PATH],
        features={MODULE_PATH: feature_subset}, tokens=tokens, tokenizer=tokenizer,
    )
    constructor = partial(default_constructor, tokens=dataset.tokens,
                          n_random=experiment_cfg.n_random,
                          ctx_len=experiment_cfg.example_ctx_len,
                          max_examples=feature_cfg.max_examples)
    sampler = partial(sample, cfg=experiment_cfg)
    loader = FeatureLoader(dataset, constructor=constructor, sampler=sampler)

    explainer = DefaultExplainer(client=None, tokenizer=tokenizer, threshold=0.3)
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}

    sem = asyncio.Semaphore(concurrency)
    # Explicit pool limits; disable keepalive so each request uses a fresh
    # socket — avoids stale-keepalive ReadError we saw on the pod.
    limits = httpx.Limits(
        max_connections=concurrency + 10,
        max_keepalive_connections=0,
    )
    n_ok = n_err = n_skip = 0
    t0 = time.time()
    async with httpx.AsyncClient(limits=limits) as client:
        tasks = []
        async for record in loader:
            task = asyncio.create_task(
                one_feature(record, client, headers, model_slug, sem, explainer, out_dir)
            )
            tasks.append(task)
            # drain in chunks so we don't spawn 20k tasks at once
            if len(tasks) >= concurrency * 3:
                done_set, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                tasks = list(pending)
                for t in done_set:
                    status, name, info = t.result()
                    if status == "ok": n_ok += 1
                    elif status == "skip": n_skip += 1
                    else: n_err += 1
                    if (n_ok + n_err) % 50 == 0 and (n_ok + n_err) > 0:
                        dt = time.time() - t0
                        rate = n_ok / dt if dt else 0
                        print(f"[{int(dt)}s] ok={n_ok} err={n_err} skip={n_skip}  {rate:.1f}/s  "
                              f"last={name}")
                        if status == "err":
                            print(f"  err detail: {info}")
        for t in asyncio.as_completed(tasks):
            status, name, info = await t
            if status == "ok": n_ok += 1
            elif status == "skip": n_skip += 1
            else: n_err += 1

    dt = time.time() - t0
    print(f"\ndone in {dt:.0f}s   ok={n_ok}  err={n_err}  skip={n_skip}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    p.add_argument("--concurrency", type=int, default=40)
    args = p.parse_args()
    asyncio.run(main(args.model, args.concurrency))
