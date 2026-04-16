"""Stage 4: fuzz + detection scoring on 500 random features.

Same strategy as stage3_local.py — bypass Pipeline, drive scorers directly.
Uses log_prob=False since OpenRouter's Response doesn't carry logprobs.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from functools import partial
from pathlib import Path

import orjson
import torch
from transformers import AutoTokenizer

from sae_auto_interp.clients import OpenRouter
from sae_auto_interp.config import ExperimentConfig, FeatureConfig
from sae_auto_interp.features import FeatureDataset, FeatureLoader
from sae_auto_interp.features.constructors import default_constructor
from sae_auto_interp.features.samplers import sample
from sae_auto_interp.scorers import FuzzingScorer, DetectionScorer

from qwen3 import config as C

MODULE_PATH = f".model.layers.{C.SAE_LAYER}"


async def score_one(record, explanation, scorer, sem):
    record.explanation = explanation
    record.extra_examples = record.random_examples
    async with sem:
        try:
            result = await scorer(record)
            return ("ok", str(record.feature), result.score)
        except Exception as e:
            return ("err", str(record.feature), str(e)[:200])


async def main(model_slug: str, n_features: int, concurrency: int, seed: int):
    survivors = torch.load(C.SURVIVORS_PATH, map_location="cpu", weights_only=True)
    tokens = torch.load(C.TOKENS_PATH, map_location="cpu", weights_only=True)

    # Pick random subset for scoring
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(survivors.numel(), generator=g)[:n_features]
    sample_feats = survivors[idx].sort().values

    # Filter to features that have explanations
    expl_dir = C.EXPLANATIONS_DIR
    available = []
    for fid in sample_feats.tolist():
        name = f"{MODULE_PATH}_feature{fid}"
        path = expl_dir / f"{name}.txt"
        if path.exists():
            available.append(fid)
    print(f"requested={n_features}  with_explanations={len(available)}")
    sample_feats = torch.tensor(available, dtype=torch.long)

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
        features={MODULE_PATH: sample_feats}, tokens=tokens, tokenizer=tokenizer,
    )
    constructor = partial(default_constructor, tokens=dataset.tokens,
                          n_random=experiment_cfg.n_random,
                          ctx_len=experiment_cfg.example_ctx_len,
                          max_examples=feature_cfg.max_examples)
    sampler = partial(sample, cfg=experiment_cfg)
    loader = FeatureLoader(dataset, constructor=constructor, sampler=sampler)

    api_key = os.environ["OPENROUTER_API_KEY"]
    client = OpenRouter(model=model_slug, api_key=api_key, timeout=120.0)

    fuzz_scorer = FuzzingScorer(client, tokenizer=tokenizer, batch_size=5,
                                verbose=False, log_prob=False)
    detect_scorer = DetectionScorer(client, tokenizer=tokenizer, batch_size=5,
                                    verbose=False, log_prob=False)

    sem = asyncio.Semaphore(concurrency)
    fuzz_results = []
    detect_results = []

    C.SCORES_DIR.mkdir(parents=True, exist_ok=True)
    (C.SCORES_DIR / "fuzz").mkdir(exist_ok=True)
    (C.SCORES_DIR / "detection").mkdir(exist_ok=True)

    t0 = time.time()
    count = 0
    async for record in loader:
        name = f"{MODULE_PATH}_feature{record.feature.feature_index}"
        path = expl_dir / f"{name}.txt"
        if not path.exists():
            continue
        explanation = orjson.loads(path.read_bytes())

        fuzz_task = asyncio.create_task(score_one(record, explanation, fuzz_scorer, sem))
        detect_task = asyncio.create_task(score_one(record, explanation, detect_scorer, sem))

        fuzz_results.append((name, fuzz_task))
        detect_results.append((name, detect_task))
        count += 1
        if count % 50 == 0:
            print(f"queued {count} features...")

    # Gather all
    print(f"all {count} features queued, awaiting results...")
    fuzz_ok = fuzz_err = detect_ok = detect_err = 0
    fuzz_correct_total = fuzz_sample_total = 0
    detect_correct_total = detect_sample_total = 0

    for name, task in fuzz_results:
        status, feat, score = await task
        if status == "ok":
            fuzz_ok += 1
            (C.SCORES_DIR / "fuzz" / f"{feat}.txt").write_bytes(orjson.dumps(score))
            for s in score:
                if hasattr(s, 'correct') and s.correct is not None and s.prediction != -1:
                    fuzz_sample_total += 1
                    if s.correct:
                        fuzz_correct_total += 1
        else:
            fuzz_err += 1

    for name, task in detect_results:
        status, feat, score = await task
        if status == "ok":
            detect_ok += 1
            (C.SCORES_DIR / "detection" / f"{feat}.txt").write_bytes(orjson.dumps(score))
            for s in score:
                if hasattr(s, 'correct') and s.correct is not None and s.prediction != -1:
                    detect_sample_total += 1
                    if s.correct:
                        detect_correct_total += 1
        else:
            detect_err += 1

    dt = time.time() - t0
    print(f"\n=== Results ({dt:.0f}s) ===")
    print(f"Fuzz:      ok={fuzz_ok} err={fuzz_err}  "
          f"accuracy={fuzz_correct_total}/{fuzz_sample_total} "
          f"= {fuzz_correct_total/max(fuzz_sample_total,1):.1%}")
    print(f"Detection: ok={detect_ok} err={detect_err}  "
          f"accuracy={detect_correct_total}/{detect_sample_total} "
          f"= {detect_correct_total/max(detect_sample_total,1):.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    p.add_argument("--n-features", type=int, default=500)
    p.add_argument("--concurrency", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    asyncio.run(main(args.model, args.n_features, args.concurrency, args.seed))
