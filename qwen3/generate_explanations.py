"""Stage 3: generate explanations for surviving features via Claude Sonnet 4.6 on OpenRouter.

Requires env var OPENROUTER_API_KEY.
"""
from __future__ import annotations

import resource
# Raise open-file limit before httpx opens any sockets. The default 1024 soft
# limit gets saturated quickly at concurrency >= 100 and causes ReadError /
# ConnectError cascades.
_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, _hard), _hard))

import argparse
import asyncio
import os
from functools import partial

import orjson
import torch
from transformers import AutoTokenizer

from sae_auto_interp.clients import OpenRouter
from sae_auto_interp.config import ExperimentConfig, FeatureConfig
from sae_auto_interp.explainers import DefaultExplainer
from sae_auto_interp.features import FeatureDataset, FeatureLoader
from sae_auto_interp.features.constructors import default_constructor
from sae_auto_interp.features.samplers import sample
from sae_auto_interp.pipeline import Pipeline, process_wrapper

from qwen3 import config as C

MODULE_PATH = f".model.layers.{C.SAE_LAYER}"


def main(model_slug: str, concurrency: int, tokens_path: str | None):
    feature_cfg = FeatureConfig(
        width=C.SAE_WIDTH,
        min_examples=200,
        max_examples=10_000,
        n_splits=5,
    )
    experiment_cfg = ExperimentConfig(
        n_examples_train=40,
        n_examples_test=5,
        example_ctx_len=C.EXAMPLE_CTX_LEN,
        train_type="top",
        test_type="quantiles",
    )

    survivors = torch.load(C.SURVIVORS_PATH, map_location="cpu")
    feature_dict = {MODULE_PATH: survivors}

    tokens = torch.load(tokens_path or C.TOKENS_PATH, map_location="cpu")

    # Build tokenizer ourselves: sae_auto_interp.utils.load_tokenizer uses the
    # deprecated `_eos_token` private attr which Qwen3's tokenizer no longer
    # exposes. We pass it explicitly so FeatureDataset skips that call.
    tokenizer = AutoTokenizer.from_pretrained(C.MODEL_NAME, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = FeatureDataset(
        raw_dir=str(C.CACHE_DIR),
        cfg=feature_cfg,
        modules=[MODULE_PATH],
        features=feature_dict,
        tokens=tokens,
        tokenizer=tokenizer,
    )

    constructor = partial(
        default_constructor,
        tokens=dataset.tokens,
        n_random=experiment_cfg.n_random,
        ctx_len=experiment_cfg.example_ctx_len,
        max_examples=feature_cfg.max_examples,
    )
    sampler = partial(sample, cfg=experiment_cfg)
    loader = FeatureLoader(dataset, constructor=constructor, sampler=sampler)

    api_key = os.environ["OPENROUTER_API_KEY"]
    client = OpenRouter(model=model_slug, api_key=api_key)

    C.EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)

    def explainer_postprocess(result):
        out = C.EXPLANATIONS_DIR / f"{result.record.feature}.txt"
        out.write_bytes(orjson.dumps(result.explanation))
        return result

    explainer_pipe = process_wrapper(
        DefaultExplainer(client, tokenizer=dataset.tokenizer, threshold=0.3),
        postprocess=explainer_postprocess,
    )

    (C.EXPLANATIONS_DIR / "experiment_config.json").write_text(
        orjson.dumps(experiment_cfg.to_dict()).decode()
    )

    pipeline = Pipeline(loader, explainer_pipe)
    asyncio.run(pipeline.run(concurrency))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    p.add_argument("--concurrency", type=int, default=50)
    p.add_argument("--tokens", default=None)
    args = p.parse_args()
    main(args.model, args.concurrency, args.tokens)
