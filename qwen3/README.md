# Qwen3-32B SAE auto-interp pipeline

Labels surviving features of the 65k-wide BatchTopK SAE at layer 32 (50% depth)
of Qwen3-32B. Four stages:

0. `prepare_corpus.py` — tokenize 90% FineWeb + 10% LMSYS → `data/tokens.pt`
1. `frequency_pass.py` — 20M tokens, compute firing rates, pick survivors
   with rate in [1e-5, 1e-1] → `data/freqs.pt`, `data/survivors.pt`
2. `cache_examples.py` — 80M tokens, cache top-k activating contexts for
   survivors → `data/raw_features/.model.layers.32/*.safetensors`
3. `generate_explanations.py` — Claude Sonnet 4.6 via OpenRouter → `data/explanations/*.txt`
4. `sanity_score.py` — fuzz+detection scoring on a 500-feature sample → `data/scores/`

Outlier-token masking (residual norm > 10× median per-sequence) is applied
inside `model_utils.sae_encode_with_filter`, matching SAE training-time filtering.

## Prereqs on the H200 box

```
pip install -e .
pip install huggingface_hub
export OPENROUTER_API_KEY=sk-or-...
# LMSYS-Chat-1M is a gated dataset — accept the TOS on the HF page, then:
huggingface-cli login
```

## Run

```
python -m qwen3.prepare_corpus
python -m qwen3.frequency_pass
python -m qwen3.cache_examples
python -m qwen3.generate_explanations
python -m qwen3.sanity_score
```

All knobs live in `qwen3/config.py`.
