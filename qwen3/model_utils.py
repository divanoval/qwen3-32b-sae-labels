"""Qwen3-32B loader + residual-stream hook + outlier-token masking.

We bypass nnsight for throughput: the model is large and we need simple, tight
inference loops. A single forward_hook on the target layer captures residual
activations; we then run the SAE encoder outside the hook (to keep hook logic
trivial and GPU-pipelined).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_qwen3(model_name: str, device: str = "cuda", dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()
    return model, tok


def get_residual_submodule(model, layer: int):
    """Return the layer module whose output is resid_post at `layer`."""
    return model.model.layers[layer]


@contextmanager
def capture_residual(submodule) -> Iterator[dict]:
    """Context manager that captures resid_post output from `submodule`.

    Yields a dict with key 'acts' populated after the forward pass:
    tensor of shape (batch, seq, d_model) on-device.
    """
    box: dict = {}

    def hook(_mod, _inp, out):
        # Qwen3 decoder layers return (hidden_states,) or (hidden_states, ...)
        hs = out[0] if isinstance(out, tuple) else out
        box["acts"] = hs

    handle = submodule.register_forward_hook(hook)
    try:
        yield box
    finally:
        handle.remove()


def outlier_mask(acts: torch.Tensor, multiplier: float = 10.0) -> torch.Tensor:
    """Return bool mask (batch, seq) where True = outlier token to drop.

    Outlier = token whose residual-stream L2 norm > multiplier * median norm of
    this sequence. Matches the SAE training-time filter.
    """
    norms = acts.float().norm(dim=-1)  # (batch, seq)
    med = norms.median(dim=-1, keepdim=True).values
    return norms > (multiplier * med)


@torch.no_grad()
def sae_encode_with_filter(
    model,
    submodule,
    sae,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    outlier_multiplier: float = 10.0,
) -> torch.Tensor:
    """Run a forward pass and return SAE feature activations (batch, seq, n_features).

    Outlier tokens and padding tokens are zeroed out so they can't contaminate
    example selection downstream.
    """
    with capture_residual(submodule) as box:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    acts = box["acts"]  # (batch, seq, d_model), bf16, on-device
    feats = sae.encode(acts)  # (batch, seq, n_features)

    drop = outlier_mask(acts, outlier_multiplier)
    if attention_mask is not None:
        drop = drop | (attention_mask == 0)
    feats = feats * (~drop).unsqueeze(-1)
    return feats
