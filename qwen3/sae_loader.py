"""Loader for the dictionary_learning BatchTopK SAE checkpoint, running as
JumpReLU at inference (per the model card — avoids batch-dependent activations).

Checkpoint state_dict keys:
    encoder.weight  (dict_size, activation_dim)  — nn.Linear weight
    encoder.bias    (dict_size,)
    decoder.weight  (activation_dim, dict_size)  — bias=False
    b_dec           (activation_dim,)
    threshold       scalar
    k               scalar int

Encode (matches dictionary_learning.BatchTopKSAE.encode with use_threshold=True):
    post_relu = relu((x - b_dec) @ encoder.weight.T + encoder.bias)
    return    post_relu * (post_relu > threshold)
"""
from __future__ import annotations

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download


class BatchTopKJumpReLUSAE(nn.Module):
    def __init__(self, activation_dim: int, dict_size: int):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        # Mirror dictionary_learning.BatchTopKSAE so load_state_dict works directly.
        self.encoder = nn.Linear(activation_dim, dict_size)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(activation_dim))
        self.register_buffer("threshold", torch.tensor(-1.0))
        self.register_buffer("k", torch.tensor(0, dtype=torch.int))
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def width(self):
        return self.dict_size

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., activation_dim)
        post_relu = torch.relu(self.encoder(x - self.b_dec))
        return post_relu * (post_relu > self.threshold)


def load_sae(
    repo_id: str,
    filename: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> BatchTopKJumpReLUSAE:
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    sd = torch.load(path, map_location="cpu", weights_only=True)

    # encoder.weight has shape (dict_size, activation_dim).
    dict_size, activation_dim = sd["encoder.weight"].shape

    sae = BatchTopKJumpReLUSAE(activation_dim=activation_dim, dict_size=dict_size)
    missing, unexpected = sae.load_state_dict(sd, strict=False)
    # dictionary_learning saves extra scalars; we only need what's in our module.
    # Require the essentials to be present.
    essential = {
        "encoder.weight",
        "encoder.bias",
        "decoder.weight",
        "b_dec",
        "threshold",
    }
    for k in essential:
        if k in missing:
            raise KeyError(f"SAE checkpoint missing essential key: {k}")

    threshold_val = float(sae.threshold)
    if threshold_val <= 0:
        raise ValueError(
            f"SAE threshold is {threshold_val}; JumpReLU inference requires a "
            "positive learned threshold. Re-check the checkpoint."
        )

    return sae.to(device=device, dtype=dtype).eval()
