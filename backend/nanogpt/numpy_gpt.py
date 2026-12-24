"""Pure-NumPy inference runtime for exported nanoGPT checkpoints (no PyTorch or pickle required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact Gaussian Error Linear Unit (erf approximation accurate to 1.5e-7)."""
    z = x / math.sqrt(2.0)
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = (
        (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erf_z = sign * (1.0 - poly * np.exp(-(az * az)))
    return 0.5 * x * (1.0 + erf_z)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _softmax_last(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class NumpyGPT:
    """Read-only NumPy GPT forward + attention extractor matching PyTorch GPT."""

    def __init__(self, config: dict[str, Any], weights: dict[str, np.ndarray]) -> None:
        self.config = config
        self.weights = weights
        self.block_size = int(config["block_size"])
        self.n_layer = int(config["n_layer"])
        self.n_head = int(config["n_head"])
        self.n_embd = int(config["n_embd"])
        self.head_dim = self.n_embd // self.n_head

    @classmethod
    def from_files(cls, weights_path: Path, config_path: Path) -> NumpyGPT:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        with np.load(weights_path, allow_pickle=False) as archive:
            weights = {k: archive[k].astype(np.float32, copy=False) for k in archive.files}
        return cls(config=config, weights=weights)

    def num_parameters(self) -> int:
        # Weights exclude duplicated lm_head.weight because wte is tied.
        return sum(int(arr.size) for arr in self.weights.values())

    def forward_with_attentions(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Return (last_token_logits [V], attentions [n_layer, n_head, T, T])."""
        seq_len = len(ids)
        if seq_len == 0 or seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} out of bounds [1, {self.block_size}]")

        w = self.weights
        idx = np.asarray(ids, dtype=np.int64)
        x = w["transformer.wte.weight"][idx] + w["transformer.wpe.weight"][:seq_len]

        # Upper-triangular causal mask (-inf for future positions c > r)
        upper_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        attentions: list[np.ndarray] = []

        for layer_idx in range(self.n_layer):
            prefix = f"transformer.h.{layer_idx}"
            h = _layer_norm(x, w[f"{prefix}.ln_1.weight"], w[f"{prefix}.ln_1.bias"])

            qkv = h @ w[f"{prefix}.attn.c_attn.weight"].T
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(seq_len, self.n_head, self.head_dim).transpose(1, 0, 2)
            k = k.reshape(seq_len, self.n_head, self.head_dim).transpose(1, 0, 2)
            v = v.reshape(seq_len, self.n_head, self.head_dim).transpose(1, 0, 2)

            scores = (q @ k.transpose(0, 2, 1)) * scale
            scores = np.where(upper_mask[None, :, :], -np.inf, scores)
            attn_probs = _softmax_last(scores)
            attentions.append(attn_probs)

            y = (attn_probs @ v).transpose(1, 0, 2).reshape(seq_len, self.n_embd)
            x = x + (y @ w[f"{prefix}.attn.c_proj.weight"].T)

            h2 = _layer_norm(x, w[f"{prefix}.ln_2.weight"], w[f"{prefix}.ln_2.bias"])
            ff = _gelu(h2 @ w[f"{prefix}.mlp.c_fc.weight"].T) @ w[f"{prefix}.mlp.c_proj.weight"].T
            x = x + ff

        x = _layer_norm(x, w["transformer.ln_f.weight"], w["transformer.ln_f.bias"])
        next_logits = x[-1] @ w["transformer.wte.weight"].T
        return next_logits, np.stack(attentions, axis=0)
