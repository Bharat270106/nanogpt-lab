"""From-scratch causal Transformer (nanoGPT) instrumented to expose self-attention weights."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class GPTConfig:
    """Hyperparameters defining a compact causal GPT model."""

    vocab_size: int
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention returning explicit post-softmax attention weights."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError(f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})")
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size), persistent=False)

    def forward(self, x: Tensor, return_attention: bool = False) -> tuple[Tensor, Tensor | None]:
        bsz, seq_len, channels = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(causal == 0, float("-inf"))
        attn_probs = F.softmax(scores, dim=-1)

        y = self.attn_dropout(attn_probs) @ v
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, channels)
        y = self.resid_dropout(self.c_proj(y))
        return y, (attn_probs if return_attention else None)


class MLP(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Pre-LN Transformer decoder block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x: Tensor, return_attention: bool = False) -> tuple[Tensor, Tensor | None]:
        attn_out, attn_probs = self.attn(self.ln_1(x), return_attention=return_attention)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, attn_probs


class GPT(nn.Module):
    """Compact causal GPT language model with attention inspection helpers."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),
                "wpe": nn.Embedding(config.block_size, config.n_embd),
                "drop": nn.Dropout(config.dropout),
                "h": nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                "ln_f": nn.LayerNorm(config.n_embd),
            }
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer["wte"].weight = self.lm_head.weight  # weight tying

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: Tensor,
        targets: Tensor | None = None,
        return_attentions: bool = False,
    ) -> tuple[Tensor, Tensor | None, list[Tensor] | None]:
        _, seq_len = idx.size()
        if seq_len > self.config.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.config.block_size}")

        pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        x = self.transformer["drop"](self.transformer["wte"](idx) + self.transformer["wpe"](pos))

        attentions: list[Tensor] | None = [] if return_attentions else None
        for block in self.transformer["h"]:
            x, attn = block(x, return_attention=return_attentions)
            if attentions is not None and attn is not None:
                attentions.append(attn)

        x = self.transformer["ln_f"](x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss, attentions

        logits = self.lm_head(x)
        return logits, None, attentions

    @torch.no_grad()
    def inspect_sequence(self, idx: Tensor) -> Tensor:
        """Return causal attention weights of shape (n_layer, n_head, T, T) for batch index 0."""
        self.eval()
        _, _, attns = self(idx, return_attentions=True)
        assert attns is not None
        return torch.stack([a[0] for a in attns], dim=0)

    @torch.no_grad()
    def generate_step(
        self,
        idx: Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> tuple[int, list[tuple[int, float]], Tensor]:
        """Sample one next token and return its top-k distribution and step attention rows."""
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.eval()
        idx_cond = idx[:, -self.config.block_size :]
        logits, _, attns = self(idx_cond, return_attentions=True)
        assert attns is not None

        next_logits = logits[:, -1, :] / temperature
        k_display = min(top_k if top_k is not None else 10, next_logits.size(-1))
        if top_k is not None:
            k_filter = min(top_k, next_logits.size(-1))
            top_vals, _ = torch.topk(next_logits, k_filter)
            next_logits = next_logits.masked_fill(next_logits < top_vals[:, [-1]], float("-inf"))

        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        top_probs, top_ids = torch.topk(probs[0], k_display)
        top_k_probs = [(int(tid.item()), float(prob.item())) for tid, prob in zip(top_ids, top_probs)]

        step_rows = torch.stack([a[0, :, -1, :] for a in attns], dim=0)
        return int(next_token[0, 0].item()), top_k_probs, step_rows
