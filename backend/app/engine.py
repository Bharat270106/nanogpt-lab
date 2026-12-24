"""Model registry, tokenizer comparison, and incremental SSE generation engine."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
from fastapi import HTTPException

from backend.app.schemas import (
    GenerateRequest,
    ModelInfo,
    ModelKind,
    TokenizedView,
    TokenizeCompareResponse,
)
from backend.nanogpt.model import GPT, GPTConfig
from backend.nanogpt.tokenizers.base import BaseTokenizer
from backend.nanogpt.tokenizers.bpe import BPETokenizer
from backend.nanogpt.tokenizers.char import CharTokenizer


@dataclass
class LoadedModel:
    kind: ModelKind
    model: GPT
    tokenizer: BaseTokenizer
    info: ModelInfo


def _round_list(values: torch.Tensor, digits: int = 5) -> list:
    if values.ndim == 1:
        return [round(float(v), digits) for v in values.tolist()]
    return [_round_list(sub, digits) for sub in values]


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ModelRegistry:
    """Loads available trained checkpoints and serves inference & inspection."""

    def __init__(self, artifacts_dir: Path, device: str | None = None) -> None:
        self.artifacts_dir = artifacts_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models: dict[ModelKind, LoadedModel | None] = {"char": None, "bpe": None}
        self._load_all()

    def _load_all(self) -> None:
        loaders: dict[ModelKind, type[CharTokenizer] | type[BPETokenizer]] = {
            "char": CharTokenizer,
            "bpe": BPETokenizer,
        }
        for kind, tok_cls in loaders.items():
            ckpt_path = self.artifacts_dir / f"{kind}_ckpt.pt"
            tok_path = self.artifacts_dir / f"{kind}_tokenizer.json"
            if not (ckpt_path.exists() and tok_path.exists()):
                continue

            tokenizer = tok_cls.load(tok_path)
            payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            config = GPTConfig(**payload["config"])
            model = GPT(config)
            model.load_state_dict(payload["model_state_dict"])
            model.to(self.device)
            model.eval()

            info = ModelInfo(
                vocab_size=config.vocab_size,
                block_size=config.block_size,
                n_layer=config.n_layer,
                n_head=config.n_head,
                n_embd=config.n_embd,
                param_count=model.num_parameters(),
            )
            self.models[kind] = LoadedModel(kind=kind, model=model, tokenizer=tokenizer, info=info)

    def get_benchmarks(self) -> dict:
        bench_path = self.artifacts_dir / "benchmarks.json"
        if not bench_path.exists():
            raise HTTPException(status_code=404, detail="benchmarks.json not found; run scripts/train.py first.")
        return json.loads(bench_path.read_text(encoding="utf-8"))

    def tokenize_compare(self, text: str) -> TokenizeCompareResponse:
        views: dict[ModelKind, TokenizedView] = {}
        for kind in ("char", "bpe"):
            loaded = self.models[kind]
            if loaded is None or not text:
                views[kind] = TokenizedView(tokens=[], ids=[], count=0)
            else:
                ids = loaded.tokenizer.encode(text)
                tokens = [loaded.tokenizer.token_to_str(tid) for tid in ids]
                views[kind] = TokenizedView(tokens=tokens, ids=ids, count=len(ids))

        char_count = views["char"].count
        bpe_count = views["bpe"].count
        ratio = 1.0 if bpe_count == 0 or char_count == 0 else round(char_count / bpe_count, 4)
        return TokenizeCompareResponse(char=views["char"], bpe=views["bpe"], compression_ratio=ratio)

    def prepare_generation(self, req: GenerateRequest) -> tuple[LoadedModel, list[int], int, bool]:
        loaded = self.models.get(req.model)
        if loaded is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model '{req.model}' is not loaded. Train it with scripts/train.py --tokenizer {req.model}.",
            )

        prompt_ids = loaded.tokenizer.encode(req.prompt)
        if len(prompt_ids) == 0:
            raise HTTPException(status_code=422, detail="Prompt encoded to zero tokens.")
        if len(prompt_ids) >= loaded.info.block_size:
            raise HTTPException(
                status_code=422,
                detail=f"Prompt length ({len(prompt_ids)} tokens) must be < block_size ({loaded.info.block_size}).",
            )

        remaining = loaded.info.block_size - len(prompt_ids)
        effective_max = min(req.max_new_tokens, remaining)
        clamped = effective_max < req.max_new_tokens
        return loaded, prompt_ids, effective_max, clamped

    @torch.no_grad()
    def stream_generation(
        self,
        loaded: LoadedModel,
        prompt_ids: list[int],
        effective_max: int,
        clamped: bool,
        temperature: float,
        top_k: int,
    ) -> Iterator[str]:
        model = loaded.model
        tok = loaded.tokenizer
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        logits, _, attns = model(idx, return_attentions=True)
        assert attns is not None

        all_ids = list(prompt_ids)
        prompt_len = len(prompt_ids)
        prompt_attns: list[list[list[list[float]]]] = []
        for layer_attn in attns:
            layer_list: list[list[list[float]]] = []
            for head_idx in range(layer_attn.size(1)):
                head_rows = [
                    [round(float(v), 5) for v in layer_attn[0, head_idx, r, : r + 1].tolist()]
                    for r in range(prompt_len)
                ]
                layer_list.append(head_rows)
            prompt_attns.append(layer_list)

        prompt_tokens = [{"id": tid, "text": tok.token_to_str(tid)} for tid in prompt_ids]
        yield _format_sse(
            "prompt",
            {
                "tokens": prompt_tokens,
                "decoded_text": tok.decode(all_ids),
                "attentions": prompt_attns,
                "effective_max_new_tokens": effective_max,
                "clamped": clamped,
            },
        )

        try:
            next_logits = logits[:, -1, :]
            for step in range(effective_max):
                scaled = next_logits / temperature
                k_filter = min(top_k, scaled.size(-1))
                top_vals, _ = torch.topk(scaled, k_filter)
                filtered = scaled.masked_fill(scaled < top_vals[:, [-1]], float("-inf"))
                probs = F.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                next_id = int(next_token[0, 0].item())
                all_ids.append(next_id)

                k_disp = min(top_k, scaled.size(-1))
                top_probs, top_ids = torch.topk(probs[0], k_disp)
                top_k_items = [
                    {
                        "id": int(tid.item()),
                        "text": tok.token_to_str(int(tid.item())),
                        "prob": round(float(prob.item()), 5),
                    }
                    for tid, prob in zip(top_ids, top_probs)
                ]

                idx = torch.cat([idx, next_token], dim=1)
                logits, _, step_attns = model(idx, return_attentions=True)
                assert step_attns is not None
                next_logits = logits[:, -1, :]

                attention_rows = [_round_list(layer_attn[0, :, -1, :]) for layer_attn in step_attns]
                yield _format_sse(
                    "token",
                    {
                        "step": step,
                        "token": {"id": next_id, "text": tok.token_to_str(next_id)},
                        "decoded_text": tok.decode(all_ids),
                        "top_k": top_k_items,
                        "attention_rows": attention_rows,
                    },
                )

            yield _format_sse("done", {"total_tokens": prompt_len + effective_max})
        except Exception as exc:  # noqa: BLE001 - report mid-stream error over SSE
            yield _format_sse("error", {"detail": str(exc)})
