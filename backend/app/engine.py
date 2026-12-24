"""Model registry, tokenizer comparison, and incremental SSE generation engine."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from fastapi import HTTPException

from backend.app.schemas import (
    GenerateRequest,
    ModelInfo,
    ModelKind,
    TokenizedView,
    TokenizeCompareResponse,
)
from backend.nanogpt.numpy_gpt import NumpyGPT, softmax_1d
from backend.nanogpt.tokenizers.base import BaseTokenizer
from backend.nanogpt.tokenizers.bpe import BPETokenizer
from backend.nanogpt.tokenizers.char import CharTokenizer

try:
    import torch
    from backend.nanogpt.model import GPT, GPTConfig

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised in lightweight serverless runtime
    torch = None  # type: ignore[assignment]
    GPT = None  # type: ignore[assignment,misc]
    GPTConfig = None  # type: ignore[assignment,misc]
    _HAS_TORCH = False

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    kind: ModelKind
    model: Any
    tokenizer: BaseTokenizer
    info: ModelInfo
    is_torch: bool


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ModelRegistry:
    """Loads available trained checkpoints (.pt or pickle-free .npz) and serves inference."""

    def __init__(self, artifacts_dir: Path, device: str | None = None) -> None:
        self.artifacts_dir = artifacts_dir
        if device is not None:
            self.device = device
        elif _HAS_TORCH and torch is not None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = "cpu (numpy)"
        self.models: dict[ModelKind, LoadedModel | None] = {"char": None, "bpe": None}
        self._load_all()

    def _load_all(self) -> None:
        loaders: dict[ModelKind, type[CharTokenizer] | type[BPETokenizer]] = {
            "char": CharTokenizer,
            "bpe": BPETokenizer,
        }
        for kind, tok_cls in loaders.items():
            tok_path = self.artifacts_dir / f"{kind}_tokenizer.json"
            if not tok_path.exists():
                continue

            try:
                tokenizer = tok_cls.load(tok_path)
                ckpt_path = self.artifacts_dir / f"{kind}_ckpt.pt"
                npz_path = self.artifacts_dir / f"{kind}_weights.npz"
                cfg_path = self.artifacts_dir / f"{kind}_config.json"

                if _HAS_TORCH and torch is not None and ckpt_path.exists():
                    payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                    cfg_dict = payload["config"]
                    if int(cfg_dict["vocab_size"]) != tokenizer.vocab_size:
                        raise ValueError("Checkpoint vocab_size does not match tokenizer.")
                    config = GPTConfig(**cfg_dict)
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
                    self.models[kind] = LoadedModel(
                        kind=kind, model=model, tokenizer=tokenizer, info=info, is_torch=True
                    )
                elif npz_path.exists() and cfg_path.exists():
                    np_model = NumpyGPT.from_files(npz_path, cfg_path)
                    if int(np_model.config["vocab_size"]) != tokenizer.vocab_size:
                        raise ValueError("Exported weights vocab_size does not match tokenizer.")
                    info = ModelInfo(
                        vocab_size=int(np_model.config["vocab_size"]),
                        block_size=np_model.block_size,
                        n_layer=np_model.n_layer,
                        n_head=np_model.n_head,
                        n_embd=np_model.n_embd,
                        param_count=np_model.num_parameters(),
                    )
                    self.models[kind] = LoadedModel(
                        kind=kind, model=np_model, tokenizer=tokenizer, info=info, is_torch=False
                    )
            except Exception as exc:  # noqa: BLE001 - isolate bad artifact so server stays healthy
                logger.warning("Failed to load %s model: %s", kind, exc)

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

    def _forward_np(self, loaded: LoadedModel, ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        if not loaded.is_torch:
            return loaded.model.forward_with_attentions(ids)
        assert torch is not None
        with torch.no_grad():
            idx = torch.tensor([ids], dtype=torch.long, device=self.device)
            logits, _, attns = loaded.model(idx, return_attentions=True)
            assert attns is not None
            last_logits = logits[0, -1].detach().cpu().numpy()
            attn_stack = np.stack([a[0].detach().cpu().numpy() for a in attns], axis=0)
            return last_logits, attn_stack

    def stream_generation(
        self,
        loaded: LoadedModel,
        prompt_ids: list[int],
        effective_max: int,
        clamped: bool,
        temperature: float,
        top_k: int,
    ) -> Iterator[str]:
        tok = loaded.tokenizer
        all_ids = list(prompt_ids)
        prompt_len = len(prompt_ids)
        rng = np.random.default_rng()

        next_logits, prompt_attn_arr = self._forward_np(loaded, all_ids)
        prompt_attns: list[list[list[list[float]]]] = [
            [
                [[round(float(v), 5) for v in prompt_attn_arr[l_idx, h_idx, r, : r + 1]] for r in range(prompt_len)]
                for h_idx in range(prompt_attn_arr.shape[1])
            ]
            for l_idx in range(prompt_attn_arr.shape[0])
        ]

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
            for step in range(effective_max):
                scaled = next_logits.astype(np.float64) / temperature
                k_filter = min(top_k, scaled.shape[-1])
                top_idx = np.argpartition(scaled, -k_filter)[-k_filter:]
                top_idx = top_idx[np.argsort(scaled[top_idx])[::-1]]

                top_probs = softmax_1d(scaled[top_idx])
                next_id = int(rng.choice(top_idx, p=top_probs))
                all_ids.append(next_id)

                top_k_items = [
                    {
                        "id": int(tid),
                        "text": tok.token_to_str(int(tid)),
                        "prob": round(float(prob), 5),
                    }
                    for tid, prob in zip(top_idx, top_probs)
                ]

                next_logits, step_attn_arr = self._forward_np(loaded, all_ids)
                attention_rows = [
                    [[round(float(v), 5) for v in step_attn_arr[l_idx, h_idx, -1, :]] for h_idx in range(step_attn_arr.shape[1])]
                    for l_idx in range(step_attn_arr.shape[0])
                ]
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
