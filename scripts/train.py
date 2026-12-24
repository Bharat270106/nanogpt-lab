"""Train Char-GPT and BPE-GPT models from scratch and log fair BPC benchmarks."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import torch

from backend.nanogpt.model import GPT, GPTConfig
from backend.nanogpt.tokenizers.bpe import BPETokenizer
from backend.nanogpt.tokenizers.char import CharTokenizer


def compute_bpc(val_loss: float, val_tokens: int, val_chars: int) -> float:
    """Convert per-token cross-entropy loss (nats) into normalized bits-per-character."""
    if val_chars <= 0:
        raise ValueError(f"val_chars must be positive, got {val_chars}")
    return (val_loss * val_tokens) / (val_chars * math.log(2.0))


def _get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(f"Token stream length ({len(data)}) must exceed block_size + 1 ({block_size + 1})")
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def _estimate_losses(
    model: GPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    eval_iters: int,
    device: str,
) -> tuple[float, float]:
    model.eval()
    results: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = _get_batch(data, block_size, batch_size, device)
            _, loss, _ = model(xb, yb)
            assert loss is not None
            losses[k] = loss.item()
        results[split] = float(losses.mean().item())
    model.train()
    return results["train"], results["val"]


def _get_lr(step: int, max_iters: int, base_lr: float) -> float:
    warmup_iters = min(100, max(1, max_iters // 10))
    min_lr = base_lr * 0.1
    if step < warmup_iters:
        return base_lr * (step + 1) / warmup_iters
    if step >= max_iters:
        return min_lr
    progress = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (base_lr - min_lr)


def train_model(
    tokenizer_type: Literal["char", "bpe"],
    data_path: Path = Path("data/input.txt"),
    artifacts_dir: Path = Path("artifacts"),
    max_iters: int = 2000,
    batch_size: int = 32,
    bpe_vocab_size: int = 512,
    device: str = "cuda",
    block_size: int = 256,
    n_layer: int = 4,
    n_head: int = 4,
    n_embd: int = 128,
    dropout: float = 0.1,
    lr: float = 1e-3,
    eval_iters: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a Char-GPT or BPE-GPT model, save artifacts, and update benchmarks.json."""
    torch.manual_seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    text = data_path.read_text(encoding="utf-8")
    split_idx = int(len(text) * 0.9)
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if tokenizer_type == "char":
        tokenizer = CharTokenizer.train(text)
    else:
        tokenizer = BPETokenizer.train(train_text, vocab_size=bpe_vocab_size)

    tok_path = artifacts_dir / f"{tokenizer_type}_tokenizer.json"
    tokenizer.save(tok_path)

    train_ids = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_ids = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
    total_tokens = int(len(train_ids) + len(val_ids))
    compression_ratio = round(len(text) / max(1, total_tokens), 4)

    eff_block_size = min(block_size, max(8, len(val_ids) - 2))
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=eff_block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
    )
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

    eval_interval = max(1, min(100, max_iters // 10))
    history: list[dict[str, float | int]] = []
    tokens_processed = 0
    t0 = time.perf_counter()

    for step in range(max_iters + 1):
        if step % eval_interval == 0 or step == max_iters:
            train_loss, val_loss = _estimate_losses(
                model, train_ids, val_ids, eff_block_size, batch_size, eval_iters, device
            )
            val_ppl = math.exp(min(val_loss, 20.0))
            val_bpc = compute_bpc(val_loss, len(val_ids), len(val_text))
            history.append(
                {
                    "step": step,
                    "train_loss": round(train_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(val_ppl, 3),
                    "val_bpc": round(val_bpc, 4),
                }
            )
            print(
                f"[{tokenizer_type}] step {step:4d}/{max_iters} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"ppl={val_ppl:.2f} bpc={val_bpc:.4f}"
            )
        if step == max_iters:
            break

        step_lr = _get_lr(step, max_iters, lr)
        for group in optimizer.param_groups:
            group["lr"] = step_lr

        xb, yb = _get_batch(train_ids, eff_block_size, batch_size, device)
        _, loss, _ = model(xb, yb)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tokens_processed += batch_size * eff_block_size

    elapsed = max(1e-6, time.perf_counter() - t0)
    tokens_per_sec = round(tokens_processed / elapsed, 1)

    ckpt_path = artifacts_dir / f"{tokenizer_type}_ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config.to_dict(),
            "tokenizer_type": tokenizer_type,
        },
        ckpt_path,
    )

    final = history[-1]
    summary: dict[str, Any] = {
        "tokenizer_type": tokenizer_type,
        "vocab_size": tokenizer.vocab_size,
        "block_size": eff_block_size,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_embd": n_embd,
        "param_count": model.num_parameters(),
        "total_tokens": total_tokens,
        "train_tokens": int(len(train_ids)),
        "val_tokens": int(len(val_ids)),
        "compression_ratio": compression_ratio,
        "tokens_per_sec": tokens_per_sec,
        "final_val_loss": final["val_loss"],
        "final_val_ppl": final["val_ppl"],
        "final_val_bpc": final["val_bpc"],
        "history": history,
    }

    bench_path = artifacts_dir / "benchmarks.json"
    benchmarks: dict[str, Any] = {"corpus": {}, "models": {}}
    if bench_path.exists():
        benchmarks = json.loads(bench_path.read_text(encoding="utf-8"))
    benchmarks["corpus"] = {
        "chars": len(text),
        "lines": text.count("\n") + (1 if text else 0),
        "train_chars": len(train_text),
        "val_chars": len(val_text),
    }
    benchmarks.setdefault("models", {})[tokenizer_type] = summary
    bench_path.write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Char-GPT and/or BPE-GPT models.")
    parser.add_argument("--tokenizer", choices=["char", "bpe", "all"], default="all")
    parser.add_argument("--data-path", type=Path, default=Path("data/input.txt"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bpe-vocab-size", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    targets: list[Literal["char", "bpe"]] = ["char", "bpe"] if args.tokenizer == "all" else [args.tokenizer]
    for kind in targets:
        train_model(
            tokenizer_type=kind,
            data_path=args.data_path,
            artifacts_dir=args.artifacts_dir,
            max_iters=args.max_iters,
            batch_size=args.batch_size,
            bpe_vocab_size=args.bpe_vocab_size,
            device=args.device,
        )


if __name__ == "__main__":
    main()
