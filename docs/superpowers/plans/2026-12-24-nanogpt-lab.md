# nanoGPT Lab & Attention Inspector Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an interactive ML engineering lab that trains from-scratch character-level and BPE GPT models on public-domain Indian lyrical poetry, streams token-by-token generation with top-k probabilities and incremental causal attention weights over FastAPI SSE, and visualizes them in a React + TypeScript + Tailwind UI.

**Architecture:** A modular monorepo with `backend/nanogpt/` (from-scratch char & regex-BPE tokenizers + PyTorch causal GPT returning exact post-softmax attention weights), `scripts/` (reproducible Project Gutenberg data prep + RTX 3050 training logging perplexity and Bits-Per-Character), `backend/app/` (FastAPI SSE streaming `O(T)` attention rows per step), and `frontend/` (Vite + React + TS + Tailwind lab). Work is divided into 4 checkpointed phases—pausing after each phase for verification output, a walkthrough, and explicit user `"go"`.

**Tech Stack:** Python 3.12, PyTorch (CUDA), FastAPI, Uvicorn, Pydantic, pytest, React, TypeScript, Vite, Tailwind CSS.

**Spec:** [2026-12-24-nanogpt-lab-design.md](file:///home/bharat/MyOwn/Project/Nano/docs/superpowers/specs/2026-12-24-nanogpt-lab-design.md)

## Global Constraints

- **Hardware & VRAM:** Target `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM); keep model/batch/context sizes comfortably inside 4 GB VRAM.
- **Isolated Python Environment:** System Python lacks PyTorch; create `.venv/` in repo root with CUDA PyTorch and project dependencies.
- **From-Scratch ML Rule:** Do NOT use `tiktoken`, `transformers`, or `datasets` for the GPT model or BPE trainer.
- **Symmetric Model Config:** `n_layer = 4`, `n_head = 4`, `n_embd = 128`, `dropout = 0.1`, `block_size = 256` for both `Char-GPT` and `BPE-GPT`; default BPE `vocab_size = 512`.
- **Fair Cross-Vocab Metric:** Report Bits-Per-Character (BPC) alongside token cross-entropy loss and token perplexity.
- **Incremental `O(T)` Attention SSE:** Emit initial `prompt` attention slices once, then per-step `attention_rows` of shape `[n_layer][n_head][seq_len_t]` (never resend the full `T × T` matrix every step).
- **Checkpointed Phases:** Pause after Phases 1, 2, 3, and 4 with test results and a clear technical walkthrough; wait for user `"go"` before starting the next phase.

## Review Focus

1. **Unseen prompt characters in CharTokenizer** (e.g., digits, emoji, or symbols absent from poetry corpus) → must map cleanly to `<unk>` instead of raising `KeyError`.
2. **Oversized prompts (`prompt_len >= block_size`) in `/api/generate/stream`** → must return HTTP 422 with an informative message rather than crashing positional embeddings (`wpe`).
3. **Context overflow during generation (`prompt_len + max_new_tokens > block_size`)** → must clamp `max_new_tokens` to `block_size - prompt_len`, report `effective_max_new_tokens` in the `prompt` SSE event, and stop cleanly at `block_size`.
4. **Missing or untrained checkpoints at FastAPI startup** → server must still boot, `/api/health` must report unloaded models, and `/api/generate/stream` must return HTTP 503 with a clear message.
5. **Empty text in `/api/tokenize/compare` or empty prompt in `/api/generate/stream`** → empty comparison must return `count = 0` and `compression_ratio = 1.0` (no `ZeroDivisionError`); empty generation prompt must be rejected with HTTP 422.

---

# Phase 1: Environment, Corpus Prep & Tokenizers

### Task 1: Workspace Scaffold, Git Init & Python Virtual Environment

**Files:**
- Create: `.gitignore`
- Create: `backend/requirements.txt`
- Create: `backend/nanogpt/__init__.py`
- Create: `backend/nanogpt/tokenizers/__init__.py`
- Create: `backend/tests/test_env.py`

**Interfaces:**
- Produces: Python `.venv/` with `torch` (CUDA), `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`, `pytest`, `numpy`.

- [ ] **Step 1: Initialize git repo and `.gitignore`**

Ignore `.venv/`, `__pycache__/`, `.pytest_cache/`, `data/raw/`, `artifacts/*.pt`, `frontend/node_modules/`, `frontend/dist/`. Keep `docs/`, `scripts/`, `backend/`, `frontend/src/`.

- [ ] **Step 2: Write `backend/requirements.txt` and create `.venv/`**

Include `torch`, `fastapi`, `uvicorn[standard]`, `pydantic>=2.0`, `httpx`, `pytest`, `numpy`. Install CUDA PyTorch wheel compatible with the system driver (`nvidia-smi` showed CUDA 13.5 UMD; install standard PyTorch CUDA wheel via `pip` inside `.venv/`).

- [ ] **Step 3: Write failing/smoke environment test `backend/tests/test_env.py`**

```python
def test_torch_cuda_available():
    import torch
    assert torch.__version__
    assert torch.cuda.is_available()
```

- [ ] **Step 4: Run smoke test and verify PASS**

Run: `.venv/bin/pytest backend/tests/test_env.py -v`
Expected: `1 passed` with CUDA available on RTX 3050.

- [ ] **Step 5: Commit**

```bash
git add .gitignore backend/requirements.txt backend/nanogpt/__init__.py backend/nanogpt/tokenizers/__init__.py backend/tests/test_env.py docs/
git commit -m "chore: initialize repo, venv, and CUDA PyTorch environment"
```

---

### Task 2: Public-Domain Indian Poetry Corpus Preparation

**Files:**
- Create: `scripts/prepare_data.py`
- Test: `backend/tests/test_prepare_data.py`
- Output: `data/input.txt`

**Interfaces:**
- Produces:
  - `clean_gutenberg_text(raw: str) -> str` in `scripts/prepare_data.py`
  - `prepare_corpus(output_path: Path, custom_file: Path | None = None) -> dict[str, int]` returning `{"chars": int, "lines": int, "sources": int}`
  - CLI: `python scripts/prepare_data.py [--custom-file PATH] [--output data/input.txt]`

- [ ] **Step 1: Write failing tests in `backend/tests/test_prepare_data.py`**

```python
from pathlib import Path
from scripts.prepare_data import clean_gutenberg_text, prepare_corpus

def test_clean_gutenberg_strips_boilerplate_and_normalizes():
    raw = (
        "The Project Gutenberg eBook\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK GITANJALI ***\r\n"
        "\r\n\r\n\r\n"
        "Where the mind is without fear\r\n\r\n\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK GITANJALI ***\r\n"
        "End boilerplate"
    )
    cleaned = clean_gutenberg_text(raw)
    assert "Project Gutenberg" not in cleaned
    assert "End boilerplate" not in cleaned
    assert cleaned == "Where the mind is without fear"

def test_prepare_corpus_custom_file(tmp_path: Path):
    src = tmp_path / "custom.txt"
    src.write_text("Raag Bhairavi\n\n\nDil ki baat\n", encoding="utf-8")
    out = tmp_path / "input.txt"
    stats = prepare_corpus(output_path=out, custom_file=src)
    assert out.exists()
    assert stats["sources"] == 1
    assert stats["chars"] == len(out.read_text(encoding="utf-8"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest backend/tests/test_prepare_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.prepare_data'` (ensure `PYTHONPATH=.` or `scripts/__init__.py`).

- [ ] **Step 3: Implement `scripts/prepare_data.py`**

Define `GUTENBERG_SOURCES` covering Tagore's *Gitanjali* (`7164`), *The Gardener* (`6686`), *Fruit-Gathering* (`6522`), *Songs of Kabir* (`6519`), *Stray Birds* (`6524`), and *The Crescent Moon* (`6520`) via `https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt`. Implement `clean_gutenberg_text(raw: str) -> str` (stripping `*** START OF ... ***` through `*** END OF ... ***`, collapsing 3+ newlines to `\n\n`, stripping leading/trailing whitespace) and `prepare_corpus(output_path: Path, custom_file: Path | None = None) -> dict[str, int]` (caching raw downloads under `data/raw/` so repeated runs don't re-fetch, tolerating individual source fetch failures if >= 350 KB total is collected).

- [ ] **Step 4: Run tests and execute `prepare_data.py` to build `data/input.txt`**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_prepare_data.py -v && PYTHONPATH=. .venv/bin/python scripts/prepare_data.py`
Expected: All tests PASS; `data/input.txt` created with ~400–700 KB of clean Indian lyrical poetry.

- [ ] **Step 5: Commit**

```bash
git add scripts/__init__.py scripts/prepare_data.py backend/tests/test_prepare_data.py
git commit -m "feat: add public-domain Indian poetry corpus prep script"
```

---

### Task 3: Character-Level & From-Scratch BPE Tokenizers

**Files:**
- Create: `backend/nanogpt/tokenizers/base.py`
- Create: `backend/nanogpt/tokenizers/char.py`
- Create: `backend/nanogpt/tokenizers/bpe.py`
- Test: `backend/tests/test_tokenizers.py`

**Interfaces:**
- Produces:
  - `BaseTokenizer` protocol (`vocab_size: int`, `encode(text: str) -> list[int]`, `decode(ids: list[int]) -> str`, `token_to_str(token_id: int) -> str`, `save(path: Path) -> None`, `load(path: Path) -> BaseTokenizer`).
  - `CharTokenizer.train(text: str) -> CharTokenizer` (reserves ID `0` for `<unk>`).
  - `BPETokenizer.train(text: str, vocab_size: int = 512) -> BPETokenizer` (byte-level 256 base tokens + regex pre-tokenization + iterative most-frequent pair merges up to `vocab_size`).

- [ ] **Step 1: Write failing tests in `backend/tests/test_tokenizers.py`**

Include Review Focus #1 (`CharTokenizer` unseen character fallback):
```python
from pathlib import Path
from backend.nanogpt.tokenizers.char import CharTokenizer
from backend.nanogpt.tokenizers.bpe import BPETokenizer

def test_char_tokenizer_roundtrip_and_unseen_unk(tmp_path: Path):
    tok = CharTokenizer.train("abc\n")
    ids = tok.encode("abz!")
    assert len(ids) == 4
    assert tok.decode(tok.encode("abc\n")) == "abc\n"
    assert tok.decode(ids) == "ab<unk><unk>"
    path = tmp_path / "char.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("abz!") == ids

def test_bpe_tokenizer_learns_merges_and_roundtrips(tmp_path: Path):
    corpus = ("dil ki baat saaz aur raag\n" * 40) + ("geet sangeet preet\n" * 20)
    tok = BPETokenizer.train(corpus, vocab_size=290)
    assert tok.vocab_size == 290
    sample = "dil ki baat aur raag — 123"
    encoded = tok.encode(sample)
    assert len(encoded) < len(sample.encode("utf-8"))
    assert tok.decode(encoded) == sample
    assert tok.encode("") == []
    path = tmp_path / "bpe.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(sample) == encoded
    assert [loaded.token_to_str(i) for i in encoded] == [tok.token_to_str(i) for i in encoded]
```

- [ ] **Step 2: Run tests to verify failure**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_tokenizers.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `char.py`, and `bpe.py`**

- `base.py`: `Protocol` / ABC with `vocab_size`, `encode`, `decode`, `token_to_str`, `save`, `load`.
- `char.py`: reserves index `0` for `"<unk>"`, sorts unique corpus characters starting at index `1`, handles empty string `"" -> []`.
- `bpe.py`: splits text with a GPT-2-style regex (`re.findall` matching contractions/words/numbers/punctuation/newlines without breaking UTF-8), converts chunks to `bytes` (`0..255`), iteratively merges the most frequent adjacent pair `(p0, p1)` into new IDs `256 .. vocab_size - 1` (stopping early if no pairs remain), stores `merges` list + byte `vocab`, and implements `token_to_str(token_id)` using UTF-8 replacement decoding (`errors="replace"`).

- [ ] **Step 4: Run tests and print Phase 1 tokenization comparison on `data/input.txt`**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/ -v`
Expected: All Phase 1 tests PASS.

- [ ] **Step 5: Commit & Phase 1 Checkpoint**

```bash
git add backend/nanogpt/tokenizers/ backend/tests/test_tokenizers.py
git commit -m "feat: implement char and from-scratch BPE tokenizers"
```
**Phase 1 Checkpoint Gate:** Show user corpus stats, Char vs. BPE token counts/compression ratio, sample learned BPE merges, and wait for user `"go"`.

---

# Phase 2: From-Scratch PyTorch GPT & Training Pipeline

### Task 4: Instrumented Causal PyTorch GPT Model

**Files:**
- Create: `backend/nanogpt/model.py`
- Test: `backend/tests/test_model.py`

**Interfaces:**
- Consumes: token IDs (`torch.LongTensor` of shape `(B, T)`).
- Produces:
  - `GPTConfig(vocab_size: int, block_size: int = 256, n_layer: int = 4, n_head: int = 4, n_embd: int = 128, dropout: float = 0.1)`
  - `GPT(config: GPTConfig)` with:
    - `forward(idx: Tensor, targets: Tensor | None = None, return_attentions: bool = False) -> tuple[Tensor, Tensor | None, list[Tensor] | None]` (each attention tensor has shape `(B, n_head, T, T)`)
    - `generate_step(idx: Tensor, temperature: float = 1.0, top_k: int | None = None) -> tuple[int, list[tuple[int, float]], Tensor]` returning `(next_token_id, top_k_probs, step_attention_rows)` where `step_attention_rows` has shape `(n_layer, n_head, T)` (row `T-1` of the prompt+current sequence, or full `(n_layer, n_head, T, T)` via `inspect_sequence(idx)`).
    - `num_parameters() -> int`

- [ ] **Step 1: Write failing tests in `backend/tests/test_model.py`**

```python
import torch
from backend.nanogpt.model import GPT, GPTConfig

def test_causal_mask_invariance_and_attention_weights():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    model = GPT(cfg).eval()
    x1 = torch.randint(0, 64, (1, 8))
    x2 = x1.clone()
    x2[0, 5:] = (x2[0, 5:] + 1) % 64  # mutate future tokens >= 5

    logits1, _, attns1 = model(x1, return_attentions=True)
    logits2, _, attns2 = model(x2, return_attentions=True)

    assert logits1.shape == (1, 8, 64)
    assert len(attns1) == 2
    assert attns1[0].shape == (1, 4, 8, 8)
    # Causal invariance for positions 0..4
    assert torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-5)
    # Attention rows sum to 1.0 and upper triangle is strictly 0.0
    row_sums = attns1[0].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    upper = torch.triu(attns1[0], diagonal=1)
    assert torch.all(upper == 0.0)
```

- [ ] **Step 2: Run test to verify failure**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `backend/nanogpt/model.py`**

Implement `GPTConfig`, `CausalSelfAttention` (explicit `(q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))`, `masked_fill(tril == 0, float("-inf"))`, `F.softmax`), `MLP` (`Linear -> GELU -> Linear -> Dropout`), `Block` (Pre-LN), and `GPT` (with `wte`/`lm_head` weight tying, `generate_step` applying temperature scaling + top-k filtering before softmax, and `inspect_sequence(idx)` returning causal attention tensors).

- [ ] **Step 4: Run test to verify PASS**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_model.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/nanogpt/model.py backend/tests/test_model.py
git commit -m "feat: add instrumented causal GPT model returning attention weights"
```

---

### Task 5: Training & Fair BPC Benchmark Pipeline

**Files:**
- Create: `scripts/train.py`
- Test: `backend/tests/test_train.py`
- Output: `artifacts/char_ckpt.pt`, `artifacts/bpe_ckpt.pt`, `artifacts/char_tokenizer.json`, `artifacts/bpe_tokenizer.json`, `artifacts/benchmarks.json`

**Interfaces:**
- Consumes: `CharTokenizer`, `BPETokenizer`, `GPT`, `GPTConfig`, `data/input.txt`.
- Produces:
  - `compute_bpc(val_loss: float, val_tokens: int, val_chars: int) -> float`
  - `train_model(tokenizer_type: Literal["char", "bpe"], data_path: Path, artifacts_dir: Path, max_iters: int, batch_size: int, bpe_vocab_size: int, device: str) -> dict`
  - `artifacts/benchmarks.json` schema: `{"corpus": {...}, "models": {"char": {...}, "bpe": {...}}}` with `history` (`[{"step", "train_loss", "val_loss", "val_ppl", "val_bpc"}]`), `final_val_loss`, `final_val_ppl`, `final_val_bpc`, `param_count`, `tokens_per_sec`, `vocab_size`, `block_size`, `total_tokens`, `compression_ratio`.

- [ ] **Step 1: Write failing tests in `backend/tests/test_train.py`**

```python
import math
from pathlib import Path
from scripts.train import compute_bpc, train_model

def test_compute_bpc_identity_for_char_and_scaled_for_bpe():
    # For char model (1 token == 1 char), BPC == val_loss / ln(2)
    assert math.isclose(compute_bpc(1.386294, 1000, 1000), 2.0, rel_tol=1e-4)
    # For 4 chars/token compression, BPC is divided by 4
    assert math.isclose(compute_bpc(2.772588, 250, 1000), 1.0, rel_tol=1e-4)

def test_train_model_tiny_smoke_run(tmp_path: Path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_text(("O my heart sings in the quiet night\n" * 60), encoding="utf-8")
    art = tmp_path / "artifacts"
    summary = train_model(
        tokenizer_type="char",
        data_path=corpus,
        artifacts_dir=art,
        max_iters=6,
        batch_size=8,
        bpe_vocab_size=300,
        device="cpu",
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
    )
    assert (art / "char_ckpt.pt").exists()
    assert (art / "char_tokenizer.json").exists()
    assert len(summary["history"]) >= 2
    assert summary["final_val_bpc"] > 0
```

- [ ] **Step 2: Run test to verify failure**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_train.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `scripts/train.py`**

Implement 90/10 train/val split on `data/input.txt`, `compute_bpc`, AdamW + cosine LR schedule with linear warmup, periodic `estimate_loss` evaluation, checkpoint saving (`model_state_dict`, `config`, `tokenizer_type`), and merging both model summaries into `artifacts/benchmarks.json`. Default `--tokenizer all` trains both `char` and `bpe` with `n_layer=4, n_head=4, n_embd=128, block_size=256, batch_size=32, max_iters=1500` on `cuda` (tune `max_iters` / `lr` if needed so both converge nicely within ~2–4 minutes on RTX 3050).

- [ ] **Step 4: Run tests, then train both models on RTX 3050**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/ -v && PYTHONPATH=. .venv/bin/python scripts/train.py --tokenizer all`
Expected: Tests PASS; `artifacts/{char,bpe}_ckpt.pt`, tokenizers, and `artifacts/benchmarks.json` created with decreasing train/val loss and valid BPC/perplexity.

- [ ] **Step 5: Commit & Phase 2 Checkpoint**

```bash
git add scripts/train.py backend/tests/test_train.py artifacts/benchmarks.json artifacts/*.json
git commit -m "feat: add GPT training pipeline with BPC benchmarks"
```
**Phase 2 Checkpoint Gate:** Show user train/val loss, perplexity, BPC, param counts, and sample generated verses from both `Char-GPT` and `BPE-GPT`; explain the Transformer & BPC metrics; wait for user `"go"`.

---

# Phase 3: FastAPI Inference & Attention Inspection Backend

### Task 6: Inference Engine & FastAPI SSE Endpoints

**Files:**
- Create: `backend/app/__init__.py`
- Create: `backend/app/schemas.py`
- Create: `backend/app/engine.py`
- Create: `backend/app/main.py`
- Test: `backend/tests/test_api.py`

**Interfaces:**
- Consumes: `GPT`, `GPTConfig`, `CharTokenizer`, `BPETokenizer`, `artifacts/*`.
- Produces:
  - `GET /api/health` → `{"status": "ok", "device": str, "models": {"char": ModelInfo | None, "bpe": ModelInfo | None}}`
  - `GET /api/benchmarks` → `artifacts/benchmarks.json` (404 if missing)
  - `POST /api/tokenize/compare` (`{"text": str}`) → `{"char": TokenizedView, "bpe": TokenizedView, "compression_ratio": float}`
  - `POST /api/generate/stream` (`{"model": "char"|"bpe", "prompt": str, "max_new_tokens": int, "temperature": float, "top_k": int}`) → `text/event-stream` emitting:
    - `event: prompt`, `data: {"tokens": list[TokenItem], "attentions": list[list[list[list[float]]]], "effective_max_new_tokens": int, "clamped": bool}`
    - `event: token`, `data: {"step": int, "token": TokenItem, "top_k": list[TopKItem], "attention_rows": list[list[list[float]]]}`
    - `event: done`, `data: {"total_tokens": int}`

- [ ] **Step 1: Write failing tests in `backend/tests/test_api.py`**

Cover all Review Focus items #2, #3, #4, #5 plus SSE `O(T)` shape checks:
- Empty/missing checkpoints: `create_app(artifacts_dir=tmp_path)` boots cleanly, `GET /api/health` reports `models.char is None`, `POST /api/generate/stream` returns `503`.
- `POST /api/tokenize/compare` with `{"text": ""}` returns `200`, `count == 0`, `compression_ratio == 1.0`.
- `POST /api/generate/stream` with `{"prompt": ""}` or `prompt_len >= block_size` returns `422`.
- `POST /api/generate/stream` with `prompt_len=4, max_new_tokens=100` on a `block_size=16` test model clamps `effective_max_new_tokens == 12`, `clamped == True`, emits `prompt` + `12` `token` events + `done`, and at step `k` each `attention_rows[layer][head]` has exact length `4 + k + 1` and sums to `1.0`.

- [ ] **Step 2: Run test to verify failure**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `schemas.py`, `engine.py`, and `main.py`**

- `schemas.py`: Pydantic v2 models with strict validation (`temperature > 0`, `top_k >= 1`, `max_new_tokens >= 1`, non-empty `prompt`).
- `engine.py`: `ModelRegistry` loading available checkpoints/tokenizers from `artifacts_dir` (never crashing if missing); `tokenize_compare(text)` guarding `bpe_count == 0`; `stream_generation(...)` checking `prompt_len < block_size`, clamping `effective_max_new_tokens = min(req.max_new_tokens, block_size - prompt_len)`, running initial forward pass for prompt lower-triangular slices, then iterating `generate_step` and yielding incremental `[n_layer][n_head][cur_len]` rows.
- `main.py`: `create_app(artifacts_dir: Path | None = None) -> FastAPI` with CORS for `http://localhost:5173`, lifespan loading `ModelRegistry`, and route handlers. Export default `app = create_app()`.

- [ ] **Step 4: Run full backend test suite and smoke-test live Uvicorn**

Run: `PYTHONPATH=. .venv/bin/pytest backend/tests/ -v`
Expected: All backend unit + API tests PASS.

- [ ] **Step 5: Commit & Phase 3 Checkpoint**

```bash
git add backend/app/ backend/tests/test_api.py
git commit -m "feat: add FastAPI SSE inference and attention inspection API"
```
**Phase 3 Checkpoint Gate:** Show user test results and a live `curl` SSE snippet demonstrating `prompt` + `token` incremental attention rows; wait for user `"go"`.

---

# Phase 4: React + TypeScript + Tailwind Interactive Lab UI

### Task 7: Frontend Scaffold, Tailwind Setup & Typed SSE Client

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/index.html`
- Create: `frontend/src/index.css`
- Create: `frontend/src/types/api.ts`
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/utils/attention.ts`
- Test: `frontend/src/utils/attention.test.ts` (via Vitest or Node assert test script)

**Interfaces:**
- Consumes: Phase 3 FastAPI endpoints (`/api/health`, `/api/benchmarks`, `/api/tokenize/compare`, `/api/generate/stream`).
- Produces:
  - TypeScript types matching `schemas.py` (`ModelKind`, `TokenItem`, `TopKItem`, `PromptEvent`, `TokenEvent`, `HealthResponse`, `BenchmarksResponse`, `TokenizeCompareResponse`).
  - `initAttentionMatrix(nLayer, nHead, promptSlices)` and `appendAttentionRow(matrix, row)` building `[layer][head][query][key]` incrementally in `O(T)` per step.
  - `streamGenerate(req, handlers, signal)` using `fetch` + `ReadableStream` SSE parser.

- [ ] **Step 1: Scaffold Vite React+TS app in `frontend/` and install Tailwind CSS + Vitest**

Configure `vite.config.ts` with `/api` proxy to `http://127.0.0.1:8000`.

- [ ] **Step 2: Write failing test `frontend/src/utils/attention.test.ts` for incremental matrix assembly**

Assert `initAttentionMatrix` populates lower-triangular prompt rows and `appendAttentionRow` extends `[layer][head]` accurately for generated tokens without mutating earlier rows.

- [ ] **Step 3: Implement `types/api.ts`, `utils/attention.ts`, and `api/client.ts`**

- [ ] **Step 4: Run Vitest and TypeScript check**

Run: `cd frontend && npx vitest run && npx tsc --noEmit`
Expected: PASS with 0 TS errors.

- [ ] **Step 5: Commit**

```bash
git add frontend/
git commit -m "feat: scaffold React+TS+Tailwind frontend and incremental SSE client"
```

---

### Task 8: Playground, Top-k Logits & Causal Attention Inspector UI

**Files:**
- Create: `frontend/src/components/ControlsPanel.tsx`
- Create: `frontend/src/components/TokenStream.tsx`
- Create: `frontend/src/components/TopKPanel.tsx`
- Create: `frontend/src/components/AttentionInspector.tsx`
- Modify: `frontend/src/App.tsx`

**Interfaces:**
- Consumes: `streamGenerate`, `initAttentionMatrix`, `appendAttentionRow`, `HealthResponse`.

- [ ] **Step 1: Implement `ControlsPanel.tsx` & `TokenStream.tsx`**

- Model toggle (`BPE-GPT` / `Char-GPT`), curated Indian-poetry starter prompt chips, `Temperature` (`0.1`–`2.0`), `Top-k` (`1`–`40`), `Max Tokens` (`16`–`120`, displaying remaining context budget when clamped), Generate/Stop button.
- `TokenStream`: renders each token as a clickable pill with clear visual markers for `\n` (`↵`) and spaces (`·` on hover or subtle indicator), distinguishing prompt vs. generated tokens and highlighting the active query token.

- [ ] **Step 2: Implement `TopKPanel.tsx` & `AttentionInspector.tsx`**

- `TopKPanel`: horizontal probability bars for the active generated token's top-k candidates (with selected token highlighted).
- `AttentionInspector`: Layer selector (`L0..L3`), Head selector (`H0..H3`), **"All Heads" mini-grid** for the current layer, **Token-Highlight Overlay** (sequence tokens shaded by attention weight from selected query token), and interactive **`T × T` Causal Heatmap** (lower-triangular cells colored by weight, masked upper triangle, hover tooltip showing `Query[i] → Key[j]: 0.342`).

- [ ] **Step 3: Verify TypeScript & Vite build**

Run: `cd frontend && npx tsc --noEmit && npm run build`
Expected: Build succeeds cleanly.

- [ ] **Step 4: Commit**

```bash
git add frontend/src/
git commit -m "feat: build generation playground, top-k panel, and causal attention inspector"
```

---

### Task 9: Tokenizer Sandbox, BPC Benchmark View & End-to-End Verification

**Files:**
- Create: `frontend/src/components/TokenizerSandbox.tsx`
- Create: `frontend/src/components/BenchmarkDashboard.tsx`
- Modify: `frontend/src/App.tsx`
- Create: `README.md`

**Interfaces:**
- Consumes: `fetchBenchmarks()`, `compareTokenizers(text)`.

- [ ] **Step 1: Implement `TokenizerSandbox.tsx` and `BenchmarkDashboard.tsx`**

- `TokenizerSandbox`: live input textarea calling `/api/tokenize/compare` (debounced), rendering side-by-side color-coded Char vs. BPE token chips, token counts, and compression ratio.
- `BenchmarkDashboard`: clean custom SVG line charts comparing Char-GPT vs. BPE-GPT train/val loss curves and val perplexity/BPC over training steps, plus a side-by-side summary metrics table (`Vocab Size`, `Parameters`, `Final Val Loss`, `Token Perplexity`, `Bits-Per-Character`, `Tokens/sec`).

- [ ] **Step 2: Wire navigation tabs in `App.tsx` and write concise `README.md`**

- [ ] **Step 3: Run full verification (Backend pytest + Frontend Vitest/tsc/build + Live Browser E2E)**

1. Run `.venv/bin/pytest backend/tests/ -v`.
2. Run `cd frontend && npx vitest run && npx tsc --noEmit && npm run build`.
3. Start FastAPI (`uvicorn backend.app.main:app`) and Vite dev server (`npm run dev`), then verify end-to-end in the live browser (generate tokens with BPE-GPT & Char-GPT, inspect attention heatmap across layers/heads, switch to Tokenizer & Benchmarks tab).

- [ ] **Step 4: Commit & Phase 4 Final Checkpoint**

```bash
git add frontend/src/ README.md
git commit -m "feat: add tokenizer sandbox, BPC benchmark dashboard, and README"
```
**Phase 4 Checkpoint Gate:** Present complete walkthrough, live verification results, and commands to launch the lab anytime.
