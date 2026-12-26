# System Design — nanoGPT Lab & Attention Inspector

This document details the runtime data flows, mathematical guarantees, API contracts, and deployment mechanics of **nanoGPT Lab & Attention Inspector**.

---

## 1. End-to-End System Flow

```text
[1. Offline Training (Local RTX 3050 CUDA)]
  scripts/prepare_data.py ──▶ data/input.txt (379,180 chars)
  scripts/train.py        ──▶ backend/artifacts/{char,bpe}_tokenizer.json
                          ──▶ artifacts/{char,bpe}_ckpt.pt (PyTorch)
                          ──▶ backend/artifacts/benchmarks.json
  scripts/export_weights.py ─▶ backend/artifacts/{char,bpe}_weights.npz + *_config.json

[2. Production Inference & Visualization (Vercel Services)]
  Browser (React SPA on Vercel CDN Edge)
     │
     ├─ GET  /api/health            ──▶ ModelRegistry info (char, bpe, device)
     ├─ GET  /api/benchmarks        ──▶ Logged train/val loss, ppl, BPC curves
     ├─ POST /api/tokenize/compare  ──▶ Live Char vs BPE tokenization & ratio
     └─ POST /api/generate/stream   ──▶ FastAPI SSE (NumpyGPT, allow_pickle=False)
           ├── event: prompt        ──▶ prompt tokens + lower-triangular prompt attentions
           ├── event: token (×N)    ──▶ sampled token + top_k + decoded_text + O(T) row
           └── event: done          ──▶ total_tokens
```

---

## 2. Offline ML Pipeline Design

### Corpus Preparation (`scripts/prepare_data.py`)
- Fetches 6 public-domain Project Gutenberg works via `httpx`, strips `*** START OF ... ***` and `*** END OF ... ***` boilerplate, collapses excessive blank lines, caches raw text under `data/raw/`, and writes `data/input.txt`.
- Supports `--custom-file <path>` for swapping in any custom `.txt` dataset.

### Dual Tokenization (`backend/nanogpt/tokenizers/`)
- **`CharTokenizer` (`char.py`):** Deterministic sorted character mapping reserving ID `0` for `<unk>` so unseen prompt characters never trigger `KeyError`.
- **`BPETokenizer` (`bpe.py`):** GPT-2-style regex pre-tokenization (`_SPLIT_PATTERN`) followed by byte-level (`0..255`) iterative pair merging weighted by unique chunk multiplicity (`vocab_size = 512` default). Stops cleanly if no adjacent pairs remain.

### Symmetric Model & Fair BPC Metric (`scripts/train.py`)
- Both `Char-GPT` and `BPE-GPT` share `n_layer=4, n_head=4, n_embd=128, block_size=256, dropout=0.1` (`833,792` vs `887,040` parameters).
- Trained with AdamW + linear warmup + cosine LR decay (`2,000` steps on 90/10 train/val split).
- Because raw per-token cross-entropy depends on vocabulary size (`96` vs `512`), `compute_bpc` normalizes validation loss into **Bits-Per-Character**:
  $$\text{BPC} = \frac{\text{val\_loss} \times N_{\text{val\_tokens}}}{N_{\text{val\_chars}} \times \ln 2}$$

---

## 3. Incremental `O(T)` Attention Streaming Protocol

Because self-attention is strictly causal, row $i$ only attends to keys $0 \dots i$ and **never changes** when token $i+1$ is appended. Sending the full $[n_{\text{layer}}, n_{\text{head}}, T, T]$ tensor on every SSE step would waste $O(T^2)$ bandwidth per token ($O(T^3)$ total).

Instead, `ModelRegistry.stream_generation` (`backend/app/engine.py`) does:
1. **Prompt pass (`event: prompt`):** Evaluates `[0..P-1]`, emits lower-triangular prompt slices `[n_layer][n_head][r][:r+1]`, `decoded_text`, `effective_max_new_tokens`, and `clamped`.
2. **Autoregressive steps (`event: token`):** Samples token $P + k$ via temperature scaling + top-$k$ filtering, appends it, evaluates `[0..P+k]`, and emits **only the new last row** `attention_rows` of shape `[n_layer][n_head][P + k + 1]` alongside `top_k` candidates and lossless `decoded_text = tok.decode(all_ids)`.
3. **Client reconstruction (`frontend/src/utils/attention.ts`):** `initAttentionMatrix` and `appendAttentionRow` immutably build the exact lower-triangular `T × T` tensor in the browser with $O(T)$ per-step bandwidth.

### Context-Window Guardrails
- Prompts encoding to `0` tokens or `>= block_size` (`256`) are rejected with HTTP `422` before opening the SSE stream.
- If `prompt_len + max_new_tokens > block_size`, `max_new_tokens` is clamped to `block_size - prompt_len` and flagged via `clamped: true`.

---

## 4. Dual Inference Backend (PyTorch Locally, Pure-NumPy on Vercel)

Standard CUDA PyTorch exceeds 1.1 GB, which bloats serverless cold starts and bundle budgets. To keep Vercel lightweight and immune to `pickle` deserialization:
- `scripts/export_weights.py` exports unique parameters (`lm_head.weight` omitted since weight-tied to `wte`) into compressed `.npz` archives (`~3.0 MB` Char, `~3.2 MB` BPE).
- `backend/nanogpt/numpy_gpt.py` implements exact Pre-LN `LayerNorm`, `CausalSelfAttention`, and `GELU` (`erf` accurate to `1.5e-7`) in pure NumPy, verified within `1e-4` of PyTorch in `backend/tests/test_numpy_gpt.py`.
- `backend/app/engine.py` uses PyTorch `.pt` locally when `torch` is installed and seamlessly falls back to `NumpyGPT` (`.npz` with `allow_pickle=False`) on Vercel.

---

## 5. Error Handling & Edge Cases

- **Missing checkpoints on startup:** FastAPI boots cleanly; `/api/health` returns `null` for unloaded models and `/api/generate/stream` returns HTTP `503`.
- **Empty tokenizer input:** `/api/tokenize/compare` returns `count: 0` and `compression_ratio: 1.0` (no division by zero).
- **Stream failures & abort races:** `frontend/src/api/client.ts` formats Pydantic 422 validation arrays as readable strings, handles `event: error` and premature EOF, and `App.tsx` gates state resets on `abortRef.current === controller`.
