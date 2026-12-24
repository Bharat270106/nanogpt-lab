# nanoGPT Lab & Attention Inspector — Design Specification

**Date:** 2026-12-24  
**Workspace:** `/home/bharat/MyOwn/Project/Nano`  
**Status:** Ready for user approval

---

## 1. Intent & Why

Most student LLM portfolio projects wrap a hosted API (e.g., OpenAI/Anthropic). This project proves end-to-end Transformer engineering from first principles: building both character-level and Byte-Pair Encoding (BPE) tokenizers from scratch, training compact causal GPT models in PyTorch on an RTX 3050 (4 GB VRAM), instrumenting internal self-attention weights and top-k logit distributions during autoregressive generation, and serving them to an interactive React + TypeScript + Tailwind interpretability UI.

Because the user wants to **understand every layer as it is built**, the project is structured into four sequential, verifiable **checkpointed phases**. After completing each phase, the implementer runs that phase's tests/commands, presents a concise walkthrough of what happened and how to inspect it, and **pauses for explicit user approval (`"go"`)** before starting the next phase.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **From-scratch ML core:** Implement both a character-level tokenizer and a regex-split BPE tokenizer (training merge rules directly on the corpus, without wrapping `tiktoken` or Hugging Face `tokenizers`) and a clean PyTorch causal Transformer (`GPT`).
- **Distinctive, legally clean corpus:** Build a reproducible data-preparation script that fetches public-domain Indian lyrical poetry from Project Gutenberg (Rabindranath Tagore's *Gitanjali*, *The Gardener*, *Fruit-Gathering*, *Songs of Kabir*, and Sarojini Naidu's works if available — targeting ~400–600 KB of clean text), while supporting `--data-file` so the user can swap in any custom `.txt` lyrics file and retrain.
- **Fair BPE vs. Char comparison:** Train both models under comparable compute/VRAM budgets, logging step-by-step train/val loss, token-level perplexity, **bits-per-character (BPC)** (so cross-entropy across different vocabulary sizes is compared fairly), parameter count, and tokens/sec.
- **Real-time mechanistic inspection:** Stream generated tokens via FastAPI Server-Sent Events (SSE) with per-step top-k probability distributions and exact post-softmax causal attention weights across all layers and heads.
- **Interactive React + TypeScript + Tailwind Lab:** Allow users to adjust temperature and top-k, watch token-by-token generation, click any token to inspect its top-k probabilities and causal attention across layers/heads (both an all-heads mini-grid and a detailed `T×T` heatmap + token-highlight overlay), and compare BPE vs. character tokenization live.
- **Phased delivery:** Build and verify the project in 4 clear phases so the user can inspect and understand each component sequentially.

### Non-Goals
- Training a large general-purpose LLM or competing with modern open-weights models on world knowledge.
- Live in-browser GPU training job orchestration, multi-user auth, or cloud deployment infrastructure.
- Supporting multi-GPU distributed training (DDP) or KV-cache quantization complexity (unnecessary for `block_size <= 256` on a single RTX 3050).

### Anti-Goals
- Using `tiktoken`, `transformers`, or `datasets` as black-box replacements for the core GPT model or BPE trainer.
- Sending fake client-side "streaming" over a single-shot REST response, or returning an unnormalized 4D attention tensor on every token step that bloats network payloads.
- Comparing raw per-token cross-entropy loss between BPE and character models without also reporting normalized bits-per-character (BPC).

---

## 3. Environment & Constraints

- **Hardware:** Linux workstation with `NVIDIA GeForce RTX 3050 Laptop GPU` (**4 GB VRAM**), `python3`, `node`, and `npm`.
- **VRAM & Memory Budget:** Model dimensions, batch size, and context length (`block_size`) must comfortably fit in 4 GB VRAM with headroom for desktop compositor (~50–100 MB) and fast FastAPI inference of both loaded checkpoints simultaneously (or lightweight CPU/GPU inference).
- **Python Environment:** System Python does not have PyTorch installed globally; Phase 1 will initialize an isolated virtual environment (`.venv/`) with CUDA-enabled PyTorch and project dependencies.
- **Copyright Safety:** Default corpus uses verified public-domain Project Gutenberg texts, stripped of Gutenberg header/footer boilerplate.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. From-Scratch PyTorch GPT + Custom BPE + FastAPI SSE + React Lab** | Custom PyTorch GPT returning causal attention weights, ~100-line from-scratch BPE trainer, CLI training scripts on 4 GB VRAM, FastAPI SSE streaming incremental attention rows, React + TS + Tailwind UI. | Slightly more initial Python than calling `tiktoken`, but gives 100% ownership of every ML primitive and optimal small-corpus BPE vocab size. | **Selected** |
| **B. Prebuilt `tiktoken` + Single-Shot REST** | Wrap GPT-2's 50k-vocab `tiktoken` and return full text + 4D attention tensor in one `POST` call, animating client-side. | 50k vocab wastes embedding parameters on a ~500 KB corpus (poor perplexity) and hides real token-by-token sampling & BPE internals. | Rejected |
| **C. Approach A + Live In-Browser Training Runner** | Add dataset upload, background training worker, and WebSocket epoch streaming inside FastAPI/React. | Over-engineered for a portfolio inspection lab; introduces GPU contention and CUDA OOM risks on 4 GB VRAM. | Rejected |

---

## 5. System Architecture & Phased Design

### Repository Layout
```text
Nano/
├── backend/
│   ├── nanogpt/
│   │   ├── __init__.py
│   │   ├── tokenizers/
│   │   │   ├── base.py          # Common Tokenizer protocol (encode, decode, vocab_size, save, load)
│   │   │   ├── char.py          # Character-level tokenizer
│   │   │   └── bpe.py           # From-scratch regex + byte-pair merge tokenizer
│   │   └── model.py             # GPTConfig, CausalSelfAttention, MLP, Block, GPT
│   ├── app/
│   │   ├── main.py              # FastAPI app, lifespan checkpoint loading, CORS
│   │   ├── schemas.py           # Pydantic request/response & SSE event models
│   │   └── engine.py            # Inference wrapper, SSE generator, attention row slicing
│   └── tests/                   # pytest unit & API tests
├── scripts/
│   ├── prepare_data.py          # Fetch & clean public-domain Indian poetry into data/input.txt
│   └── train.py                 # Train char / bpe models, log metrics.json, save checkpoints
├── data/                        # Generated corpus & train/val metadata (gitignored raw cache if needed)
├── artifacts/                   # Saved checkpoints (char_gpt.pt, bpe_gpt.pt), tokenizers, metrics.json
├── frontend/                    # Vite + React + TypeScript + Tailwind CSS app
└── docs/superpowers/specs/      # Design docs
```

### Phase Breakdown (Learning & Delivery Rhythm)

#### Phase 1 — Virtual Environment, Corpus Prep & Tokenizers
- **Environment:** Create `.venv/` with PyTorch (CUDA), FastAPI, Uvicorn, Pydantic, pytest, and HTTP client (`httpx`/`requests`) for data download.
- **Data Prep (`scripts/prepare_data.py`):**
  - Downloads public-domain Indian lyrical poetry plain-text files from Project Gutenberg (primary: *Gitanjali* `#7164`, *The Gardener* `#6686`, *Fruit-Gathering* `#6522`, *Songs of Kabir* `#6519`, *Stray Birds* `#6524`; optional fallback/additions such as *The Crescent Moon* `#6520`), strips Gutenberg header/footer markers, normalizes whitespace, and writes `data/input.txt`.
  - Accepts `--custom-file <path>` to ingest any user-provided `.txt` file instead.
- **Tokenizers (`backend/nanogpt/tokenizers/`):**
  - `CharTokenizer`: deterministic sorted character vocabulary built from the corpus, with explicit handling (or `<unk>` fallback) for unseen prompt characters during inference.
  - `BPETokenizer`: from-scratch byte-level (or UTF-8 regex-split) BPE trainer learning merge rules up to a configurable `vocab_size` (default `512` — appropriate for ~400–600 KB so merges are frequent, readable, and embeddings stay compact; easily configurable via CLI). Serializes merges & vocab to JSON.
- **Phase 1 Verification & Walkthrough:** Run `pytest` on round-trip `decode(encode(x)) == x`, edge cases (unseen characters, empty strings), and print a clear comparison table of corpus character count, Char token count, BPE token count, and sample BPE subword merges.

#### Phase 2 — From-Scratch PyTorch GPT & Training Pipeline
- **Model (`backend/nanogpt/model.py`):**
  - Pre-LN causal Transformer with learned token embeddings (`wte`), learned positional embeddings (`wpe`), `n_layer` Transformer blocks (`LayerNorm` -> `CausalSelfAttention` -> residual, `LayerNorm` -> `GELU MLP` -> residual), final `LayerNorm`, and weight-tied `lm_head`.
  - `CausalSelfAttention.forward(x, return_attention=False)` computes scaled dot-product attention explicitly with a lower-triangular causal mask (`tril`), returning post-softmax dropout-free attention weights `[B, n_head, T, T]` when `return_attention=True` (needed for clean visualization at inference time).
  - Default architecture sized for 4 GB VRAM & fast demo iteration (builder may tune slightly based on observed loss):
    - Shared Transformer body: `n_layer = 4`, `n_head = 4`, `n_embd = 128`, `dropout = 0.1`.
    - **Context length (`Builder's Call`):** `block_size = 256` for **both** Char-GPT and BPE-GPT. Keeping `block_size = 256` across both models makes architectural capacity symmetric, comfortably fits typical poetic starter prompts plus up to `120` generated tokens inside one full causal window on 4 GB VRAM, and avoids sliding-window index shifts in the `T × T` attention inspector.
  - **Fair Evaluation Metric (BPC):** Alongside token-level cross-entropy loss and token perplexity ($\exp(\text{loss})$), `train.py` computes **bits-per-character**:
    $$\text{BPC} = \frac{\text{val\_loss} \times N_{\text{val\_tokens}}}{N_{\text{val\_chars}} \times \ln 2}$$
    so Char-GPT and BPE-GPT compression/modeling quality can be compared apples-to-apples.
- **Training CLI (`scripts/train.py`):**
  - Supports `--tokenizer char|bpe|all`, `--max-iters`, `--batch-size`, `--lr`, `--device cuda|cpu`.
  - Uses AdamW + cosine learning rate schedule with warmup, periodic validation evaluation, and saves `artifacts/{char,bpe}_ckpt.pt` (model state dict, config, tokenizer path) plus `artifacts/benchmarks.json` containing step-indexed loss/perplexity/BPC curves, parameter counts, and training throughput.
- **Phase 2 Verification & Walkthrough:** Unit tests for causal masking invariance (changing future token `t+1` must not alter logits or attention at `<= t`), checkpoint save/load, and actual GPU training run producing non-trivial poetry samples and `artifacts/benchmarks.json`.

#### Phase 3 — FastAPI Inference & Attention Inspection Backend
- **Incremental Causal Attention Optimization (Builder's Call / Key Design Detail):**
  - Because self-attention is causal, row `i` of `[n_layer, n_head, T, T]` only attends to keys `0..i` and **never changes** as subsequent tokens `i+1, i+2, ...` are generated.
  - Therefore, the SSE stream sends:
    1. An initial `prompt` event with prompt tokens and the prompt's lower-triangular attention slices `[n_layer][n_head][prompt_len][...]` (each row `i` length `i+1`).
    2. For each generated step `t`, a `token` event containing `{ step, token_id, token_text, top_k: [{token_id, token_text, prob}], attention_rows }` where `attention_rows` has shape `[n_layer][n_head][seq_len_t]` (only the new query token's attention weights over `0..seq_len_t - 1`).
    3. A `done` event (or `error` event on invalid input / cancellation).
  - This keeps SSE payloads tiny (`O(T)` per step instead of `O(T²)`), while allowing the frontend to reconstruct the exact full `[n_layer][n_head][T][T]` lower-triangular attention matrix in real time.
- **API Endpoints (`backend/app/main.py`):**
  - `GET /api/health`: loaded models (`char`, `bpe`), device, vocab sizes, parameter counts, context limits (`block_size`).
  - `GET /api/benchmarks`: returns `artifacts/benchmarks.json` (loss curves, perplexity, BPC, corpus compression stats).
  - `POST /api/tokenize/compare`: accepts `{ text: string }`, returns `{ char: { tokens, ids, count }, bpe: { tokens, ids, count }, compression_ratio }`.
  - `POST /api/generate/stream`: accepts `{ model: "char" | "bpe", prompt: string, max_new_tokens: int, temperature: float, top_k: int }`, validates bounds (`temperature > 0`, `top_k >= 1`, `prompt_len < block_size`), clamps `max_new_tokens` to `min(max_new_tokens, block_size - prompt_len)` so the sequence never overflows the exact `T × T` causal attention window (returning `effective_max_new_tokens` in the initial `prompt` event), and streams SSE events.
- **Phase 3 Verification & Walkthrough:** FastAPI `TestClient` tests covering `/api/health`, `/api/benchmarks`, `/api/tokenize/compare`, and SSE stream event ordering/shapes (including attention weight row sums ≈ 1.0).

#### Phase 4 — React + TypeScript + Tailwind Interactive Lab UI
- **Frontend Stack:** Vite + React + TypeScript + Tailwind CSS (`frontend/`).
- **UI Layout & Capabilities:**
  1. **Top Lab Bar:** Project title, model health/device badge, navigation tabs (**Playground & Attention Inspector** | **Tokenizer & Benchmarks**).
  2. **Playground & Attention Inspector View:**
     - **Left / Top Control Panel:** Model switcher (`BPE-GPT` vs `Char-GPT`), prompt input with 3–4 curated poetic starter prompts, `Temperature` slider (`0.1`–`2.0`), `Top-k` slider (`1`–`40`), `Max Tokens` slider (`16`–`120`), Generate / Stop button.
     - **Live Token Stream & Selection:** Displays prompt tokens and generated tokens as clickable chips (handling whitespace/newlines visibly so character-level tokens like spaces/newlines are easy to click and inspect). Clicking any token selects it as the active query token.
     - **Top-k Probability Inspector:** Horizontal probability bars showing the model's top-k candidate tokens and softmax probabilities at the selected generated token's step.
     - **Causal Attention Inspector:**
       - Layer selector (`Layer 0` .. `Layer N-1`) and Head selector (`Head 0` .. `Head H-1`), plus an **"All Heads Grid"** mode showing compact thumbnails of every head in the selected layer so users can spot patterns (e.g., previous-token heads, punctuation/line-break heads) at a glance.
       - **Token-Highlight View:** Highlights earlier tokens in the sequence proportionally to the selected query token's attention weight.
       - **Causal Heatmap Matrix (`T × T`):** Interactive lower-triangular heatmap (with future positions masked/dimmed) supporting hover inspection of exact `Query → Key: weight`.
  3. **Tokenizer & Benchmarks View:**
     - **Live BPE vs. Char Tokenizer Sandbox:** Type or paste any text and immediately view side-by-side color-coded token chips, token counts, and BPE compression ratio.
     - **Training & Perplexity Charts:** Interactive SVG/chart visualizations of Char-GPT vs. BPE-GPT train/val loss curves, token perplexity, and normalized **Bits-Per-Character (BPC)** comparison table.
- **Phase 4 Verification & Walkthrough:** TypeScript type-check (`tsc --noEmit`), production Vite build (`npm run build`), and end-to-end browser verification against the running FastAPI server (streaming generation, clicking tokens, switching layers/heads, and inspecting the benchmark/tokenizer tab).

---

## 6. Left to the Builder

- Exact Tailwind visual theme, typography, and chart implementation (lightweight custom SVG charts vs. a React charting library like Recharts).
- Exact Project Gutenberg book subset & regex cleaning details (if a specific Gutenberg mirror ID fails or yields noisy formatting, substitute cleanly from the listed Tagore/Naidu public-domain works so final corpus size is ~400–600 KB).
- Fine-tuning training iteration counts, learning rate, and BPE `vocab_size` within the 4 GB VRAM budget so both models converge visibly within a few minutes on the RTX 3050.
- Handling edge-case tokens in UI display (e.g., rendering `\n` as `↵` and leading/trailing spaces clearly in token chips and heatmap labels).
