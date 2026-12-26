# Product Requirements Document (PRD) — nanoGPT Lab & Attention Inspector

**Product Name:** nanoGPT Lab & Attention Inspector  
**Owner:** Bharat Patel (`@Bharat270106`)  
**Repository:** https://github.com/Bharat270106/nanogpt-lab  
**Live Production URL:** https://nanogpt-lab.vercel.app  
**Portfolio Integration:** https://bharat-patel-portfolio.vercel.app  
**Status:** Shipped (v0.1.0)

---

## 1. Problem Statement & Vision

Most student LLM projects wrap a hosted API (OpenAI/Anthropic) and offer little insight into how Transformers actually tokenize text, compute causal self-attention, or sample next tokens. **nanoGPT Lab & Attention Inspector** replaces black-box API calls with an end-to-end, from-scratch Transformer workbench: custom character and BPE tokenizers, PyTorch GPT models trained on public-domain Indian lyrical poetry, an instrumented FastAPI SSE backend, and an interactive React + TypeScript + Tailwind UI.

## 2. Target Audience & Personas

- **ML / SWE Interviewers & Recruiters:** Evaluate first-principles understanding of Transformer internals (causal masking, multi-head self-attention, BPE merges, temperature/top-k sampling, and normalized cross-vocab evaluation via Bits-Per-Character).
- **Students & ML Learners:** Explore how changing `temperature` and `top_k` reshapes probability distributions and how different attention heads specialize across layers.

## 3. Core Functional Requirements

| ID | Feature | Description | Acceptance Criteria |
|---|---|---|---|
| **FR-1** | **Public-Domain Poetry Corpus** | Fetch and clean public-domain Indian lyrical poetry (*Gitanjali*, *The Gardener*, *Fruit-Gathering*, *Songs of Kabir*, *Stray Birds*, *The Crescent Moon*) into `data/input.txt`, with `--custom-file` support. | Produces `379,180` chars (`10,804` lines) stripped of Gutenberg headers/footers. |
| **FR-2** | **From-Scratch Tokenizers** | Implement `CharTokenizer` (with `<unk>` fallback) and byte-level regex-split `BPETokenizer` without `tiktoken` or `transformers`. | Lossless round-trip `decode(encode(x)) == x`; `BPETokenizer` learns `512` vocab tokens achieving `~2.13×` compression on corpus. |
| **FR-3** | **Instrumented GPT Training** | Train comparable `Char-GPT` and `BPE-GPT` (`4L, 4H, 128d, ctx=256`) on RTX 3050 CUDA, logging train/val loss, token perplexity, and normalized **Bits-Per-Character (BPC)**. | Both models converge and export checkpoints + `benchmarks.json`; causal invariance unit tests pass. |
| **FR-4** | **Token-by-Token SSE Streaming** | FastAPI `POST /api/generate/stream` streams prompt tokens, generated tokens, `top_k` softmax candidates, lossless `decoded_text`, and `O(T)` incremental attention rows. | Clamps `max_new_tokens` cleanly at `block_size - prompt_len`; rejects empty or `>= block_size` prompts with HTTP `422`. |
| **FR-5** | **Interactive Attention Inspector UI** | React UI lets users toggle `BPE-GPT` / `Char-GPT`, adjust `temperature` (`0.1–2.0`), `top_k` (`1–40`), `max_new_tokens` (`16–120`), click any token chip, inspect Top-k bars, and explore layer/head `T × T` causal heatmaps + all-heads overview. | Renders smooth `<canvas>` heatmaps with hover tooltips (`Query[i] → Key[j]: weight`) and token-highlight overlays. |
| **FR-6** | **Tokenizer Sandbox & BPC Benchmarks** | Live side-by-side BPE vs. Char token comparison on arbitrary text, plus SVG Loss & BPC curves and summary metrics table. | Live debounced comparison handles empty text (`ratio = 1.0`) and renders real metrics from `benchmarks.json`. |
| **FR-7** | **Public Serverless Deployment** | Deploy publicly on Vercel with CDN edge static frontend and lightweight pure-NumPy (`allow_pickle=False`) FastAPI backend. | Publicly reachable at `https://nanogpt-lab.vercel.app` with 0 console/network errors and all security headers active. |

## 4. Non-Functional Requirements

- **Latency & Payload Efficiency:** Stream `O(T)` attention rows per step instead of `O(T²)` full matrices; serve static frontend assets from Vercel CDN edge (`< 1s` initial load).
- **Hardware Fit:** Training fits comfortably in `4 GB VRAM` (`NVIDIA GeForce RTX 3050 Laptop GPU`).
- **Security:** Zero `pickle` deserialization in production (`np.load(..., allow_pickle=False)`), pinned audited dependencies (`0` npm/pip high/critical CVEs), strict CSP & HTTP security headers, input length bounds, and GitHub/Vercel security controls.

## 5. Non-Goals (Explicitly Out of Scope)

- Live in-browser GPU training orchestration or multi-user dataset uploads.
- Multi-GPU distributed training (DDP) or large-scale general-knowledge pretraining.
- Authentication/user accounts (public read/inspect portfolio lab).

## 6. Success Metrics

- **Fair Compression Advantage:** `BPE-GPT` (`2.3180 BPC`) outperforms `Char-GPT` (`2.3820 BPC`) when normalized fairly across vocabularies (`2.13×` sequence compression).
- **Reliability:** `17/17` backend tests and `3/3` frontend Vitest tests passing in CI, verified live in browser across local and Vercel production environments.
