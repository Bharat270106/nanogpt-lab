# Architecture — nanoGPT Lab & Attention Inspector

## 1. High-Level Component Architecture

The repository is structured as a decoupled monorepo with four layers: offline ML scripts, core Transformer library, FastAPI inference server, and React SPA frontend. Deployed production uses **Vercel Services** *(Beta on all plans)* to serve static frontend assets from the CDN edge while routing `/api/*` to the Python serverless backend.

```text
+-------------------------------------------------------------------------+
|                        Browser Client (React SPA)                       |
|  ControlsPanel ─▶ TokenStream ─▶ TopKPanel ─▶ AttentionInspector (Canvas)|
|  TokenizerSandbox ─▶ BenchmarkDashboard (SVG Charts)                    |
+------------------------------------+------------------------------------+
                                     │ HTTPS / SSE (/api/*)
+------------------------------------▼------------------------------------+
|                      Vercel Edge & Routing (vercel.json)                |
|  /* ──▶ frontend service (CDN Edge)   /api/* ──▶ backend service (Py)   |
+------------------------------------+------------------------------------+
                                     │
+------------------------------------▼------------------------------------+
|                    FastAPI Service (backend/app/)                       |
|  main.py (CORS, security headers, lifespan)                             |
|  schemas.py (Pydantic v2 bounds)                                        |
|  engine.py (ModelRegistry, SSE O(T) streaming, tokenizer compare)       |
+-------------------+----------------------------------+------------------+
                    │                                  │
        +-----------▼-----------+          +-----------▼-----------+
        | backend/nanogpt/      |          | backend/artifacts/    |
        | - tokenizers/{char,bpe}|         | - *_tokenizer.json    |
        | - numpy_gpt.py (prod) |          | - *_weights.npz       |
        | - model.py (PyTorch)  |          | - *_config.json       |
        +-----------------------+          | - benchmarks.json     |
                                           +-----------------------+
```

---

## 2. Repository Directory Map

| Path | Responsibility |
|---|---|
| `scripts/prepare_data.py` | Downloads & cleans Project Gutenberg poetry into `data/input.txt` (or `--custom-file`). |
| `scripts/train.py` | Trains `Char-GPT` and `BPE-GPT` with PyTorch CUDA, logs loss/perplexity/BPC to `benchmarks.json`. |
| `scripts/export_weights.py` | Exports PyTorch `.pt` checkpoints into pickle-free `.npz` + `*_config.json` files. |
| `backend/nanogpt/tokenizers/base.py` | Shared `BaseTokenizer` protocol (`encode`, `decode`, `token_to_str`, `save`, `load`). |
| `backend/nanogpt/tokenizers/char.py` | Character-level tokenizer with ID `0` reserved for `<unk>`. |
| `backend/nanogpt/tokenizers/bpe.py` | From-scratch regex pre-tokenized byte-level BPE trainer & encoder. |
| `backend/nanogpt/model.py` | PyTorch Pre-LN `GPT` (`CausalSelfAttention`, `MLP`, `Block`) returning attention tensors. |
| `backend/nanogpt/numpy_gpt.py` | Pure-NumPy inference runtime matching PyTorch logits/attentions without `torch`. |
| `backend/app/schemas.py` | Pydantic v2 request/response schemas and validation constraints. |
| `backend/app/engine.py` | `ModelRegistry`, dual PyTorch/NumPy forward adapter, and SSE stream generator. |
| `backend/app/main.py` | FastAPI app factory (`create_app`), lifespan loading, CORS, and security headers. |
| `backend/main.py` | Vercel Services entrypoint exporting `app` from `app.main`. |
| `backend/tests/` | `pytest` unit, parity, and FastAPI integration test suite. |
| `frontend/src/types/api.ts` | TypeScript interfaces mirroring `backend/app/schemas.py` and `benchmarks.json`. |
| `frontend/src/api/client.ts` | Typed `fetch` + `ReadableStream` SSE parser with Pydantic-422 & EOF error handling. |
| `frontend/src/utils/attention.ts` | Immutable lower-triangular attention matrix builder (`initAttentionMatrix`, `appendAttentionRow`). |
| `frontend/src/components/` | `ControlsPanel`, `TokenStream`, `TopKPanel`, `AttentionInspector`, `TokenizerSandbox`, `BenchmarkDashboard`. |
| `.github/` | CI/security audit workflow (`ci-security.yml`) and Dependabot config (`dependabot.yml`). |

---

## 3. Dependency Isolation & Build Topology

- **Local Development & Training (`requirements-train.txt`):** Includes `torch` (CUDA), `uvicorn[standard]`, `httpx`, `pytest`, `fastapi`, `numpy`, `pydantic`. Vite proxies `/api` to `http://127.0.0.1:8000`.
- **Production Serverless (`backend/requirements.txt`):** Strictly pinned `fastapi==0.168.4`, `numpy==2.5.5`, `pydantic==2.14.4`—excluding `torch`, `backend/tests/`, and `backend/nanogpt/model.py` via `vercel.json` and `.vercelignore`.
- **Frontend (`frontend/package.json`):** React 19, Vite 6, TypeScript 5.7, Tailwind CSS v4, Vitest 5.
