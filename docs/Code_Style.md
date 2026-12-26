# Code Style & Engineering Conventions — nanoGPT Lab & Attention Inspector

## 1. Core Principles

- **Own the ML Primitives:** Implement tokenization (`CharTokenizer`, `BPETokenizer`) and causal Transformer blocks (`CausalSelfAttention`, `GPT`, `NumpyGPT`) directly rather than wrapping `tiktoken`, `transformers`, or `datasets`.
- **Keep Functions Single-Purpose & Shallow:** Extract small helpers (e.g., `_merge_pair`, `compute_bpc`, `formatTokenLabel`, `drawAttentionCanvas`), use early returns for validation/guardrails, and avoid duplicating logic across PyTorch and NumPy inference paths.
- **Preserve Documentation Integrity:** Keep docstrings concise and focused on contracts/shapes; comment the non-obvious *why* (e.g., why `lm_head.weight` is omitted during `.npz` export or why `prompt` slices are lower-triangular).

## 2. Python Standards (`backend/`, `scripts/`)

- **Python Target:** Compatible with Python `3.12` (Vercel runtime) and `3.14` (local dev `.venv/`).
- **Typing:** Use `from __future__ import annotations`, explicit parameter/return type hints on all public functions/methods, and Pydantic v2 `BaseModel` + `Field` constraints in `backend/app/schemas.py`.
- **Import Roots:** `pytest.ini` sets `pythonpath = backend .`. Modules inside `backend/` import cleanly via `from app...` and `from nanogpt...` so `backend/` deploys standalone under Vercel Services.
- **Serialization Safety:** Never use `pickle` or `torch.load(..., weights_only=False)`. Always use `json`, `torch.load(..., weights_only=True)`, or `np.load(..., allow_pickle=False)`.

## 3. TypeScript & React Standards (`frontend/`)

- **Strict TypeScript:** `tsconfig.json` enforces `"strict": true`, `"noUnusedLocals": true`, `"noUnusedParameters": true`. Keep `frontend/src/types/api.ts` aligned 1:1 with `backend/app/schemas.py`.
- **React Purity:** Never trigger state setters (`setSelectedIdx`) inside another state updater (`setTokens(prev => ...)`), so components remain safe under `<StrictMode>`.
- **Immutability & Race Safety:** Treat attention matrices as immutable arrays (`initAttentionMatrix`, `appendAttentionRow`); gate async stream completion/error updates on `abortRef.current === controller`.
- **Rendering Performance:** Render `T × T` attention heatmaps and all-heads thumbnails on `<canvas>` rather than creating $O(T^2)$ DOM elements.
- **Token Label Clarity:** Use `formatTokenLabel` so invisible tokens (`\n` → `↵`, `" "` → `·`) remain inspectable as clickable chips, while rendering lossless `decoded_text` in prose previews.

## 4. Git & CI Hygiene

- Commit small, logically scoped changes (`feat:`, `fix:`, `refactor:`, `chore:`, `docs:`).
- Never commit `.venv/`, `.env.local`, `.vercel/`, `data/raw/`, `data/input.txt`, `artifacts/*.pt`, `frontend/node_modules/`, `frontend/dist/`, or `*.tsbuildinfo`.
