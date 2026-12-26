# Agents Guide (`Agents.md`)

Instructions and repository invariants for AI coding agents working in `/home/bharat/MyOwn/Project/Nano`.

---

## 1. Project Snapshot

**nanoGPT Lab & Attention Inspector** is a from-scratch Transformer training and interpretability lab:
- **ML Core (`backend/nanogpt/`):** Custom character & byte-level BPE tokenizers, PyTorch causal GPT (`model.py`), and pure-NumPy inference runtime (`numpy_gpt.py`).
- **Scripts (`scripts/`):** Data preparation (`prepare_data.py`), RTX 3050 CUDA training (`train.py`), and `.pt` → `.npz` export (`export_weights.py`).
- **API (`backend/app/`, `backend/main.py`):** FastAPI SSE server streaming `O(T)` causal attention rows and top-k probabilities.
- **Frontend (`frontend/`):** React + TypeScript + Tailwind CSS UI (`ControlsPanel`, `TokenStream`, `TopKPanel`, `AttentionInspector`, `TokenizerSandbox`, `BenchmarkDashboard`).
- **Deployment (`vercel.json`):** Vercel Services *(Beta)* serving `frontend/` from CDN edge and `backend/` (`/api/*`) on Python 3.12.

---

## 2. Environment & Verification Commands

- **Python venv:** `.venv/` (system Python lacks `torch`).
- **Run all backend tests:** `.venv/bin/pytest -v` (config in `pytest.ini` sets `pythonpath = backend .`).
- **Run frontend tests & build:** `cd frontend && npx vitest run && npx tsc --noEmit && npm run build`.
- **Run dependency audits:** `.venv/bin/pip-audit -r backend/requirements.txt --strict` and `cd frontend && npm audit --audit-level=high`.
- **Run local dev servers:**
  - Backend: `.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000` (or `PYTHONPATH=backend .venv/bin/uvicorn main:app --port 8000`)
  - Frontend: `cd frontend && npm run dev` (proxies `/api` to `:8000`)

---

## 3. Non-Negotiable Invariants

1. **No Black-Box ML Libraries:** Never replace `CharTokenizer`, `BPETokenizer`, `GPT`, or `NumpyGPT` with `tiktoken`, `transformers`, or `datasets`.
2. **Keep Production Runtime Lightweight & Pickle-Free:** `backend/requirements.txt` must contain only pure-CPU inference packages (`fastapi`, `numpy`, `pydantic`). Never add `torch` to `backend/requirements.txt` (training deps live in `requirements-train.txt`), and never set `allow_pickle=True` in `np.load`.
3. **Preserve `O(T)` Incremental Attention SSE:** `event: prompt` sends lower-triangular slices; `event: token` sends only the new query row `[n_layer][n_head][cur_len]` plus lossless `decoded_text`.
4. **Update Exported Artifacts After Retraining:** Whenever `scripts/train.py` updates `artifacts/*_ckpt.pt`, run `.venv/bin/python scripts/export_weights.py` and copy updated `*.npz`, `*_config.json`, `*_tokenizer.json`, and `benchmarks.json` into `backend/artifacts/`.
5. **Follow TDD & Security Hygiene:** Write a failing test before any bugfix/feature, avoid React state updates inside updaters, keep CSP/headers in `vercel.json` intact, and never commit `.env.local`, `.venv/`, `data/raw/`, or `*.pt`.
6. **Vercel Firewall & Protected Actions:** Do not bypass human confirmation prompts on destructive or firewall-publishing CLI actions.

---

## 4. Reference Docs

- [PRD](file:///home/bharat/MyOwn/Project/Nano/docs/PRD.md) · [System Design](file:///home/bharat/MyOwn/Project/Nano/docs/System_Design.md) · [Architecture](file:///home/bharat/MyOwn/Project/Nano/docs/Architecture.md) · [Database](file:///home/bharat/MyOwn/Project/Nano/docs/Database.md) · [Security](file:///home/bharat/MyOwn/Project/Nano/docs/Security.md) · [Code Style](file:///home/bharat/MyOwn/Project/Nano/docs/Code_Style.md) · [Testing](file:///home/bharat/MyOwn/Project/Nano/docs/Testing.md)
