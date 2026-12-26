# Testing & Verification Guide — nanoGPT Lab & Attention Inspector

## 1. Test Pyramid & Coverage

| Layer | Framework | Location | What It Verifies |
|---|---|---|---|
| **Environment** | `pytest` | `backend/tests/test_env.py` | Local CUDA availability on RTX 3050 (`skipped` in CPU-only CI). |
| **Corpus Prep** | `pytest` | `backend/tests/test_prepare_data.py` | Gutenberg header/footer stripping, newline normalization, `--custom-file` ingestion. |
| **Tokenizers** | `pytest` | `backend/tests/test_tokenizers.py` | Char round-trip & `<unk>` fallback; BPE merge learning, lossless round-trip, save/load, early stop. |
| **PyTorch GPT** | `pytest` | `backend/tests/test_model.py` | Causal mask invariance (mutating `t+1` doesn't affect `<= t`), attention row sums `== 1.0`, `generate_step` shapes. |
| **NumPy Parity** | `pytest` | `backend/tests/test_numpy_gpt.py` | `NumpyGPT` logits and `[n_layer, n_head, T, T]` attention weights match PyTorch within `atol=1e-4`. |
| **Training & BPC** | `pytest` | `backend/tests/test_train.py` | `compute_bpc` math across char & compressed BPE sequences; end-to-end smoke training + checkpoint creation. |
| **FastAPI & SSE** | `pytest` | `backend/tests/test_api.py` | Missing-checkpoint `503`, empty-input `compression_ratio=1.0`, `422` prompt validation, `max_new_tokens` clamping, `O(T)` SSE row shapes, lossless UTF-8 `decoded_text`, `.npz`-only loading, SPA fallback. |
| **Frontend Logic** | `Vitest` | `frontend/src/utils/attention.test.ts`, `frontend/src/api/client.test.ts` | Immutable `AttentionMatrix` assembly, Pydantic 422 array error formatting, `event: error` & premature EOF stream handling. |
| **Type & Bundle** | `tsc` + `Vite` | `frontend/` | Zero TypeScript errors and clean production bundle compilation. |

---

## 2. Commands to Run Tests Locally

### Backend Suite (17 tests)
```bash
.venv/bin/pytest -v
```
*(In CPU-only CI without a GPU, run `pytest -v -k "not test_torch_cuda_available"` — 16 tests.)*

### Frontend Suite, Type-Check & Build
```bash
cd frontend
npx vitest run
npx tsc --noEmit
npm run build
```

### Dependency Security Audits
```bash
.venv/bin/pip-audit -r backend/requirements.txt --strict
cd frontend && npm audit --audit-level=high
```

---

## 3. Production & Browser E2E Verification Checklist

After deploying to Vercel (`https://nanogpt-lab.vercel.app`), verify:
1. `GET /` returns `HTTP 200` (`text/html`) with CSP and security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`).
2. `GET /api/health` returns `device: "cpu (numpy)"` with both `char` (`96` vocab, `833,792` params) and `bpe` (`512` vocab, `887,040` params) loaded.
3. `POST /api/generate/stream` streams `prompt` → `token*` → `done` with `O(T)` `attention_rows`.
4. Interactive UI checks in browser: **Generate & Inspect** renders clickable token pills, Top-k bars, and `T × T` causal heatmap; switching layers (`L0`–`L3`), heads (`H0`–`H3`), and query tokens updates highlights; **Tokenizer & Benchmarks** renders live BPE vs. Char diffs and Loss/BPC SVG charts with `0` console or HTTP errors.
