# Security Architecture & Hardening — nanoGPT Lab & Attention Inspector

This document details all application, supply-chain, repository, and platform security controls implemented across **nanoGPT Lab & Attention Inspector** (complementing the root [SECURITY.md](file:///home/bharat/MyOwn/Project/Nano/SECURITY.md)).

---

## 1. Runtime & Deserialization Security

- **Zero Pickle Deserialization in Production:** PyTorch `.pt` files rely on Python `pickle` unless carefully constrained. In production on Vercel, PyTorch is completely excluded; `backend/nanogpt/numpy_gpt.py` loads `.npz` weights strictly with `np.load(weights_path, allow_pickle=False)`, eliminating deserialization RCE vectors.
- **Disabled Interactive API Docs in Production:** `FastAPI(..., docs_url=None, redoc_url=None, openapi_url=None)` reduces unnecessary attack surface in production (`backend/app/main.py`).
- **Artifact Integrity Isolation:** `ModelRegistry._load_all` verifies `vocab_size` alignment between loaded weights and tokenizer JSON and isolates corrupt files without crashing server startup.

## 2. Input Validation & Resource Bounds

Enforced via Pydantic v2 schemas (`backend/app/schemas.py`) and `ModelRegistry.prepare_generation`:
- `TokenizeCompareRequest.text`: bounded to `max_length=10000` (prevents regex/BPE `O(L²)` CPU DoS).
- `GenerateRequest.prompt`: `min_length=1`, token length strictly `< block_size` (`256`), returning HTTP `422` otherwise.
- `GenerateRequest.temperature`: `0.05 <= temperature <= 3.0` (prevents `float32` softmax overflow/NaN).
- `GenerateRequest.top_k`: `1 <= top_k <= 512`.
- `GenerateRequest.max_new_tokens`: `1 <= max_new_tokens <= 256`, dynamically clamped at `block_size - prompt_len`.

## 3. HTTP Security Headers & CORS (`vercel.json` & `backend/app/main.py`)

Every response from `https://nanogpt-lab.vercel.app` enforces:
- `Content-Security-Policy`: `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'`
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`
- `Strict-Transport-Security: max-age=63072000; includeSubDomains; preload`
- **Strict CORS:** Production frontend and backend share one origin via Vercel Services (`allow_credentials=False`, local dev restricted to `http://localhost:5173` and `http://127.0.0.1:5173`).

## 4. Supply-Chain & CI Controls

- **Exact Dependency Pinning & Audits:**
  - `backend/requirements.txt` pins exact versions (`fastapi==0.168.4`, `numpy==2.5.5`, `pydantic==2.14.4`); verified clean with `pip-audit -r backend/requirements.txt --strict`.
  - `frontend/package-lock.json` locks exact npm trees; `vitest` upgraded to `5.1.2` so `npm audit --audit-level=high` reports `0 vulnerabilities`.
- **GitHub Repository Protections (`Bharat270106/nanogpt-lab`):**
  - `.github/workflows/ci-security.yml` runs `pytest`, `pip-audit`, `npm audit --audit-level=high`, `vitest`, `tsc --noEmit`, and `vite build` on every push and PR.
  - `.github/dependabot.yml` monitors `npm`, `pip`, and `github-actions` weekly.
  - Enabled on GitHub: Dependabot vulnerability alerts, Dependabot automated security updates, secret scanning, secret scanning push protection, and `main` branch protection (`strict: true`, `allow_force_pushes: false`, `allow_deletions: false`).

## 5. Vercel Platform & Firewall Posture

- `vercel security check --project nanogpt-lab --scope me-aed4`: `8/9` passing (git fork protection, preview deployment protection, PAT expiration, env vars); `members-no-mfa` requires enabling 2FA in your Vercel dashboard.
- **Rate Limiting (Staged):** A Vercel WAF rule (`"Rate limit generation API"`, `60 req / 60s` per IP on `/api/generate*`) is staged and awaiting human confirmation via:
  ```bash
  vercel firewall publish --confirm-name nanogpt-lab --effects-digest 7854f86af80a4e8e
  ```
