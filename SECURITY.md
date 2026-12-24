# Security Policy

## Supply Chain & Runtime Protections

- **No untrusted pickle deserialization in production:** The deployed inference runtime (`backend/nanogpt/numpy_gpt.py`) loads exported model weights strictly via `numpy.load(..., allow_pickle=False)`.
- **Pinned dependencies & automated audits:** Production Python dependencies (`requirements.txt`) and frontend lockfile (`frontend/package-lock.json`) are checked via `pip-audit`, `npm audit --audit-level=high`, and Dependabot.
- **Hardened HTTP & CSP headers:** Enforced in `vercel.json` (`Content-Security-Policy`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Strict-Transport-Security`, `Permissions-Policy`).
- **Input validation & rate limiting:** Request length, token window, and temperature bounds are enforced via Pydantic v2 schemas, alongside Vercel WAF rate limiting on `/api/generate/stream`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories or email the repository maintainer directly rather than opening a public issue.
