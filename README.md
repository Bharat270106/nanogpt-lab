# nanoGPT Lab & Attention Inspector

An end-to-end Transformer engineering & mechanistic interpretability workbench built from scratch in **PyTorch**, **FastAPI**, and **React + TypeScript + Tailwind CSS**.

## What Is Built From Scratch

1. **Tokenizers (`backend/nanogpt/tokenizers/`)**
   - `CharTokenizer`: deterministic character vocabulary with `<unk>` fallback for unseen prompt characters.
   - `BPETokenizer`: byte-level Byte-Pair Encoding trained directly on the corpus via regex pre-tokenization and iterative pair merging (no `tiktoken` or `transformers`).
2. **Instrumented Causal GPT (`backend/nanogpt/model.py`)**
   - Pre-LN causal Transformer (`4 layers, 4 heads, 128 embd, block_size=256`, tied input/output embeddings) returning exact post-softmax self-attention weights `[B, n_head, T, T]`.
3. **Training & Fair Benchmarking (`scripts/`)**
   - `scripts/prepare_data.py`: fetches & cleans public-domain Indian lyrical poetry from Project Gutenberg (*Gitanjali*, *The Gardener*, *Fruit-Gathering*, *Songs of Kabir*, *Stray Birds*, *The Crescent Moon*) into `data/input.txt`, or ingests any custom `--custom-file`.
   - `scripts/train.py`: trains both `Char-GPT` and `BPE-GPT`, logging train/val loss, token perplexity, and **normalized Bits-Per-Character (BPC)** into `artifacts/benchmarks.json`.
4. **FastAPI SSE Streaming (`backend/app/`)**
   - Streams token-by-token generation with top-k probability distributions and **O(T) incremental causal attention rows** per step so the client reconstructs the full `T × T` causal attention tensor live.
5. **Interactive Lab UI (`frontend/`)**
   - Adjust `temperature` and `top_k`, click any generated token to inspect its softmax probabilities, explore per-layer / per-head causal heatmaps + all-heads overview grid, and compare BPE vs. Character tokenization & BPC training curves.

## Quick Start

### 1. Run Backend Tests
```bash
PYTHONPATH=. .venv/bin/pytest backend/tests/ -v
```

### 2. Re-prepare Corpus or Retrain Models (optional — checkpoints already trained)
```bash
PYTHONPATH=. .venv/bin/python scripts/prepare_data.py
PYTHONPATH=. .venv/bin/python scripts/train.py --tokenizer all --max-iters 2000
```

### 3. Start Backend & Frontend
Terminal 1 (FastAPI on `:8000`):
```bash
PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (React + Vite on `:5173`):
```bash
cd frontend && npm run dev
```

Open `http://localhost:5173` in your browser.
