# Data & Artifact Persistence (`Database.md`) — nanoGPT Lab & Attention Inspector

## 1. Storage Architecture Decision

**nanoGPT Lab & Attention Inspector intentionally uses zero external relational (SQL) or NoSQL databases.**  
Because the application is a stateless, single-user-friendly ML interpretability lab without user accounts or mutable user-generated records, all state is stored as **immutable, versioned ML artifacts on disk** loaded once into memory at FastAPI startup (`ModelRegistry` inside lifespan).

### Benefits of Artifact-Based Persistence
- **Zero cold-start DB connection overhead** on serverless deployments.
- **Reproducible benchmarks:** Logged training metrics and checkpoints remain coupled to exact model configs.
- **Safe read-only runtime:** Production serverless instances never write to local disk or require DB credentials.

---

## 2. Artifact Inventory & File Locations

| Artifact | Local Path | Tracked in Git? | Purpose |
|---|---|---|---|
| Raw downloads | `data/raw/pg*.txt` | No (`.gitignore`) | Cached Project Gutenberg source texts |
| Cleaned corpus | `data/input.txt` | No (`.gitignore`) | Combined training/validation corpus (`379,180` chars) |
| PyTorch checkpoints | `artifacts/{char,bpe}_ckpt.pt` | No (`.gitignore`) | Full PyTorch training checkpoints (`~3.2–3.4 MB` each) |
| Tokenizer vocab/merges | `backend/artifacts/{char,bpe}_tokenizer.json` | Yes | Deterministic character map / ordered BPE merge rules |
| Production weights | `backend/artifacts/{char,bpe}_weights.npz` | Yes | Compressed NumPy parameter archives (`~3.0–3.2 MB`, no pickle) |
| Model configs | `backend/artifacts/{char,bpe}_config.json` | Yes | Hyperparameters (`vocab_size`, `block_size`, `n_layer`, `n_head`, `n_embd`) |
| Training benchmarks | `backend/artifacts/benchmarks.json` | Yes | Corpus stats & step-by-step loss, perplexity, BPC logs |

---

## 3. Data & Artifact Schemas

### A. `char_tokenizer.json`
```json
{
  "type": "char",
  "chars": ["\n", " ", "!", "..."]
}
```
- Index `0` is reserved implicitly for `"<unk>"`; `chars[i]` maps to token ID `i + 1`.

### B. `bpe_tokenizer.json`
```json
{
  "type": "bpe",
  "vocab_size": 512,
  "merges": [
    [101, 32, 256],
    [116, 104, 257]
  ]
}
```
- Base bytes `0..255` form the initial alphabet; each `[p0, p1, new_id]` tuple records merge priority order (`256..511`).

### C. `{char,bpe}_config.json` & `{char,bpe}_weights.npz`
- **`*_config.json`:**
  ```json
  {
    "vocab_size": 512,
    "block_size": 256,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "dropout": 0.1,
    "tokenizer_type": "bpe"
  }
  ```
- **`*_weights.npz`:** Compressed float32 NumPy archive containing `transformer.wte.weight`, `transformer.wpe.weight`, `transformer.ln_f.{weight,bias}`, and per-layer `transformer.h.{0..3}.{ln_1,attn.c_attn,attn.c_proj,ln_2,mlp.c_fc,mlp.c_proj}`. (`lm_head.weight` is omitted because it shares weights with `transformer.wte.weight`.) Loaded strictly with `allow_pickle=False`.

### D. `benchmarks.json`
```json
{
  "corpus": { "chars": 379180, "lines": 10804, "train_chars": 341262, "val_chars": 37918 },
  "models": {
    "char": {
      "tokenizer_type": "char",
      "vocab_size": 96,
      "block_size": 256,
      "param_count": 833792,
      "compression_ratio": 1.0,
      "final_val_loss": 1.6511,
      "final_val_ppl": 5.213,
      "final_val_bpc": 2.382,
      "history": [{ "step": 0, "train_loss": 4.5664, "val_loss": 4.5905, "val_ppl": 98.548, "val_bpc": 6.6227 }]
    },
    "bpe": { "...": "..." }
  }
}
```
