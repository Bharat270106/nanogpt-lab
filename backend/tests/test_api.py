import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.nanogpt.model import GPT, GPTConfig
from backend.nanogpt.tokenizers.char import CharTokenizer


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_str = line[len("data:") :].strip()
        if data_str:
            events.append((event_name, json.loads(data_str)))
    return events


def _write_tiny_char_artifact(artifacts_dir: Path, block_size: int = 16) -> None:
    tok = CharTokenizer.train("abcd \n")
    tok.save(artifacts_dir / "char_tokenizer.json")
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    model = GPT(cfg)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": cfg.to_dict(), "tokenizer_type": "char"},
        artifacts_dir / "char_ckpt.pt",
    )


def test_missing_checkpoints_boot_and_return_503(tmp_path: Path):
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["models"]["char"] is None
        assert body["models"]["bpe"] is None

        bench = client.get("/api/benchmarks")
        assert bench.status_code == 404

        gen = client.post(
            "/api/generate/stream",
            json={"model": "char", "prompt": "ab", "max_new_tokens": 4, "temperature": 1.0, "top_k": 5},
        )
        assert gen.status_code == 503


def test_tokenize_compare_empty_and_nonempty(tmp_path: Path):
    _write_tiny_char_artifact(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        empty_resp = client.post("/api/tokenize/compare", json={"text": ""})
        assert empty_resp.status_code == 200
        empty_data = empty_resp.json()
        assert empty_data["char"]["count"] == 0
        assert empty_data["bpe"]["count"] == 0
        assert empty_data["compression_ratio"] == 1.0


def test_generate_stream_validation_clamping_and_incremental_attention(tmp_path: Path):
    _write_tiny_char_artifact(tmp_path, block_size=16)
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        empty_prompt = client.post(
            "/api/generate/stream",
            json={"model": "char", "prompt": "", "max_new_tokens": 5, "temperature": 1.0, "top_k": 3},
        )
        assert empty_prompt.status_code == 422

        oversized = client.post(
            "/api/generate/stream",
            json={"model": "char", "prompt": "a" * 16, "max_new_tokens": 5, "temperature": 1.0, "top_k": 3},
        )
        assert oversized.status_code == 422

        resp = client.post(
            "/api/generate/stream",
            json={"model": "char", "prompt": "abcd", "max_new_tokens": 100, "temperature": 1.0, "top_k": 3},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events[0][0] == "prompt"
        prompt_payload = events[0][1]
        assert prompt_payload["effective_max_new_tokens"] == 12
        assert prompt_payload["clamped"] is True
        assert len(prompt_payload["tokens"]) == 4
        # Prompt lower-triangular attention: [layer=2][head=2][row=4][col=row+1]
        assert len(prompt_payload["attentions"]) == 2
        assert len(prompt_payload["attentions"][0][0][3]) == 4

        token_events = [payload for name, payload in events if name == "token"]
        assert len(token_events) == 12
        for k, tok_evt in enumerate(token_events):
            assert tok_evt["step"] == k
            assert len(tok_evt["top_k"]) <= 3
            rows = tok_evt["attention_rows"]
            assert len(rows) == 2
            for layer_rows in rows:
                assert len(layer_rows) == 2
                for head_row in layer_rows:
                    assert len(head_row) == 4 + k + 1
                    assert abs(sum(head_row) - 1.0) < 1e-4

        assert events[-1][0] == "done"
        assert events[-1][1]["total_tokens"] == 16


def test_bpe_stream_emits_lossless_decoded_text_for_multibyte_utf8(tmp_path: Path):
    from backend.nanogpt.tokenizers.bpe import BPETokenizer

    tok = BPETokenizer.train("a—b’c\n" * 5, vocab_size=260)
    tok.save(tmp_path / "bpe_tokenizer.json")
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    model = GPT(cfg)
    torch.save(
        {"model_state_dict": model.state_dict(), "config": cfg.to_dict(), "tokenizer_type": "bpe"},
        tmp_path / "bpe_ckpt.pt",
    )

    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        resp = client.post(
            "/api/generate/stream",
            json={"model": "bpe", "prompt": "a—b", "max_new_tokens": 3, "temperature": 1.0, "top_k": 5},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events[0][0] == "prompt"
        assert events[0][1]["decoded_text"] == "a—b"
        token_events = [p for n, p in events if n == "token"]
        assert len(token_events) == 3
        all_ids = [t["id"] for t in events[0][1]["tokens"]] + [e["token"]["id"] for e in token_events]
        assert token_events[-1]["decoded_text"] == tok.decode(all_ids)


def test_api_serves_from_npz_without_pt_checkpoint(tmp_path: Path):
    from scripts.export_weights import export_checkpoint_to_npz

    _write_tiny_char_artifact(tmp_path, block_size=16)
    export_checkpoint_to_npz(
        tmp_path / "char_ckpt.pt",
        tmp_path / "char_weights.npz",
        tmp_path / "char_config.json",
    )
    (tmp_path / "char_ckpt.pt").unlink()  # remove .pt so only .npz remains

    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["models"]["char"]["block_size"] == 16
        resp = client.post(
            "/api/generate/stream",
            json={"model": "char", "prompt": "ab", "max_new_tokens": 4, "temperature": 0.8, "top_k": 3},
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert events[0][0] == "prompt"
        assert sum(1 for n, _ in events if n == "token") == 4
        assert events[-1][0] == "done"


def test_spa_static_fallback_serves_index_without_swallowing_api_404(tmp_path: Path):
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>nanoGPT Lab</body></html>", encoding="utf-8")

    app = create_app(artifacts_dir=tmp_path, frontend_dist_dir=dist_dir)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "nanoGPT Lab" in root.text

        spa = client.get("/benchmarks")
        assert spa.status_code == 200
        assert "nanoGPT Lab" in spa.text

        missing_api = client.get("/api/nonexistent")
        assert missing_api.status_code == 404
