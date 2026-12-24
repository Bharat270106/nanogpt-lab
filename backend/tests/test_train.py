import math
from pathlib import Path
from scripts.train import compute_bpc, train_model


def test_compute_bpc_identity_for_char_and_scaled_for_bpe():
    # For char model (1 token == 1 char), BPC == val_loss / ln(2)
    assert math.isclose(compute_bpc(1.386294, 1000, 1000), 2.0, rel_tol=1e-4)
    # For 4 chars/token compression, BPC is divided by 4
    assert math.isclose(compute_bpc(2.772588, 250, 1000), 1.0, rel_tol=1e-4)


def test_train_model_tiny_smoke_run(tmp_path: Path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_text(("O my heart sings in the quiet night\n" * 60), encoding="utf-8")
    art = tmp_path / "artifacts"
    summary = train_model(
        tokenizer_type="char",
        data_path=corpus,
        artifacts_dir=art,
        max_iters=6,
        batch_size=8,
        bpe_vocab_size=300,
        device="cpu",
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
    )
    assert (art / "char_ckpt.pt").exists()
    assert (art / "char_tokenizer.json").exists()
    assert (art / "benchmarks.json").exists()
    assert len(summary["history"]) >= 2
    assert summary["final_val_bpc"] > 0
