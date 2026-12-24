from pathlib import Path

import numpy as np
import torch

from backend.nanogpt.model import GPT, GPTConfig
from backend.nanogpt.numpy_gpt import NumpyGPT
from scripts.export_weights import export_checkpoint_to_npz


def test_numpy_gpt_matches_pytorch_logits_and_attentions(tmp_path: Path):
    torch.manual_seed(7)
    cfg = GPTConfig(vocab_size=40, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    pt_model = GPT(cfg).eval()

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save({"model_state_dict": pt_model.state_dict(), "config": cfg.to_dict(), "tokenizer_type": "char"}, ckpt_path)

    npz_path, cfg_path = export_checkpoint_to_npz(ckpt_path, tmp_path / "test_weights.npz", tmp_path / "test_config.json")
    np_model = NumpyGPT.from_files(npz_path, cfg_path)

    ids = [1, 5, 12, 3, 27, 9]
    idx_tensor = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        pt_logits, _, pt_attns = pt_model(idx_tensor, return_attentions=True)
        assert pt_attns is not None
        pt_last_logits = pt_logits[0, -1].numpy()
        pt_attn_stack = np.stack([a[0].numpy() for a in pt_attns], axis=0)

    np_last_logits, np_attn_stack = np_model.forward_with_attentions(ids)

    assert np_last_logits.shape == pt_last_logits.shape
    assert np_attn_stack.shape == pt_attn_stack.shape
    assert np.allclose(np_last_logits, pt_last_logits, atol=1e-4)
    assert np.allclose(np_attn_stack, pt_attn_stack, atol=1e-4)
