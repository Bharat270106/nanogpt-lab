import torch
from backend.nanogpt.model import GPT, GPTConfig


def test_causal_mask_invariance_and_attention_weights():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    model = GPT(cfg).eval()
    x1 = torch.randint(0, 64, (1, 8))
    x2 = x1.clone()
    x2[0, 5:] = (x2[0, 5:] + 1) % 64  # mutate future tokens >= 5

    logits1, loss1, attns1 = model(x1, return_attentions=True)
    logits2, _, attns2 = model(x2, return_attentions=True)

    assert loss1 is None
    assert logits1.shape == (1, 8, 64)
    assert attns1 is not None and attns2 is not None
    assert len(attns1) == 2
    assert attns1[0].shape == (1, 4, 8, 8)
    # Causal invariance for positions 0..4
    assert torch.allclose(logits1[:, :5, :], logits2[:, :5, :], atol=1e-5)
    # Attention rows sum to 1.0 and upper triangle is strictly 0.0
    row_sums = attns1[0].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    upper = torch.triu(attns1[0], diagonal=1)
    assert torch.all(upper == 0.0)


def test_generate_step_top_k_and_step_attention_rows():
    torch.manual_seed(42)
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    model = GPT(cfg).eval()
    idx = torch.randint(0, 32, (1, 5))

    next_id, top_k_probs, step_rows = model.generate_step(idx, temperature=0.8, top_k=5)
    assert 0 <= next_id < 32
    assert len(top_k_probs) == 5
    assert sum(p for _, p in top_k_probs) <= 1.0001
    assert any(tid == next_id for tid, _ in top_k_probs)
    assert step_rows.shape == (2, 4, 5)
    assert torch.allclose(step_rows.sum(dim=-1), torch.ones(2, 4), atol=1e-5)

    inspected = model.inspect_sequence(idx)
    assert inspected.shape == (2, 4, 5, 5)
    assert model.num_parameters() > 0
    assert model.transformer["wte"].weight is model.lm_head.weight
