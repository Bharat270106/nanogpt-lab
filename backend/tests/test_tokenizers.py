from pathlib import Path
from backend.nanogpt.tokenizers.char import CharTokenizer
from backend.nanogpt.tokenizers.bpe import BPETokenizer


def test_char_tokenizer_roundtrip_and_unseen_unk(tmp_path: Path):
    tok = CharTokenizer.train("abc\n")
    ids = tok.encode("abz!")
    assert len(ids) == 4
    assert tok.decode(tok.encode("abc\n")) == "abc\n"
    assert tok.decode(ids) == "ab<unk><unk>"
    assert tok.encode("") == []
    path = tmp_path / "char.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode("abz!") == ids


def test_bpe_tokenizer_learns_merges_and_roundtrips(tmp_path: Path):
    corpus = (
        ("dil ki baat saaz aur raag\n" * 40)
        + ("geet sangeet preet manmeet\n" * 20)
        + ("chandni raat khwab sitaare\n" * 20)
    )
    tok = BPETokenizer.train(corpus, vocab_size=290)
    assert tok.vocab_size == 290
    sample = "dil ki baat aur raag — 123"
    encoded = tok.encode(sample)
    assert len(encoded) < len(sample.encode("utf-8"))
    assert tok.decode(encoded) == sample
    assert tok.encode("") == []
    path = tmp_path / "bpe.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(sample) == encoded
    assert [loaded.token_to_str(i) for i in encoded] == [tok.token_to_str(i) for i in encoded]


def test_bpe_stops_cleanly_when_no_pairs_remain():
    tok = BPETokenizer.train("ab cd", vocab_size=300)
    assert tok.vocab_size < 300
    assert tok.decode(tok.encode("ab cd")) == "ab cd"
