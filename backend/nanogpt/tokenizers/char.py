"""Character-level tokenizer with <unk> fallback for unseen prompt characters."""

from __future__ import annotations

import json
from pathlib import Path


class CharTokenizer:
    """Maps individual characters to integer IDs, reserving 0 for <unk>."""

    UNK_TOKEN = "<unk>"
    UNK_ID = 0

    def __init__(self, chars: list[str]) -> None:
        self.itos: dict[int, str] = {self.UNK_ID: self.UNK_TOKEN}
        self.stoi: dict[str, int] = {}
        for idx, ch in enumerate(chars, start=1):
            self.itos[idx] = ch
            self.stoi[ch] = idx

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def train(cls, text: str) -> CharTokenizer:
        chars = sorted(set(text))
        return cls(chars=chars)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [self.stoi.get(ch, self.UNK_ID) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(i, self.UNK_TOKEN) for i in ids)

    def token_to_str(self, token_id: int) -> str:
        return self.itos.get(token_id, self.UNK_TOKEN)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        chars = [self.itos[i] for i in range(1, len(self.itos))]
        payload = {"type": "char", "chars": chars}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(chars=payload["chars"])
