"""Common tokenizer protocol for character and BPE tokenizers."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class BaseTokenizer(Protocol):
    """Minimal shared interface implemented by all nanoGPT tokenizers."""

    @property
    def vocab_size(self) -> int: ...

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: list[int]) -> str: ...

    def token_to_str(self, token_id: int) -> str: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> BaseTokenizer: ...
