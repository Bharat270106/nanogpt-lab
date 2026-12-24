"""From-scratch byte-level Byte-Pair Encoding (BPE) tokenizer."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Regex pre-tokenization keeps whitespace, contractions, words, numbers, and punctuation cleanly separated.
_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of `pair` in `ids` with `new_id`."""
    out: list[int] = []
    i = 0
    n = len(ids)
    p0, p1 = pair
    while i < n:
        if i + 1 < n and ids[i] == p0 and ids[i + 1] == p1:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level BPE tokenizer trained directly via iterative pair merging."""

    def __init__(self, merges: dict[tuple[int, int], int]) -> None:
        self.merges: dict[tuple[int, int], int] = dict(merges)
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 for byte-level BPE, got {vocab_size}")

        # Count unique regex chunks so pair frequencies match full-corpus counting at ~50x higher speed.
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for chunk in _SPLIT_PATTERN.findall(text):
            chunk_bytes = tuple(chunk.encode("utf-8"))
            if chunk_bytes:
                chunk_counts[chunk_bytes] += 1

        merges: dict[tuple[int, int], int] = {}
        num_merges = vocab_size - 256

        # Represent working chunks as mutable lists paired with their corpus multiplicity.
        working: list[tuple[list[int], int]] = [(list(k), v) for k, v in chunk_counts.items()]

        for step in range(num_merges):
            stats: dict[tuple[int, int], int] = defaultdict(int)
            for ids, freq in working:
                for a, b in zip(ids, ids[1:]):
                    stats[(a, b)] += freq
            if not stats:
                break

            best_pair = max(stats, key=lambda p: (stats[p], -p[0], -p[1]))
            new_id = 256 + step
            merges[best_pair] = new_id

            p0, p1 = best_pair
            updated: list[tuple[list[int], int]] = []
            for ids, freq in working:
                if len(ids) >= 2 and p0 in ids and p1 in ids:
                    updated.append((_merge_pair(ids, best_pair, new_id), freq))
                else:
                    updated.append((ids, freq))
            working = updated

        return cls(merges=merges)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        ids = list(chunk_bytes)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        for chunk in _SPLIT_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab.get(i, b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_to_str(self, token_id: int) -> str:
        return self.vocab.get(token_id, b"").decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ordered_merges = [
            [p0, p1, idx]
            for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1])
        ]
        payload = {"type": "bpe", "vocab_size": self.vocab_size, "merges": ordered_merges}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        payload = json.loads(path.read_text(encoding="utf-8"))
        merges = {(int(p0), int(p1)): int(idx) for p0, p1, idx in payload["merges"]}
        return cls(merges=merges)
