"""Download and clean public-domain Indian lyrical poetry into data/input.txt."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import httpx

GUTENBERG_SOURCES: list[tuple[str, int]] = [
    ("Gitanjali (Rabindranath Tagore)", 7164),
    ("The Gardener (Rabindranath Tagore)", 6686),
    ("Fruit-Gathering (Rabindranath Tagore)", 6522),
    ("Songs of Kabir (tr. Rabindranath Tagore)", 6519),
    ("Stray Birds (Rabindranath Tagore)", 6524),
    ("The Crescent Moon (Rabindranath Tagore)", 6520),
]

_START_RE = re.compile(r"\*\*\*\s*START OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END_RE = re.compile(r"\*\*\*\s*END OF (?:THE )?PROJECT GUTENBERG EBOOK.*?\*\*\*", re.IGNORECASE | re.DOTALL)


def clean_gutenberg_text(raw: str) -> str:
    """Strip Project Gutenberg header/footer boilerplate and normalize newlines."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    start_match = _START_RE.search(text)
    if start_match:
        text = text[start_match.end() :]
    end_match = _END_RE.search(text)
    if end_match:
        text = text[: end_match.start()]
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _fetch_gutenberg_book(book_id: int, raw_dir: Path) -> str:
    """Fetch plain text for a Project Gutenberg book, using local raw cache if present."""
    cache_path = raw_dir / f"pg{book_id}.txt"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")

    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    response = httpx.get(url, follow_redirects=True, timeout=30.0)
    response.raise_for_status()
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(response.text, encoding="utf-8")
    return response.text


def prepare_corpus(
    output_path: Path = Path("data/input.txt"),
    custom_file: Path | None = None,
    raw_dir: Path = Path("data/raw"),
    min_chars: int = 350_000,
) -> dict[str, int]:
    """Build a clean UTF-8 training corpus from a custom file or Project Gutenberg."""
    if custom_file is not None:
        raw = custom_file.read_text(encoding="utf-8")
        cleaned = clean_gutenberg_text(raw)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(cleaned, encoding="utf-8")
        return {
            "chars": len(cleaned),
            "lines": cleaned.count("\n") + (1 if cleaned else 0),
            "sources": 1,
        }

    parts: list[str] = []
    sources_ok = 0
    for title, book_id in GUTENBERG_SOURCES:
        try:
            raw = _fetch_gutenberg_book(book_id, raw_dir)
            cleaned = clean_gutenberg_text(raw)
            if cleaned:
                parts.append(cleaned)
                sources_ok += 1
        except Exception as exc:  # noqa: BLE001 - tolerate individual mirror failures
            print(f"[warn] Failed to fetch {title} (#{book_id}): {exc}")

    combined = "\n\n".join(parts).strip()
    if len(combined) < min_chars:
        raise RuntimeError(
            f"Collected only {len(combined)} chars from {sources_ok} sources (need >= {min_chars})."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(combined, encoding="utf-8")
    return {
        "chars": len(combined),
        "lines": combined.count("\n") + (1 if combined else 0),
        "sources": sources_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare public-domain Indian poetry corpus.")
    parser.add_argument("--custom-file", type=Path, default=None, help="Optional custom .txt corpus path")
    parser.add_argument("--output", type=Path, default=Path("data/input.txt"), help="Output corpus file")
    args = parser.parse_args()
    stats = prepare_corpus(output_path=args.output, custom_file=args.custom_file)
    print(f"Prepared {args.output}: {stats['chars']:,} chars, {stats['lines']:,} lines from {stats['sources']} source(s).")


if __name__ == "__main__":
    main()
