from pathlib import Path
from scripts.prepare_data import clean_gutenberg_text, prepare_corpus


def test_clean_gutenberg_strips_boilerplate_and_normalizes():
    raw = (
        "The Project Gutenberg eBook\r\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK GITANJALI ***\r\n"
        "\r\n\r\n\r\n"
        "Where the mind is without fear\r\n\r\n\r\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK GITANJALI ***\r\n"
        "End boilerplate"
    )
    cleaned = clean_gutenberg_text(raw)
    assert "Project Gutenberg" not in cleaned
    assert "End boilerplate" not in cleaned
    assert cleaned == "Where the mind is without fear"


def test_prepare_corpus_custom_file(tmp_path: Path):
    src = tmp_path / "custom.txt"
    src.write_text("Raag Bhairavi\n\n\nDil ki baat\n", encoding="utf-8")
    out = tmp_path / "input.txt"
    stats = prepare_corpus(output_path=out, custom_file=src)
    assert out.exists()
    assert stats["sources"] == 1
    assert stats["chars"] == len(out.read_text(encoding="utf-8"))
