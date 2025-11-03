from pathlib import Path


def notes_markdown_to_file(markdown_text: str, out_path: str) -> str:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(markdown_text, encoding="utf-8")
    return str(p)
