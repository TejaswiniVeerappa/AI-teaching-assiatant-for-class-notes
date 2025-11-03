from __future__ import annotations

import os
from typing import Optional


def extract_text_from_pdf(path: str) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing dependency: pypdf. Install with 'pip install pypdf'.") from e
    try:
        reader = PdfReader(path)
        texts = []
        for page in reader.pages:
            t = page.extract_text() or ""
            texts.append(t)
        return "\n\n".join(texts).strip()
    except Exception as e:
        raise RuntimeError(f"Failed to read PDF: {e}")


def extract_text_from_docx(path: str) -> str:
    try:
        import docx  # python-docx
    except Exception as e:
        raise RuntimeError("Missing dependency: python-docx. Install with 'pip install python-docx'.") from e
    try:
        d = docx.Document(path)
        paras = [p.text for p in d.paragraphs if p.text and p.text.strip()]
        return "\n".join(paras).strip()
    except Exception as e:
        raise RuntimeError(f"Failed to read DOCX: {e}")


def extract_text_from_pptx(path: str) -> str:
    try:
        from pptx import Presentation  # type: ignore
    except Exception as e:
        raise RuntimeError("Missing dependency: python-pptx. Install with 'pip install python-pptx'.") from e
    try:
        prs = Presentation(path)
        texts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    t = (shape.text or "").strip()
                    if t:
                        texts.append(t)
        return "\n\n".join(texts).strip()
    except Exception as e:
        raise RuntimeError(f"Failed to read PPTX: {e}")


def extract_text_from_txt(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        raise RuntimeError(f"Failed to read TXT: {e}")


def extract_text_from_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext == "pdf":
        return extract_text_from_pdf(path)
    if ext == "docx":
        return extract_text_from_docx(path)
    if ext == "pptx":
        return extract_text_from_pptx(path)
    if ext == "txt":
        return extract_text_from_txt(path)
    raise RuntimeError(f"Unsupported document type: .{ext}")
