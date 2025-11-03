from dataclasses import dataclass
from typing import List, Optional

import os

from .preprocess import chunk_text_by_tokens
from .summarize import Notes, Section, _DETAIL_TO_LENGTH


class OpenAISummarizer:
    """
    Summarizer backed by OpenAI Chat Completions. Requires OPENAI_API_KEY in env
    (or Streamlit secrets exposing it into env) before use.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        # Lazy import to avoid mandatory dependency if not used
        try:
            from openai import OpenAI  # type: ignore
        except Exception as e:
            raise ImportError(
                "The 'openai' package is required for OpenAI summarization. Install it with 'pip install openai'."
            ) from e

        # Check API key presence
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY not set. Set it in your environment or Streamlit secrets before using OpenAI engine."
            )

        self._client = OpenAI()

    def _summarize_chunk(self, text: str, detail: str) -> tuple[str, List[str], str]:
        """Return (title, bullets, paragraph) for a chunk."""
        min_l, max_l = _DETAIL_TO_LENGTH.get(detail, (120, 220))
        target = max(60, min(max_l, 220))
        prompt = f"""
You are an assistant that creates class notes. Summarize the following lecture text into:
- A concise section title (<= 10 words)
- 3-6 bullet points (short, factual)
- One short paragraph (~{target} words) summary

Text:
"""
        messages = [
            {"role": "system", "content": "You create accurate, concise class notes."},
            {"role": "user", "content": prompt + text},
        ]

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        content = resp.choices[0].message.content or ""
        # Simple parsing: expect sections labeled Title:, Bullets:, Summary:
        title = ""
        bullets: List[str] = []
        paragraph = ""
        for line in content.splitlines():
            l = line.strip()
            if not l:
                continue
            if l.lower().startswith("title:"):
                title = l.split(":", 1)[1].strip()
            elif l.startswith("-") or l.startswith("•"):
                bullets.append(l.lstrip("-• ").strip())
            elif l.lower().startswith("bullets:"):
                continue
            elif l.lower().startswith("summary:"):
                paragraph = l.split(":", 1)[1].strip()
            else:
                # If no markers, accumulate as paragraph
                paragraph += (" " if paragraph else "") + l

        if not title:
            title = (bullets[0] if bullets else paragraph[:40]).strip().rstrip(".:,;-")
        if not bullets and paragraph:
            # Fallback bullets: split paragraph into sentences
            bullets = [s.strip().rstrip(".") for s in paragraph.split(". ") if s.strip()][:5]
        return title, bullets[:8], paragraph

    def summarize_into_sections(
        self,
        text: str,
        max_tokens: int = 512,
        overlap_tokens: int = 64,
        detail: str = "medium",
        subject_terms: Optional[List[str]] = None,
    ) -> Notes:
        chunks = chunk_text_by_tokens(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        sections: List[Section] = []
        for ch in chunks:
            title, bullets, para = self._summarize_chunk(ch, detail)
            sections.append(Section(title=title, bullets=bullets, summary=para))

        overall_prompt = f"""
Create a cohesive overall summary (~200 words) for class notes from these section summaries:
"""
        messages = [
            {"role": "system", "content": "You create accurate, concise class notes."},
            {"role": "user", "content": overall_prompt + "\n\n" + "\n\n".join(s.summary for s in sections)},
        ]

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        overall = (resp.choices[0].message.content or "").strip()
        return Notes(sections=sections, overall_summary=overall)
