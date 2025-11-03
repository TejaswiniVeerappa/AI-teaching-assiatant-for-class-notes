from dataclasses import dataclass
from typing import List, Optional

from transformers import pipeline

from .preprocess import chunk_text_by_tokens


@dataclass
class Section:
    title: str
    bullets: List[str]
    summary: str


@dataclass
class Notes:
    sections: List[Section]
    overall_summary: str


_DETAIL_TO_LENGTH = {
    "very short": (20, 60),
    "short": (60, 120),
    "medium": (120, 220),
    "detailed": (220, 360),
}


class Summarizer:
    def __init__(self, model_name: str = "sshleifer/distilbart-cnn-12-6") -> None:
        self.model_name = model_name
        self._pipe = pipeline("summarization", model=model_name)

    def _summarize(self, text: str, detail: str) -> str:
        # Map desired detail to new-token lengths to avoid max_length warnings
        min_l, max_l = _DETAIL_TO_LENGTH.get(detail, (120, 220))
        min_new = max(16, min_l // 2)
        max_new = max(32, max_l)
        out = self._pipe(
            text,
            do_sample=False,
            min_new_tokens=min_new,
            max_new_tokens=max_new,
        )
        return out[0]["summary_text"].strip()

    def _title_from_summary(self, text: str) -> str:
        # crude title: take first ~10 words from summary
        words = text.split()
        title = " ".join(words[:10])
        return title.rstrip(".:,;-")

    def _bullets_from_summary(self, text: str) -> List[str]:
        # Split on ". " for bullets as a heuristic
        sents = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
        bullets = []
        for s in sents:
            s = s.rstrip(". ")
            if s:
                bullets.append(s)
        return bullets[:8]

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
            summ = self._summarize(ch, detail)
            title = self._title_from_summary(summ)
            bullets = self._bullets_from_summary(summ)
            sections.append(Section(title=title, bullets=bullets, summary=summ))

        # Overall summary from concatenated summaries (or original text if few chunks)
        overall_source = "\n".join([s.summary for s in sections]) if len(chunks) > 1 else text
        overall_summary = self._summarize(overall_source, detail)
        return Notes(sections=sections, overall_summary=overall_summary)
