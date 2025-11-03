import re
from typing import List, Tuple

SENT_SPLIT_REGEX = re.compile(r"""
        (?<=[.!?])\s+      # whitespace after sentence punctuation
    | \n{2,}              # blank lines
""", re.VERBOSE)


def clean_text(text: str) -> str:
    # Normalize whitespace and remove non-printable control chars
    t = text.replace("\r", "\n")
    t = re.sub(r"\t", " ", t)
    t = re.sub(r"\u00A0", " ", t)  # non-breaking space
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def split_into_sentences(text: str) -> List[str]:
    if not text:
        return []
    # Split by sentence endings and blank lines
    parts = re.split(SENT_SPLIT_REGEX, text)
    sentences = [p.strip() for p in parts if p and p.strip()]
    return sentences


def estimate_tokens(text: str) -> int:
    # Approximate tokens: words * 1.3
    words = len(text.split())
    return int(words * 1.3)


def chunk_text_by_tokens(text: str, max_tokens: int, overlap_tokens: int = 0) -> List[str]:
    sentences = split_into_sentences(text)
    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0
    approx_tokens_per_sentence = 20  # rough estimate for greedy packing

    for sent in sentences:
        sent_tokens = max(1, int(len(sent.split()) * 1.3))
        if current_tokens + sent_tokens > max_tokens and current:
            chunks.append(" ".join(current))
            # Overlap by last N tokens approx: keep some tail sentences
            if overlap_tokens > 0:
                keep = max(1, overlap_tokens // approx_tokens_per_sentence)
                current = current[-keep:]
                current_tokens = sum(max(1, int(len(s.split()) * 1.3)) for s in current)
            else:
                current = []
                current_tokens = 0
        current.append(sent)
        current_tokens += sent_tokens

    if current:
        chunks.append(" ".join(current))
    return chunks
