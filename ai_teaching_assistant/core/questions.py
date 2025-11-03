from __future__ import annotations

from typing import List, Optional
import os

from .summarize import Section


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for it in items:
        key = it.strip().rstrip("? ")
        if not key or key.lower() in seen:
            continue
        seen.add(key.lower())
        out.append(key + "?")
    return out


def _generate_questions_local(
    keywords: List[str], sections: List[Section], top_n: int = 10
) -> List[str]:
    questions: List[str] = []

    # From keywords
    for kw in keywords[:5]:
        if len(kw.split()) <= 5:
            questions.append(f"What is {kw}?")
    for kw in keywords[5:8]:
        if len(kw.split()) <= 6:
            questions.append(f"How does {kw} work?")

    # From section titles
    for sec in sections[:5]:
        title = (sec.title or "this topic").rstrip(".:,;-")
        questions.append(f"What are the key points of {title}?")

    # From bullet content (first bullet per section)
    for sec in sections:
        if sec.bullets:
            first = sec.bullets[0].rstrip(".: ")
            if len(first.split()) > 3:
                questions.append(f"Why is {first} important?")

    questions = _dedupe_keep_order(questions)
    return questions[:top_n]


def _generate_questions_openai(
    text: str,
    keywords: List[str],
    sections: List[Section],
    model: str = "gpt-4o-mini",
    top_n: int = 10,
) -> List[str]:
    try:
        from openai import OpenAI  # type: ignore
    except Exception as e:
        # Fallback to local if SDK missing
        return _generate_questions_local(keywords, sections, top_n)

    if not os.getenv("OPENAI_API_KEY"):
        return _generate_questions_local(keywords, sections, top_n)

    client = OpenAI()
    kw_str = ", ".join(keywords[:12])
    outline = "\n".join(f"- {s.title}: {', '.join(s.bullets[:3])}" for s in sections[:6])
    prompt = f"""
Generate {top_n} important study questions for a student based on the lecture content.
Focus on conceptual understanding and exam-style questions. Use a numbered list.

Keywords to emphasize: {kw_str}
Outline:\n{outline}
"""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful teaching assistant."},
                {"role": "user", "content": prompt + "\n\nLecture text:\n" + text[:12000]},
            ],
            temperature=0.3,
        )
        content = (resp.choices[0].message.content or "").strip()
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        # Extract questions from numbered or dashed lines
        qs: List[str] = []
        for ln in lines:
            # Remove leading numbering like '1. ' or '1) '
            cleaned = ln
            if cleaned[0:2].isdigit():
                cleaned = cleaned.split(" ", 1)[-1]
            cleaned = cleaned.lstrip("-• ")
            if not cleaned.endswith("?"):
                cleaned = cleaned.rstrip(".") + "?"
            qs.append(cleaned)
        return _dedupe_keep_order(qs)[:top_n]
    except Exception:
        return _generate_questions_local(keywords, sections, top_n)


def generate_questions(
    text: str,
    keywords: List[str],
    sections: List[Section],
    engine: str = "Local",
    openai_model: Optional[str] = None,
    top_n: int = 10,
) -> List[str]:
    if engine.lower() == "openai":
        return _generate_questions_openai(
            text, keywords, sections, model=openai_model or "gpt-4o-mini", top_n=top_n
        )
    return _generate_questions_local(keywords, sections, top_n)
