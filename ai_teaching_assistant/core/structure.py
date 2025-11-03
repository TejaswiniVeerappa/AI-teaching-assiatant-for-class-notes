from typing import List, Optional

from .summarize import Section


def build_structured_notes(
    sections: List[Section],
    overall_summary: str,
    keywords: List[str],
    highlights: List[str],
    questions: Optional[List[str]] = None,
) -> str:
    md: List[str] = []
    md.append("# Class Notes")
    md.append("")

    if overall_summary:
        md.append("## Overview")
        md.append("")
        md.append(overall_summary)
        md.append("")

    if keywords:
        md.append("## Keywords")
        md.append("")
        md.append(", ".join(f"`{k}`" for k in keywords))
        md.append("")

    if highlights:
        md.append("## Highlights")
        md.append("")
        for h in highlights:
            md.append(f"- **{h}**")
        md.append("")

    if questions:
        md.append("## Important Questions")
        md.append("")
        for q in questions:
            md.append(f"1. {q}")
        md.append("")

    md.append("## Details")
    md.append("")
    for i, sec in enumerate(sections, start=1):
        title = sec.title or f"Section {i}"
        md.append(f"### {title}")
        md.append("")
        if sec.bullets:
            for b in sec.bullets:
                md.append(f"- {b}")
            md.append("")
        else:
            md.append(sec.summary)
            md.append("")

    return "\n".join(md)
