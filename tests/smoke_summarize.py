import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai_teaching_assistant.core.summarize import Summarizer

text = (
    "Artificial intelligence in education helps automate note making and personalize learning. "
    "It supports teachers with efficient tools and assists students with better study aids."
)

sumr = Summarizer(model_name="t5-small")
out = sumr.summarize_into_sections(text, max_tokens=128, overlap_tokens=16, detail="short")
print("SECTIONS:", len(out.sections))
print("OVERALL:", out.overall_summary[:120].replace("\n", " "))
