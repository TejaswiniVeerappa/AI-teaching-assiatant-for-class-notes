import os
import sys

# Ensure project root is on sys.path so package imports work when running directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ai_teaching_assistant.core.preprocess import clean_text, split_into_sentences, chunk_text_by_tokens

sample = (
    "AI in education improves learning outcomes.\n\n"
    "It enables automated note-making and personalized feedback!\n"
    "This is great for students? Yes, it is."
)

print("RAW:", repr(sample))
print("CLEAN:", repr(clean_text(sample)))
print("SENTS:", split_into_sentences(sample))
print("CHUNKS:", chunk_text_by_tokens(sample, max_tokens=50, overlap_tokens=10))
