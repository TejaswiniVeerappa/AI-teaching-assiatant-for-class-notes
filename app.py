import os
from datetime import datetime
from typing import List, Optional

import streamlit as st
import shutil

from ai_teaching_assistant.core.transcribe import transcribe_audio
from ai_teaching_assistant.core.preprocess import clean_text
from ai_teaching_assistant.core.summarize import Summarizer
from ai_teaching_assistant.core.summarize_openai import OpenAISummarizer
from ai_teaching_assistant.core.keywords import extract_keywords, find_highlight_sentences
from ai_teaching_assistant.core.structure import build_structured_notes
from ai_teaching_assistant.core.documents import extract_text_from_path
from ai_teaching_assistant.core.questions import generate_questions

st.set_page_config(page_title="AI Teaching Assistant – Class Notes", layout="wide")

# Sidebar – configuration
st.sidebar.header("Configuration")
input_mode = st.sidebar.radio("Input Mode", ["Audio", "Text", "Documents"], index=1)
summary_level = st.sidebar.select_slider(
    "Summary Detail",
    options=["very short", "short", "medium", "detailed"],
    value="medium",
)
engine = st.sidebar.radio("Summarizer Engine", ["Local", "OpenAI"], index=0)
if engine == "Local":
    model_choice = st.sidebar.selectbox(
        "Local Model",
        [
            "sshleifer/distilbart-cnn-12-6",
            "facebook/bart-large-cnn",
            "t5-small",
        ],
        index=0,
        help="Use a lighter model for CPUs (distilbart/t5-small).",
    )
else:
    model_choice = st.sidebar.selectbox(
        "OpenAI Model",
        [
            "gpt-4o-mini",
            "gpt-4o",
        ],
        index=0,
        help="Requires OPENAI_API_KEY in environment or Streamlit secrets.",
    )

# Sidebar – connections & diagnostics
st.sidebar.divider()
st.sidebar.subheader("Connections")

# FFmpeg/Whisper status (for Audio mode)
ffmpeg_ok = shutil.which("ffmpeg") is not None
st.sidebar.write(f"FFmpeg: {'✅ available' if ffmpeg_ok else '❌ not found'}")
try:
    import whisper  # type: ignore
    whisper_ok = True
except Exception:
    whisper_ok = False
st.sidebar.write(f"Whisper: {'✅ installed' if whisper_ok else 'ℹ️ optional'}")

# OpenAI connection test (on demand)
if engine == "OpenAI":
    if st.sidebar.button("Test OpenAI Connection"):
        try:
            from openai import OpenAI  # type: ignore
            if not os.getenv("OPENAI_API_KEY"):
                st.sidebar.error("OPENAI_API_KEY is not set. See README to configure it.")
            else:
                client = OpenAI()
                # minimal test request
                _ = client.chat.completions.create(
                    model=model_choice,
                    messages=[{"role": "user", "content": "ping"}],
                    max_tokens=5,
                    temperature=0,
                )
                st.sidebar.success("OpenAI connected successfully.")
        except Exception as e:
            st.sidebar.error(f"OpenAI test failed: {e}")
max_section_tokens = st.sidebar.slider(
    "Section chunk size (tokens est.)", 256, 1024, 512, 64,
    help="Controls how the text is chunked for summarization.")
overlap_tokens = st.sidebar.slider("Chunk overlap (tokens est.)", 0, 256, 64, 16)
subject_terms = st.sidebar.text_input(
    "Subject keywords (comma-separated)",
    "",
    help="Boosts these terms in keyword extraction and sectioning.",
)

st.title("AI Teaching Assistant for Class Notes")
st.markdown(
    "Upload a lecture recording or paste lecture text to generate structured notes with headings, bullets, and highlights."
)

raw_text: Optional[str] = None

if input_mode == "Audio":
    audio_file = st.file_uploader("Upload lecture audio (wav/mp3/m4a)", type=["wav", "mp3", "m4a"]) 
    if audio_file is not None:
        with st.spinner("Transcribing audio… this may take a while for long files"):
            try:
                # Save to a temp buffer/file for transcription
                audio_bytes = audio_file.read()
                tmp_path = os.path.join(".tmp", f"upload_{datetime.utcnow().timestamp()}.{audio_file.name.split('.')[-1]}")
                os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
                with open(tmp_path, "wb") as f:
                    f.write(audio_bytes)
                text = transcribe_audio(tmp_path)
                raw_text = text
            except Exception as e:
                st.error(f"Transcription failed: {e}")
elif input_mode == "Text":
    raw_text = st.text_area("Paste lecture text", height=240, placeholder="Paste or type lecture content here…")
else:
    # Documents mode: upload one or more PDFs/DOCX/PPTX/TXT
    doc_files = st.file_uploader(
        "Upload documents (PDF, DOCX, PPTX, TXT)",
        type=["pdf", "docx", "pptx", "txt"],
        accept_multiple_files=True,
    )
    if doc_files:
        texts = []
        for df in doc_files:
            try:
                tmp_path = os.path.join(
                    ".tmp", f"doc_{datetime.utcnow().timestamp()}_{df.name}"
                )
                os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
                with open(tmp_path, "wb") as f:
                    f.write(df.read())
                doc_text = extract_text_from_path(tmp_path)
                if doc_text:
                    header = f"\n\n# Document: {df.name}\n\n"
                    texts.append(header + doc_text)
            except Exception as e:
                st.error(f"Failed to read {df.name}: {e}")
        raw_text = "\n\n".join(texts) if texts else None

col1, col2 = st.columns(2)
with col1:
    gen_notes = st.button("Generate Notes", type="primary")
with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    # Use modern rerun API (avoids experimental deprecation warnings)
    st.rerun()

if gen_notes:
    if not raw_text or not raw_text.strip():
        st.warning("Please provide audio, text, or documents before generating notes.")
        st.stop()

    with st.spinner("Processing and summarizing…"):
        cleaned = clean_text(raw_text)
        # Initialize summarizer
        if engine == "Local":
            summarizer = Summarizer(model_name=model_choice)
        else:
            try:
                summarizer = OpenAISummarizer(model=model_choice)
            except Exception as e:
                st.error(f"OpenAI engine not available: {e}")
                st.stop()
        # Summarize into sections and overall
        notes = summarizer.summarize_into_sections(
            cleaned,
            max_tokens=max_section_tokens,
            overlap_tokens=overlap_tokens,
            detail=summary_level,
            subject_terms=[t.strip() for t in subject_terms.split(',') if t.strip()],
        )
        # Keywords and highlights
        keywords = extract_keywords(cleaned, top_k=15, boost_terms=[t.strip() for t in subject_terms.split(',') if t.strip()])
        highlights = find_highlight_sentences(cleaned, keywords, top_n=5)
        # Important questions
        questions = generate_questions(
            cleaned,
            keywords,
            notes.sections,
            engine=engine,
            openai_model=model_choice if engine == "OpenAI" else None,
            top_n=10,
        )
        # Build structured markdown
        markdown = build_structured_notes(
            sections=notes.sections,
            overall_summary=notes.overall_summary,
            keywords=keywords,
            highlights=highlights,
            questions=questions,
        )

    st.success("Notes generated!")
    st.subheader("Preview")
    st.markdown(markdown)

    file_name = f"class_notes_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md"
    st.download_button(
        label="Download Markdown",
        data=markdown.encode("utf-8"),
        file_name=file_name,
        mime="text/markdown",
    )

    # Offer separate download for Important Questions
    try:
        # Render questions inline for quick copy
        if 'questions' in locals() and questions:
            st.subheader("Important Questions (Quick View)")
            st.write("\n".join(f"{i+1}. {q}" for i, q in enumerate(questions)))

            q_txt = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
            q_file = f"questions_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.txt"
            st.download_button(
                label="Download Questions (.txt)",
                data=q_txt.encode("utf-8"),
                file_name=q_file,
                mime="text/plain",
            )
    except Exception:
        # Non-fatal: if something goes wrong here, keep notes available
        pass

st.caption("Tip: For best results, provide clear audio or reasonably clean lecture text. Summarization runs on CPU by default.")
