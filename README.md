# AI Teaching Assistant for Class Notes

Turn lecture audio, pasted text, or uploaded documents into clean, structured study notes—complete with overview, keywords, highlights, important questions, and detailed sections.

- Inputs: Audio (wav/mp3/m4a), Text, or Documents (PDF/DOCX/PPTX/TXT)
- Engines: Local transformers (offline-friendly) or OpenAI (if API key provided)
- Outputs: On-screen preview and downloadable Markdown; questions also downloadable as .txt
- UI: Streamlit (runs locally; no server required)

## 1) Project overview

This project implements an AI-based teaching assistant focused on automatically generating and organizing class notes. It addresses common student pain points (incomplete notes, difficulty keeping up in class) by leveraging NLP models to transcribe (optional), summarize, extract keywords, identify highlights, and produce a structured note document ready for study or sharing.

Key goals:
- Reduce manual effort in note-making and improve study efficiency.
- Provide structured, easy-to-review notes with headings and bullets.
- Offer “Important Questions” to guide revision and exam prep.

## 2) Architecture and data flow

```
Input (Audio/Text/Docs)
   ├─ Audio -> Whisper (optional, requires FFmpeg) ┐
   ├─ Text  -------------------------------------- ┼-> Preprocess (clean + sentence split)
   └─ Docs (PDF/DOCX/PPTX/TXT) -> Text extraction ┘

Preprocess -> Chunking (token estimate) -> Summarization
   ├─ Local engine: Hugging Face transformers (BART/T5)
   └─ OpenAI engine: GPT-4o/4o-mini (requires OPENAI_API_KEY)

Keywords (TF‑IDF) + Highlights (keyword-weighted sentences)

Important Questions
   ├─ Local heuristic (from keywords, titles, bullets)
   └─ OpenAI-generated (if engine = OpenAI)

Structured Notes Builder -> Markdown (Overview, Keywords, Highlights, Questions, Details)
Download -> .md (+ optional Questions .txt)
```

## 3) Detailed working flow

1. Input acquisition
  - Audio: upload `.wav/.mp3/.m4a`. If FFmpeg and Whisper are installed, audio is transcribed to text.
  - Text: paste lecture content directly in the UI.
  - Documents: upload one or more files (PDF/DOCX/PPTX/TXT); text is extracted and combined.

2. Preprocessing
  - Normalize whitespace and newlines; remove non-printable characters.
  - Split into sentences; estimate tokens; chunk into manageable sections with a slight overlap.

3. Summarization
  - Local engine (default): uses transformer summarization with a selectable model:
    - `sshleifer/distilbart-cnn-12-6` (balanced default)
    - `t5-small` (light, fastest on CPU)
    - `facebook/bart-large-cnn` (heavier but higher quality)
  - OpenAI engine (optional): uses Chat Completions with `gpt-4o-mini` or `gpt-4o` to generate per-chunk titles, bullets, and a concise paragraph, plus an overall summary.

4. Keywords & Highlights
  - TF‑IDF over sentence-level corpus to rank keywords (unigrams/bigrams). Optional “subject keywords” can be boosted.
  - Highlight sentences are selected by keyword density normalized by sentence length.

5. Important Questions
  - Local heuristic: constructs exam-style questions from top keywords, section titles, and leading bullets.
  - OpenAI (optional): prompts the model to produce numbered, concept-focused study questions.

6. Note structuring & export
  - Assembles: Overview, Keywords, Highlights, Important Questions, and Details (per-section titles + bullets).
  - Renders Markdown in-app and provides a download button for `.md`.
  - Provides a separate download for Important Questions as `.txt`.

## 4) Project structure

```
app.py
ai_teaching_assistant/
  core/
   transcribe.py        # Whisper transcription (optional, needs FFmpeg)
   preprocess.py        # cleaning, sentence split, token-estimate chunking
   summarize.py         # local transformers summarizer, titles & bullets
   summarize_openai.py  # OpenAI-based summarizer (if OPENAI_API_KEY)
   keywords.py          # TF‑IDF keywords + highlight sentences
   questions.py         # Important Questions (local heuristic or OpenAI)
   structure.py         # assemble Markdown notes (incl. Questions)
   exporter.py          # write Markdown to disk (utility)
   documents.py         # PDF/DOCX/PPTX/TXT text extraction
```

## 5) Requirements

- Windows 10/11
- Python 3.9–3.11 (64‑bit)
- Internet (first run downloads models)
- Optional: FFmpeg (audio transcription)

## 6) Setup (Windows PowerShell)

```powershell
# 1) Create & activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3) (Optional) Install FFmpeg for audio transcription
choco install ffmpeg -y
# Or download from https://www.gyan.dev/ffmpeg/builds/ and add ffmpeg\bin to PATH

# 4) Run the app
streamlit run app.py
```

### Optional: enable OpenAI engine

Do NOT hardcode your API key. Set it as an environment variable:

```powershell
# Session only
$env:OPENAI_API_KEY = "<your-key>"

# Or persistent (takes effect in new terminals)
setx OPENAI_API_KEY "<your-key>"
```

In the app, set Summarizer Engine to “OpenAI” and choose a model.

## 7) Usage guide

1. Input Mode
  - Audio: upload audio for Whisper transcription (if FFmpeg + Whisper installed).
  - Text: paste lecture content.
  - Documents: upload one or more PDF/DOCX/PPTX/TXT; text is extracted and concatenated.
2. Summarizer Engine
  - Local: choose a local model (distilBART/T5/BART-large).
  - OpenAI: choose `gpt-4o-mini` or `gpt-4o` (requires OPENAI_API_KEY).
3. Options
  - Summary Detail: very short → detailed.
  - Chunk size & overlap: tune for long lectures.
  - Subject keywords: boost certain terms in keywords/highlights/sections.
4. Generate Notes → Preview → Download Markdown
5. Optional: Download Important Questions as `.txt`

## 8) Performance tips

- Use `sshleifer/distilbart-cnn-12-6` or `t5-small` on CPU for speed.
- For very long inputs, lower chunk size and reduce overlap to save time.
- Close other heavy apps during first-time model downloads (they can be large).
- OpenAI engine avoids local model downloads but uses API credits.

## 9) Troubleshooting

- Whisper/FFmpeg errors: install FFmpeg and restart terminal. Ensure `ffmpeg` is on PATH.
- Large model memory errors: switch to `t5-small` or distilBART.
- Slow first run: models download and cache—subsequent runs are faster.
- OpenAI errors: ensure `OPENAI_API_KEY` is set and valid; engine must be “OpenAI”.
- Documents extraction issues: for complex PDFs/presentations, extraction is best‑effort (text-only). We can add richer parsers on request.

## 10) Security & privacy

- Never hardcode keys in code or commit them to source control.
- Local engine runs entirely on your machine; OpenAI sends text to the API. Use local engine for sensitive content.

## 11) FAQ

Q: Can I export PDF instead of Markdown?
A: Currently Markdown and a `.txt` export for questions are supported. We can add HTML/PDF export—ask and we’ll wire it in.

Q: Will this work offline?
A: Yes, with the Local engine after models are cached. Audio transcription requires FFmpeg; documents mode requires its libraries.

Q: Can I tweak the number of questions?
A: It’s set to 10 by default; we can add a slider in the UI if you want.

## 12) License

For educational use. Models are subject to their respective licenses (Hugging Face). FFmpeg, Whisper, and OpenAI have their own licenses.
