from typing import Optional
import subprocess
import shutil


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def transcribe_audio(file_path: str, model_name: str = "base") -> str:
    """
    Transcribe audio using OpenAI Whisper if available. Requires ffmpeg installed.
    Falls back with a clear error if dependencies are missing.

    Args:
        file_path: Path to audio file (wav/mp3/m4a)
        model_name: Whisper model size (tiny, base, small, medium, large)
    Returns:
        Transcribed text.
    """
    if not _ffmpeg_available():
        raise RuntimeError(
            "ffmpeg not found. Install ffmpeg and ensure it's on PATH to enable transcription."
        )
    try:
        import whisper  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Whisper not installed. Run 'pip install openai-whisper' to enable transcription."
        ) from e

    try:
        model = whisper.load_model(model_name)
        result = model.transcribe(file_path)
        text: str = result.get("text", "").strip()
        return text
    except Exception as e:
        raise RuntimeError(f"Whisper transcription failed: {e}")
