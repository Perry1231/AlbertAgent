import os
import tempfile
from pathlib import Path
from openai import OpenAI
from smolagents import tool


def _get_groq_client() -> OpenAI:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing")
    return OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )


def _resolve_audio_path(file_path: str) -> Path | None:
    """Шукає аудіофайл за точним шляхом, у поточній папці, gaia_files та /tmp."""
    p = Path(file_path)
    if p.is_file():
        return p

    filename = p.name
    search_dirs = [
        Path("."),
        Path("gaia_files"),
        Path("/tmp"),
        Path(tempfile.gettempdir()),
    ]
    for base in search_dirs:
        if not base.exists():
            continue
        candidate = base / filename
        if candidate.is_file():
            return candidate
        # Рекурсивний пошук у підпапках (наприклад, /tmp/tmpXXXXXX/Homework.mp3)
        for found in base.rglob(filename):
            if found.is_file():
                return found
    return None


@tool
def transcribe_audio(file_path: str) -> str:
    """
    Transcribes an audio file (.mp3, .wav, .m4a, .ogg, .flac) into text using Groq Whisper.

    Args:
        file_path: Path or filename of the audio file to transcribe.

    Returns:
        Full text transcription of the audio.
    """
    resolved = _resolve_audio_path(file_path)
    if not resolved:
        return f"Error: Audio file not found at '{file_path}'."

    try:
        client = _get_groq_client()
        with open(resolved, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(resolved.name, audio_file.read()),
                model="whisper-large-v3-turbo",
                response_format="text",
                temperature=0.0,
            )
        text = str(transcription).strip()
        return text if text else "Audio transcribed, but no speech was detected."
    except Exception as e:
        return f"Whisper transcription error: {type(e).__name__}: {e}"