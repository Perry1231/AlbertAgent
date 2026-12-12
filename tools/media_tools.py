import os
import re
import base64
import tempfile
import subprocess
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


def _resolve_local_file(file_path: str) -> Path | None:
    """Шукає файл за точним шляхом, у поточній папці, gaia_files та системному /tmp."""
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
    resolved = _resolve_local_file(file_path)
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


@tool
def analyze_image(file_path: str, prompt: str = "Describe everything shown in this image in detail.") -> str:
    """
    Analyzes an image (.png, .jpg, .jpeg, .webp) using Groq Vision model.

    Args:
        file_path: Path or filename of the image.
        prompt: Question or instructions on what to extract from the image.

    Returns:
        Detailed visual analysis answering the prompt.
    """
    resolved = _resolve_local_file(file_path)
    if not resolved:
        return f"Error: File not found at {file_path}"

    ext = resolved.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"

    try:
        b64_data = base64.b64encode(resolved.read_bytes()).decode("utf-8")
        client = _get_groq_client()
        resp = client.chat.completions.create(
            model="meta-llama/llama-4-maverick-17b-128e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64_data}"},
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=1000,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        return f"Image analysis error: {type(e).__name__}: {e}"


def _extract_video_id(url: str) -> str | None:
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _transcribe_youtube_via_whisper(url: str) -> str:
    tmp_dir = tempfile.mkdtemp()
    out_tmpl = os.path.join(tmp_dir, "yt_audio.%(ext)s")

    cmd = [
        "yt-dlp",
        "-f", "bestaudio/best",
        "-x",
        "--audio-format", "mp3",
        "--audio-quality", "5",
        "--extractor-args", "youtube:player_client=android,ios",
        "-o", out_tmpl,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    mp3_files = list(Path(tmp_dir).glob("*.mp3"))
    if not mp3_files:
        return f"yt-dlp fallback failed: {proc.stderr[:300]}"

    return transcribe_audio(str(mp3_files[0]))


@tool
def get_youtube_transcript(url: str) -> str:
    """
    Retrieves the transcript of a YouTube video, falling back to audio download + Whisper if blocked.

    Args:
        url: Full YouTube video URL.

    Returns:
        Transcript text of the video.
    """
    video_id = _extract_video_id(url)
    if video_id:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi

            transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
            full_text = " ".join(chunk.get("text", "") for chunk in transcript_list).strip()
            if full_text:
                return full_text[:4000]
        except Exception:
            pass

    return _transcribe_youtube_via_whisper(url)