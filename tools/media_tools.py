import subprocess
from tools.audio_tools import transcribe_audio

def transcribe_youtube_via_whisper(url: str) -> str:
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
        return f"yt-dlp failed: {proc.stderr[:300]}"

    return transcribe_audio(str(mp3_files[0]))