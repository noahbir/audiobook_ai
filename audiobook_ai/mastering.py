"""Assemble selected lossless Takes into a mastered MP3."""

from collections.abc import Sequence
from pathlib import Path
import subprocess
import tempfile


def validate_mastering(pause_ms: int, loudness_lufs: float | None) -> None:
    if not isinstance(pause_ms, int) or not 0 <= pause_ms <= 60000:
        raise ValueError("Pause must be between 0 and 60000 milliseconds.")
    if loudness_lufs is not None and not -70 <= loudness_lufs <= -5:
        raise ValueError("Target loudness must be between -70 and -5 LUFS.")


def master_mp3(
    takes: Sequence[Path], output: Path, pause_ms: int, loudness_lufs: float | None,
) -> None:
    validate_mastering(pause_ms, loudness_lufs)
    ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
    pcm = ["-f", "s16le", "-ar", "24000", "-ac", "1"]
    silence = bytes(pause_ms * 24 * 2)  # 24 mono samples per ms, two bytes per sample.
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory)
        joined = temporary / "narration.pcm"
        with joined.open("wb", buffering=0) as track:
            for index, audio in enumerate(takes):
                if index:
                    track.write(silence)
                subprocess.run(
                    # Declare WAV so FFmpeg cannot misprobe a short Take as another container.
                    [*ffmpeg, "-f", "wav", "-i", str(audio), *pcm, "pipe:1"],
                    stdout=track,
                    check=True,
                )
        filters = []
        if loudness_lufs is not None:
            normalize = f"loudnorm=I={loudness_lufs}"
            frames = joined.stat().st_size // 2
            if frames < 9600:
                # R128 needs a 400 ms measurement window. Trim the padding after normalization.
                normalize = f"apad=whole_len=9600,{normalize},aresample=24000,atrim=end_sample={frames}"
            filters = ["-af", normalize]
        mp3 = temporary / "audiobook.mp3"
        subprocess.run(
            [*ffmpeg, *pcm, "-i", str(joined), *filters, "-ar", "24000",
             "-c:a", "libmp3lame", "-q:a", "2", str(mp3)],
            check=True,
        )
        mp3.replace(output)
