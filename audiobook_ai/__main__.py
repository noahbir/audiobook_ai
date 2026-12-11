"""List Source EPUB chapters and export an audiobook locally."""

import argparse
from collections.abc import Callable
from pathlib import Path
import subprocess
import tempfile
import wave

from . import Conversion, read_chapters


QWEN_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"


def load_qwen_speech() -> Callable[[str, str, Path], None]:
    try:
        from mlx_audio.audio_io import write
        from mlx_audio.tts.utils import load_model
    except ImportError as exc:
        raise ValueError(
            "Qwen3-TTS requires MLX Audio. Activate your Python environment and run "
            "python -m pip install -r requirements.txt."
        ) from exc

    model = load_model(QWEN_MODEL)

    def generate(text: str, voice: str, target: Path) -> None:
        results = list(model.generate_custom_voice(
            text, speaker=voice.strip().lower(), language="English", stream=False,
        ))
        if len(results) != 1:
            raise ValueError("Qwen3-TTS did not return one complete recording for the passage.")
        result = results[0]
        write(target, result.audio, result.sample_rate)

    return generate


class WhisperTranscriber:
    def __init__(self, model: Path) -> None:
        if not model.is_file():
            raise ValueError(f"Whisper model does not exist: {model}")
        self.model = model.resolve()

    def transcribe(self, audio: Path) -> str | None:
        with tempfile.TemporaryDirectory(dir=audio.parent) as directory:
            prefix = Path(directory) / "transcript"
            input_wav = Path(directory) / "speech.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(audio),
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(input_wav)],
                check=True,
            )
            subprocess.run(
                ["whisper-cli", "-m", str(self.model), "-f", str(input_wav),
                 "-l", "en", "-otxt", "-of", str(prefix), "-np"],
                stdout=subprocess.DEVNULL,
                check=True,
            )
            transcript = prefix.with_suffix(".txt")
            return transcript.read_text(encoding="utf-8").strip() if transcript.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chapters_parser = commands.add_parser("chapters", help="List selectable chapters.")
    chapters_parser.add_argument("source", type=Path)
    convert = commands.add_parser("convert", help="Render and export an MP3.")
    convert.add_argument("source", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--chapters", required=True, type=int, nargs="+", metavar="NUMBER")
    convert.add_argument("--voice", required=True, help="Approve a Qwen3-TTS preset voice (e.g. Ryan or Aiden).")
    checks = convert.add_mutually_exclusive_group(required=True)
    checks.add_argument("--whisper-model", type=Path, help="Check each passage using this model.")
    checks.add_argument("--skip-transcript-check", action="store_true", help="Export without running Whisper.")
    args = parser.parse_args()

    try:
        chapters = read_chapters(args.source)
        if args.command == "chapters":
            for chapter in chapters:
                print(f"{chapter.number}\t{chapter.title}")
            return

        if args.output.suffix.lower() != ".mp3":
            raise ValueError("The output filename must end in .mp3.")
        transcribe = WhisperTranscriber(args.whisper_model).transcribe if args.whisper_model else None
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            conversion = Conversion(chapters, args.chapters, args.voice, Path(directory))
            print("Loading local Qwen3-TTS and generating narration.", flush=True)
            conversion.render(load_qwen_speech(), transcribe)
            conversion.export(args.output, require_transcript_check=not args.skip_transcript_check)
        print(f"Exported {args.output}")
    except (OSError, RuntimeError, ValueError, wave.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
