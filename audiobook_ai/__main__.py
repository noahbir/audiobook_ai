"""List Source EPUB chapters and export an audiobook locally."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import wave

from . import Conversion, VoiceCast, plan_voice_cast, read_chapters
from .casting import PRESET_VOICES, preset_voice
from .tts import load_cuda_speech, load_mlx_speech


SPEECH_BACKENDS = {"mlx": load_mlx_speech, "cuda": load_cuda_speech}


def review_voice_cast(proposal: VoiceCast) -> VoiceCast:
    print(f"Review the proposed Voice Cast. Available presets: {', '.join(PRESET_VOICES)}.")

    def choose(label: str, proposed: str) -> str:
        while True:
            choice = input(f"{label} [{proposed}]: ")
            try:
                return preset_voice(choice.strip() or proposed)
            except ValueError as exc:
                print(exc)

    try:
        narrator = choose("Narrator", proposal.narrator)
        characters = {name: choose(name, voice) for name, voice in proposal.characters.items()}
        if input("Approve this Voice Cast and generate audio? [y/N]: ").strip().lower() in {"y", "yes"}:
            return VoiceCast(narrator, characters)
    except (EOFError, KeyboardInterrupt):
        pass
    raise ValueError("Voice Cast approval was cancelled.")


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
    convert.add_argument("--voice", help="Approve a single narrator, or suggest a narrator with --voice-cast.")
    convert.add_argument(
        "--voice-cast", action="store_true", help="Plan and approve character voices, even with --voice supplied.",
    )
    convert.add_argument(
        "--backend", choices=SPEECH_BACKENDS, default="mlx",
        help="Run Qwen3-TTS with MLX (default for Apple Silicon) or CUDA (NVIDIA GPU).",
    )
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
            use_cast = args.voice_cast or args.voice is None
            if use_cast:
                print("Planning the Voice Cast with local Qwen3.5.", flush=True)
            conversion = Conversion(
                chapters, args.chapters, args.voice if args.voice is not None else "ryan", Path(directory),
                cast_planner=plan_voice_cast if use_cast else None,
            )
            if (proposal := conversion.proposed_voice_cast) is not None:
                conversion.approve_voice_cast(review_voice_cast(proposal))
            print(f"Loading local Qwen3-TTS with the {args.backend} backend.", flush=True)
            conversion.render(SPEECH_BACKENDS[args.backend](), transcribe)
            conversion.export(args.output, require_transcript_check=not args.skip_transcript_check)
        print(f"Exported {args.output}")
    except (OSError, RuntimeError, ValueError, wave.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
