"""List Source EPUB chapters and export an audiobook locally."""

import argparse
from collections.abc import Callable, Collection
from functools import partial
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import wave

from . import Conversion, VoiceCast, plan_voice_cast, read_chapters
from .casting import PRESET_VOICES, preset_voice
from .conversion import Take, validate_retries
from .dashboard import PlainDashboard, RichDashboard, make_dashboard
from .drama import DramaSpeech
from .higgs import HiggsSpeech, character_presets, reference_voices
from .mastering import validate_mastering
from .tts import adapt_generator, load_cuda_speech


Dashboard = PlainDashboard | RichDashboard


def review_voice_cast(
    proposal: VoiceCast, ui: Dashboard | None = None, voices: Collection[str] = PRESET_VOICES,
) -> VoiceCast:
    ui = ui or PlainDashboard()
    ui.show_cast(proposal, list(voices))

    def choose(label: str, proposed: str) -> str:
        while True:
            choice = input(f"{label} [{proposed}]: ")
            try:
                return preset_voice(choice.strip() or proposed, voices)
            except ValueError as exc:
                ui.note(str(exc))

    try:
        narrator = choose("Narrator", proposal.narrator)
        characters = {name: choose(name, voice) for name, voice in proposal.characters.items()}
        if input("Approve this Voice Cast and generate audio? [y/N]: ").strip().lower() in {"y", "yes"}:
            return VoiceCast(narrator, characters)
    except (EOFError, KeyboardInterrupt):
        pass
    raise ValueError("Voice Cast approval was cancelled.")


def review_passages(
    conversion: Conversion, preview: Path, ui: Dashboard | None = None, *, retry: Callable[[Take], None],
) -> None:
    ui = ui or PlainDashboard()
    reviews = conversion.pending_reviews
    for index, review in enumerate(reviews, 1):
        ui.show_review(review, index, len(reviews))
        heard = False
        while True:
            try:
                action = input(
                    "Play Take, preview book, approve Take, retry with a new Take, or quit? "
                    "[play/preview/approve/retry/quit] "
                ).strip().lower()
            except (EOFError, KeyboardInterrupt):
                action = "quit"
            if action == "quit":
                raise ValueError("Passage Review cancelled.")
            if action == "approve":
                if heard:
                    conversion.approve_take(review.take)
                    break
                ui.note("Play the flagged Take before approving it.")
            elif action == "retry":
                ui.note("Recording a new Take.")
                retry(review.take)
                preview.unlink(missing_ok=True)
                review = next((new for new in conversion.pending_reviews if new.number == review.number), None)
                if review is None:
                    ui.note("The new Take passed its checks.")
                    break
                ui.show_review(review, index, len(reviews))
                heard = False
            elif action in {"play", "preview"}:
                if action == "preview" and not preview.exists():
                    conversion.preview(preview)
                audio = review.take.audio if action == "play" else preview
                subprocess.run(["ffplay", "-v", "error", "-nodisp", "-autoexit", str(audio)], check=True)
                heard = heard or action == "play"


class WhisperTranscriber:
    def __init__(self, model: Path, *, timeout: float | None = None) -> None:
        if not model.is_file():
            raise ValueError(f"Whisper model does not exist: {model}")
        self.model = model.resolve()
        self.timeout = timeout

    def transcribe(self, audio: Path) -> str | None:
        with tempfile.TemporaryDirectory(dir=audio.parent) as directory:
            prefix = Path(directory) / "transcript"
            input_wav = Path(directory) / "speech.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(audio),
                 "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(input_wav)],
                check=True,
                timeout=self.timeout,
            )
            try:
                # whisper-cli logs to stderr even with -np, which would break the live dashboard.
                subprocess.run(
                    ["whisper-cli", "-m", str(self.model), "-f", str(input_wav),
                     "-l", "en", "-otxt", "-of", str(prefix), "-np"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    check=True,
                    timeout=self.timeout,
                )
            except subprocess.CalledProcessError as exc:
                details = (exc.stderr or b"").decode(errors="replace").strip()
                raise RuntimeError(f"whisper-cli failed (exit {exc.returncode}). {details}".strip()) from exc
            transcript = prefix.with_suffix(".txt")
            return transcript.read_text(encoding="utf-8").strip() if transcript.is_file() else None


CLONING_BACKENDS = {"higgs": HiggsSpeech, "drama3": DramaSpeech}


def speech_backend(
    args: argparse.Namespace, notify: Callable[[str], None] = print,
) -> tuple[str, Callable[..., None], bool]:
    if args.backend in CLONING_BACKENDS:
        if not args.voices:
            raise ValueError(f"Provide --voices for the {args.backend} backend.")
        cloned = CLONING_BACKENDS[args.backend](args.voices)
        return f"{args.backend}:{cloned.voices}", cloned, args.voice_cast or args.voice is None

    speech = None

    def generate(text: str, voice: str, target: Path, *, delivery: str, attempt: int = 1) -> None:
        nonlocal speech
        if speech is None:
            notify("Loading local Qwen3-TTS on the NVIDIA GPU.")
            speech = adapt_generator(load_cuda_speech())
            notify("")
        speech(text, voice, target, delivery=delivery, attempt=attempt)

    return "cuda", generate, args.voice_cast or args.voice is None


def choose_from_menu() -> list[str]:
    """Open the start menu when the CLI is run by itself in a terminal."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return []
    try:
        from .menu import start_menu
    except ImportError:  # Native Windows Python has no curses.
        return []
    argv = start_menu()
    if argv is None:
        raise SystemExit(0)
    print(f"To repeat or resume: python3 -m audiobook_ai {shlex.join(argv)}")
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chapters_parser = commands.add_parser("chapters", help="List selectable chapters.")
    chapters_parser.add_argument("source", type=Path)
    convert = commands.add_parser("convert", help="Render and export an MP3.")
    convert.add_argument("source", type=Path)
    convert.add_argument("output", type=Path)
    convert.add_argument("--workspace", type=Path, help="Save or resume progress here (default OUTPUT.work).")
    convert.add_argument("--chapters", required=True, type=int, nargs="+", metavar="NUMBER")
    convert.add_argument("--voice", help="Approve a single narrator, or suggest a narrator with --voice-cast.")
    convert.add_argument(
        "--voice-cast", action="store_true", help="Plan and approve character voices, even with --voice supplied.",
    )
    convert.add_argument("--recast", action="store_true", help="Review and change saved voices with Transcript Checks.")
    convert.add_argument("--backend", choices=("cuda", *CLONING_BACKENDS), default="cuda",
                         help="Use Qwen3-TTS on CUDA (default), Higgs Audio V3 or Fish Audio Drama 3.")
    convert.add_argument("--voices", "--higgs-voices", type=Path, dest="voices",
                         help="Directory of reference WAVs and transcripts, for Higgs and Drama 3.")
    convert.add_argument("--retries", type=int, default=1,
                         help="Extra Takes per speech error or long silence (default 1).")
    convert.add_argument("--pause-ms", type=int, default=0, help="Silence between passages in milliseconds (0–60000).")
    convert.add_argument("--loudness-lufs", type=float, help="Target integrated loudness in LUFS (-70 to -5).")
    checks = convert.add_mutually_exclusive_group(required=True)
    checks.add_argument("--whisper-model", type=Path, help="Check each passage using this model.")
    checks.add_argument("--skip-transcript-check", action="store_true", help="Export without running Whisper.")
    args = parser.parse_args(sys.argv[1:] or choose_from_menu())

    try:
        chapters = read_chapters(args.source)
        if args.command == "chapters":
            for chapter in chapters:
                print(f"{chapter.number}\t{chapter.title}")
            return

        if args.output.suffix.lower() != ".mp3":
            raise ValueError("The output filename must end in .mp3.")
        validate_retries(args.retries)
        if args.recast and args.skip_transcript_check:
            raise ValueError("--recast requires --whisper-model.")
        validate_mastering(args.pause_ms, args.loudness_lufs)
        transcribe = WhisperTranscriber(args.whisper_model).transcribe if args.whisper_model else None
        with make_dashboard(args.source.name, args.output.name, args.backend) as ui:
            backend, generate, use_cast = speech_backend(args, ui.status)
            workspace = args.workspace or Path(f"{args.output}.work")
            ui.stage("Cast", "Planning Voice Cast" if use_cast else "Preparing passages")
            narrator = args.voice if args.voice is not None else "ryan"
            voices, presets = PRESET_VOICES, PRESET_VOICES
            if args.backend in CLONING_BACKENDS:
                voices, presets = reference_voices(args.voices), character_presets(args.voices, narrator)
            plan = partial(
                plan_voice_cast, on_batch=ui.batch, review_invalid_cues=True,
                voices={*PRESET_VOICES, *voices}, presets=presets,
            )
            conversion = Conversion(
                chapters, args.chapters, narrator, workspace, cast_planner=plan if use_cast else None,
                resume=True, backend=backend, voices=voices,
            )
            if (proposal := conversion.proposed_voice_cast) is not None:
                with ui.paused():
                    cast = review_voice_cast(proposal, ui, voices)
                conversion.approve_voice_cast(cast)
            if args.recast and proposal is None:
                with ui.paused():
                    cast = review_voice_cast(conversion.approved_voice_cast, ui, voices)
                ui.stage("Render", "Re-recording voices")
                conversion.change_voice_cast(cast, generate, transcribe, retries=args.retries, on_progress=ui.passage)
            ui.stage("Render", "Rendering")
            conversion.render(generate, transcribe, retries=args.retries, on_progress=ui.passage)
            ui.stage("Review", "Passage Review")
            if conversion.pending_reviews:
                with tempfile.TemporaryDirectory(dir=workspace) as directory, ui.paused():
                    review_passages(
                        conversion, Path(directory) / "preview.mp3", ui,
                        retry=lambda take: conversion.replace_take(take, generate, transcribe, retries=args.retries),
                    )
            ui.stage("Export", "Mastering MP3")
            conversion.export(
                args.output, require_transcript_check=not args.skip_transcript_check,
                pause_ms=args.pause_ms, loudness_lufs=args.loudness_lufs,
            )
            ui.finish(f"Exported {args.output}")
        print(f"Exported {args.output}")
    except (OSError, RuntimeError, ValueError, wave.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
