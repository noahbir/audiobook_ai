"""List Source EPUB chapters and export an audiobook locally."""

import argparse
from collections.abc import Callable
from functools import partial
from pathlib import Path
import subprocess
import tempfile
import wave

from . import Conversion, VoiceCast, plan_voice_cast, read_chapters
from .casting import PRESET_VOICES, preset_voice
from .conversion import validate_retries
from .dashboard import PlainDashboard, RichDashboard, make_dashboard
from .higgs import HiggsSpeech
from .mastering import validate_mastering
from .tts import adapt_generator, load_cuda_speech


Dashboard = PlainDashboard | RichDashboard


def review_voice_cast(proposal: VoiceCast, ui: Dashboard | None = None) -> VoiceCast:
    ui = ui or PlainDashboard()
    ui.show_cast(proposal, list(PRESET_VOICES))

    def choose(label: str, proposed: str) -> str:
        while True:
            choice = input(f"{label} [{proposed}]: ")
            try:
                return preset_voice(choice.strip() or proposed)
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


def review_passages(conversion: Conversion, preview: Path, ui: Dashboard | None = None) -> None:
    ui = ui or PlainDashboard()
    reviews = conversion.pending_reviews
    for index, review in enumerate(reviews, 1):
        ui.show_review(review, index, len(reviews))
        heard = False
        while True:
            try:
                action = input("Play Take, preview book, approve Take, or quit? [play/preview/approve/quit] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                action = "quit"
            if action == "quit":
                raise ValueError("Passage Review cancelled.")
            if action == "approve":
                if heard:
                    conversion.approve_take(review.take)
                    break
                ui.note("Play the flagged Take before approving it.")
            elif action in {"play", "preview"}:
                if action == "preview" and not preview.exists():
                    conversion.preview(preview)
                audio = review.take.audio if action == "play" else preview
                subprocess.run(["ffplay", "-v", "error", "-nodisp", "-autoexit", str(audio)], check=True)
                heard = heard or action == "play"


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


def speech_backend(
    args: argparse.Namespace, notify: Callable[[str], None] = print,
) -> tuple[str, Callable[..., None], bool]:
    if args.backend == "higgs":
        if not args.higgs_voices:
            raise ValueError("Provide --higgs-voices for local Higgs Audio V3.")
        higgs = HiggsSpeech(args.higgs_voices)
        return f"higgs:{higgs.voices}", higgs, True

    speech = None

    def generate(text: str, voice: str, target: Path, *, delivery: str) -> None:
        nonlocal speech
        if speech is None:
            notify("Loading local Qwen3-TTS on the NVIDIA GPU.")
            speech = adapt_generator(load_cuda_speech())
            notify("")
        speech(text, voice, target, delivery=delivery)

    return "cuda", generate, args.voice_cast or args.voice is None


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
    convert.add_argument("--backend", choices=("cuda", "higgs"), default="cuda",
                         help="Use Qwen3-TTS on CUDA (default) or local Higgs Audio V3.")
    convert.add_argument("--higgs-voices", type=Path, help="Directory of reference WAVs and transcripts.")
    convert.add_argument("--retries", type=int, default=1, help="Extra Takes per speech error (default 1).")
    convert.add_argument("--pause-ms", type=int, default=0, help="Silence between passages in milliseconds (0–60000).")
    convert.add_argument("--loudness-lufs", type=float, help="Target integrated loudness in LUFS (-70 to -5).")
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
        validate_retries(args.retries)
        if args.recast and args.skip_transcript_check:
            raise ValueError("--recast requires --whisper-model.")
        validate_mastering(args.pause_ms, args.loudness_lufs)
        transcribe = WhisperTranscriber(args.whisper_model).transcribe if args.whisper_model else None
        with make_dashboard(args.source.name, args.output.name, args.backend) as ui:
            backend, generate, use_cast = speech_backend(args, ui.status)
            workspace = args.workspace or Path(f"{args.output}.work")
            ui.stage("Cast", "Planning Voice Cast" if use_cast else "Preparing passages")
            conversion = Conversion(
                chapters, args.chapters, args.voice if args.voice is not None else "ryan", workspace,
                cast_planner=partial(plan_voice_cast, on_batch=ui.batch) if use_cast else None,
                resume=True, backend=backend,
            )
            if (proposal := conversion.proposed_voice_cast) is not None:
                with ui.paused():
                    cast = review_voice_cast(proposal, ui)
                conversion.approve_voice_cast(cast)
            if args.recast and proposal is None:
                with ui.paused():
                    cast = review_voice_cast(conversion.approved_voice_cast, ui)
                ui.stage("Render", "Re-recording voices")
                conversion.change_voice_cast(cast, generate, transcribe, retries=args.retries, on_progress=ui.passage)
            ui.stage("Render", "Rendering")
            conversion.render(generate, transcribe, retries=args.retries, on_progress=ui.passage)
            ui.stage("Review", "Passage Review")
            if conversion.pending_reviews:
                with tempfile.TemporaryDirectory(dir=workspace) as directory, ui.paused():
                    review_passages(conversion, Path(directory) / "preview.mp3", ui)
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
