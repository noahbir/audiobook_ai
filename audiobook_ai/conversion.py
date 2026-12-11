"""Generate, check, and export the selected Narration Passages."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
import wave

from .epub import Chapter
from .speech import expected_speech, spoken_words


@dataclass(frozen=True)
class Passage:
    chapter: int
    source_text: str
    expected_speech: str


@dataclass(frozen=True)
class Take:
    transcript: str | None
    passed: bool


class ExportBlocked(ValueError):
    """At least one selected passage lacks a take eligible for export."""


def _passage_text(block: str) -> Iterator[str]:
    # Bound transcription input while keeping short paragraphs and headings intact.
    while len(block) > 1200:
        boundary = block.rfind(" ", 0, 1201)
        if boundary < 0:
            boundary = block.find(" ", 1200)
            if boundary < 0:
                break
        yield block[:boundary]
        block = block[boundary + 1:]
    yield block


class Conversion:
    def __init__(
        self, chapters: Sequence[Chapter], selected: Sequence[int], narrator_voice: str, workspace: Path,
    ) -> None:
        selected_numbers = set(selected)
        if not selected_numbers or selected_numbers - {chapter.number for chapter in chapters}:
            raise ValueError("Select one or more valid chapter numbers.")
        if not narrator_voice.strip():
            raise ValueError("An approved narrator voice is required.")
        self._voice = narrator_voice
        self._workspace = workspace
        self._passages = tuple(
            Passage(chapter.number, text, expected_speech(text))
            for chapter in chapters if chapter.number in selected_numbers
            for block in chapter.blocks
            for text in _passage_text(block)
        )
        if not self._passages:
            raise ValueError("Selected chapters have no narration.")
        self._takes: list[tuple[Path, Take]] = []

    @property
    def passages(self) -> tuple[Passage, ...]:
        return self._passages

    @property
    def takes(self) -> tuple[Take, ...]:
        return tuple(take for _, take in self._takes)

    def render(
        self,
        generate: Callable[[str, str, Path], None],
        transcribe: Callable[[Path], str | None] | None = None,
    ) -> None:
        """Generate one lossless WAV per passage and transcribe it when requested."""
        for audio, _ in self._takes:
            audio.unlink(missing_ok=True)
        self._takes.clear()
        for passage in self.passages:
            with tempfile.NamedTemporaryFile(dir=self._workspace, suffix=".wav", delete=False) as target:
                audio = Path(target.name)
            try:
                generate(passage.expected_speech, self._voice, audio)
                with wave.open(str(audio), "rb") as wav:
                    if not wav.getnframes():
                        raise ValueError("Speech generation returned empty audio.")
                transcript = transcribe(audio) if transcribe is not None else None
                passed = False
                if transcript is not None:
                    expected = spoken_words(passage.expected_speech)
                    passed = bool(expected) and spoken_words(transcript) == expected
            except BaseException:
                audio.unlink(missing_ok=True)
                raise
            self._takes.append((audio, Take(transcript, passed)))

    def export(self, output: Path, *, require_transcript_check: bool = True) -> None:
        """Publish complete audio after any required Transcript Checks have passed."""
        takes = tuple(self._takes)
        blocked = [
            str(index + 1) for index in range(len(self.passages))
            if index >= len(takes) or not takes[index][0].is_file()
            or (require_transcript_check and not takes[index][1].passed)
        ]
        if blocked:
            reason = "Transcript Check has not cleared" if require_transcript_check else "Audio is missing"
            raise ExportBlocked(f"{reason} for passages {', '.join(blocked)}.")

        ffmpeg = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
        pcm = ["-f", "s16le", "-ar", "24000", "-ac", "1"]
        with tempfile.TemporaryDirectory(dir=output.parent) as directory:
            temporary = Path(directory)
            joined = temporary / "narration.pcm"
            with joined.open("wb") as track:
                for audio, _ in takes:
                    subprocess.run(
                        [*ffmpeg, "-i", str(audio), *pcm, "pipe:1"],
                        stdout=track,
                        check=True,
                    )
            mp3 = temporary / "audiobook.mp3"
            subprocess.run(
                [*ffmpeg, *pcm, "-i", str(joined), "-c:a", "libmp3lame", "-q:a", "2", str(mp3)],
                check=True,
            )
            mp3.replace(output)
