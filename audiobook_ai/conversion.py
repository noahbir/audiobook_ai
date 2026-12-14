"""Generate, check, and export the selected Narration Passages."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
import subprocess
import tempfile
from types import MappingProxyType
import wave

from .casting import CastPlanner, CastingBlock, DialogueCue, VoiceCast, preset_voice
from .epub import Chapter
from .speech import expected_speech, spoken_words


@dataclass(frozen=True)
class Passage:
    chapter: int
    source_text: str
    expected_speech: str
    voice: str = ""
    speaker: str | None = None
    delivery: str = "neutral"


@dataclass(frozen=True)
class Take:
    transcript: str | None
    passed: bool


class ExportBlocked(ValueError):
    """At least one selected passage lacks a take eligible for export."""


def _passage_text(block: str, *, preserve_spacing: bool) -> Iterator[str]:
    # Bound transcription input while keeping short paragraphs and headings intact.
    while len(block) > 1200:
        boundary = block.rfind(" ", 0, 1201)
        if boundary < 0:
            boundary = block.find(" ", 1200)
            if boundary < 0:
                break
        yield block[:boundary + int(preserve_spacing)]
        block = block[boundary + 1:]
    yield block


def _cast_passages(
    block: CastingBlock, cues: Sequence[DialogueCue], cast: VoiceCast,
) -> Iterator[Passage]:
    cursor = 0
    for index, cue in enumerate(cues):
        prose = block.text[cursor:cue.start]
        if any(char.isalnum() for char in prose):
            yield Passage(block.chapter, prose, expected_speech(prose.strip()), cast.narrator)
            cursor = cue.start
        # Keep spaces and punctuation between adjacent dialogue cues in their source span.
        end = cue.end
        if index == len(cues) - 1 and not any(char.isalnum() for char in block.text[end:]):
            end = len(block.text)
        dialogue = block.text[cursor:end]
        yield Passage(
            block.chapter, dialogue, expected_speech(dialogue.strip()),
            cast.characters[cue.speaker], cue.speaker, cue.delivery,
        )
        cursor = end
    if cursor < len(block.text):
        prose = block.text[cursor:]
        yield Passage(block.chapter, prose, expected_speech(prose.strip()), cast.narrator)


class Conversion:
    def __init__(
        self, chapters: Sequence[Chapter], selected: Sequence[int], narrator_voice: str, workspace: Path,
        *, cast_planner: CastPlanner | None = None,
    ) -> None:
        selected_numbers = set(selected)
        if not selected_numbers or selected_numbers - {chapter.number for chapter in chapters}:
            raise ValueError("Select one or more valid chapter numbers.")
        if not narrator_voice.strip():
            raise ValueError("An approved narrator voice is required.")
        self._workspace = workspace
        texts = (
            (chapter.number, text, index in chapter.heading_blocks
             if chapter.heading_blocks is not None else block == chapter.title)
            for chapter in chapters if chapter.number in selected_numbers
            for index, block in enumerate(chapter.blocks)
            for text in _passage_text(block, preserve_spacing=cast_planner is not None)
        )
        self._blocks = tuple(
            CastingBlock(number, chapter, text, heading)
            for number, (chapter, text, heading) in enumerate(texts, start=1)
        )
        if not self._blocks:
            raise ValueError("Selected chapters have no narration.")
        self._proposal: VoiceCast | None = None
        self._cues: dict[int, list[DialogueCue]] = {}
        if cast_planner is not None:
            proposal, self._cues = cast_planner(self._blocks, narrator_voice)
            cast = self._proposal = VoiceCast(proposal.narrator, MappingProxyType(dict(proposal.characters)))
            self._passages = self._assign_voices(cast)
        else:
            self._passages = tuple(
                Passage(block.chapter, block.text, expected_speech(block.text), narrator_voice)
                for block in self._blocks
            )
        self._takes: list[tuple[Path, Take]] = []

    def _assign_voices(self, cast: VoiceCast) -> tuple[Passage, ...]:
        return tuple(
            passage for block in self._blocks
            for passage in _cast_passages(block, self._cues.get(block.number, ()), cast)
        )

    @property
    def proposed_voice_cast(self) -> VoiceCast | None:
        """Expose the proposed assignments while approval is pending."""
        return self._proposal

    def approve_voice_cast(self, cast: VoiceCast) -> None:
        if self._proposal is None:
            raise ValueError("There is no Voice Cast awaiting approval.")
        if cast.characters.keys() != self._proposal.characters.keys():
            raise ValueError("Approve a voice for every proposed character.")
        approved = VoiceCast(preset_voice(cast.narrator), {
            name: preset_voice(voice) for name, voice in cast.characters.items()
        })
        self._passages = self._assign_voices(approved)
        self._proposal = None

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
        if self._proposal is not None:
            raise ValueError("Approve the Voice Cast before narration starts.")
        for audio, _ in self._takes:
            audio.unlink(missing_ok=True)
        self._takes.clear()
        for passage in self.passages:
            with tempfile.NamedTemporaryFile(dir=self._workspace, suffix=".wav", delete=False) as target:
                audio = Path(target.name)
            try:
                generate(passage.expected_speech, passage.voice, audio)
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
