"""Generate, check, and export the selected Narration Passages."""

from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import wave

from .casting import PRESET_VOICES, CastPlanner, CastingBlock, DialogueCue, VoiceCast, preset_voice
from .epub import Chapter
from .mastering import master_mp3
from .silence import MAX_SILENCE, longest_silence
from .speech import expected_speech, spoken_words
from .tts import adapt_generator


@dataclass(frozen=True)
class Passage:
    chapter: int
    source_text: str
    expected_speech: str
    voice: str = ""
    speaker: str | None = None
    delivery: str = "neutral"
    unresolved_speaker: bool = False


def _audio_digest(audio: Path) -> str:
    with audio.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Take:
    transcript: str | None
    passed: bool  # The Transcript Check alone. Silence is judged separately.
    audio: Path
    approved: bool = False
    digest: str = ""
    attempt: int = 1  # Which generation of the passage this is, so a replacement can use a new seed.
    silence: float | None = None  # Longest silence in seconds, or None if saved before this was checked.

    @property
    def long_silence(self) -> bool:
        return self.silence is not None and self.silence > MAX_SILENCE

    def intact(self) -> bool:
        return self.audio.is_file() and self.digest == _audio_digest(self.audio)

    def record(self) -> dict:
        return dict(asdict(self), audio=self.audio.name)


@dataclass(frozen=True)
class PassageReview:
    number: int
    passage: Passage
    take: Take

    @property
    def reasons(self) -> tuple[str, ...]:
        reasons = []
        if self.passage.unresolved_speaker:
            reasons.append("Unresolved speaker")
        if self.take.transcript is not None and not self.take.passed:
            reasons.append("Possible speech error")
        if self.take.long_silence:
            reasons.append(f"Long silence ({self.take.silence:.0f} s)")
        return tuple(reasons)


@dataclass(frozen=True)
class Progress:
    """One step of passage rendering, reported to an optional progress listener.

    stage is "generating", "checking", "done" or "resumed". total counts the passages
    this run will touch; number is the passage's position in the book.
    """

    stage: str
    number: int
    total: int
    passage: Passage
    take: Take | None = None
    attempt: int = 1


ProgressListener = Callable[[Progress], None]
Report = Callable[[str, int], None]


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
            cast.narrator if cue.speaker is None else cast.characters[cue.speaker],
            cue.speaker, cue.delivery, unresolved_speaker=cue.speaker is None,
        )
        cursor = end
    if cursor < len(block.text):
        prose = block.text[cursor:]
        yield Passage(block.chapter, prose, expected_speech(prose.strip()), cast.narrator)


def _preset_cast(cast: VoiceCast, voices: Collection[str]) -> VoiceCast:
    return VoiceCast(preset_voice(cast.narrator, voices), MappingProxyType({
        name: preset_voice(voice, voices) for name, voice in cast.characters.items()
    }))


def validate_retries(retries: int) -> None:
    if retries < 0:
        raise ValueError("Retries cannot be negative.")


class Conversion:
    def __init__(
        self, chapters: Sequence[Chapter], selected: Sequence[int], narrator_voice: str, workspace: Path,
        *, cast_planner: CastPlanner | None = None, resume: bool = False, backend: str = "",
        voices: Collection[str] = PRESET_VOICES,
    ) -> None:
        selected_numbers = set(selected)
        if not selected_numbers or selected_numbers - {chapter.number for chapter in chapters}:
            raise ValueError("Select one or more valid chapter numbers.")
        if not narrator_voice.strip():
            raise ValueError("An approved narrator voice is required.")
        self._workspace = workspace
        self._voices = voices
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
        self._takes: list[Take] = []
        self._staged: dict[int, tuple[str, Take]] = {}
        self._checkpoint = workspace / "conversion.json" if resume else None
        if self._checkpoint is not None:
            inputs = [backend, narrator_voice, cast_planner is not None, [asdict(block) for block in self._blocks]]
            self._identity = sha256(json.dumps(inputs).encode()).hexdigest()
            workspace.mkdir(parents=True, exist_ok=True)
            if self._checkpoint.exists():
                self._restore()
                return
        if cast_planner is not None:
            proposal, self._cues = cast_planner(self._blocks, narrator_voice)
            self._cast = self._proposal = VoiceCast(proposal.narrator, MappingProxyType(dict(proposal.characters)))
        else:
            self._cast = VoiceCast(narrator_voice, MappingProxyType({}))
        self._passages = self._assign_voices(self._cast)
        self._save()

    def _save(self) -> None:
        if self._checkpoint is None:
            return
        state = {
            "identity": self._identity,
            "narrator": self._cast.narrator,
            "characters": dict(self._cast.characters),
            "proposed": self._proposal is not None,
            "cues": {number: [asdict(cue) for cue in cues] for number, cues in self._cues.items()},
            "takes": [take.record() for take in self._takes],
            "staged": {index: [voice, take.record()] for index, (voice, take) in self._staged.items()},
        }
        # Commit the complete snapshot only after the selected WAVs are closed.
        with tempfile.NamedTemporaryFile("w", dir=self._workspace, delete=False) as stream:
            json.dump(state, stream)
        Path(stream.name).replace(self._checkpoint)

    def _restore(self) -> None:
        state = json.loads(self._checkpoint.read_text())
        if state["identity"] != self._identity:
            raise ValueError("This workspace belongs to a different conversion. Choose a new workspace.")
        self._cast = VoiceCast(state["narrator"], MappingProxyType(state["characters"]))
        self._proposal = self._cast if state["proposed"] else None
        self._cues = {
            int(number): [DialogueCue(**cue) for cue in cues]
            for number, cues in state["cues"].items()
        }
        self._passages = self._assign_voices(self._cast)

        def restore_take(record: dict) -> Take:
            if Path(record["audio"]).name != record["audio"] or not record["audio"].endswith(".wav"):
                raise ValueError("Invalid Take path in workspace.")
            record["audio"] = self._workspace / record["audio"]
            return Take(**record)

        self._takes = [restore_take(record) for record in state["takes"]]
        self._staged = {
            int(index): (voice, restore_take(record))
            for index, (voice, record) in state.get("staged", {}).items()
        }

    def _assign_voices(self, cast: VoiceCast) -> tuple[Passage, ...]:
        return tuple(
            passage for block in self._blocks
            for passage in _cast_passages(block, self._cues.get(block.number, ()), cast)
        )

    @property
    def proposed_voice_cast(self) -> VoiceCast | None:
        """Expose the proposed assignments while approval is pending."""
        return self._proposal

    @property
    def approved_voice_cast(self) -> VoiceCast | None:
        return self._cast if self._proposal is None else None

    def approve_voice_cast(self, cast: VoiceCast) -> None:
        if self._proposal is None:
            raise ValueError("There is no Voice Cast awaiting approval.")
        if cast.characters.keys() != self._proposal.characters.keys():
            raise ValueError("Approve a voice for every proposed character.")
        approved = _preset_cast(cast, self._voices)
        self._passages = self._assign_voices(approved)
        self._proposal = None
        self._cast = approved
        self._save()

    @property
    def passages(self) -> tuple[Passage, ...]:
        return self._passages

    @property
    def takes(self) -> tuple[Take, ...]:
        return tuple(self._takes)

    @property
    def pending_reviews(self) -> tuple[PassageReview, ...]:
        return tuple(
            review
            for number, (passage, take) in enumerate(zip(self.passages, self.takes), 1)
            if not take.approved and (review := PassageReview(number, passage, take)).reasons
        )

    def approve_take(self, take: Take) -> None:
        for review in self.pending_reviews:
            if review.take == take and take.intact():
                self._takes[review.number - 1] = replace(take, approved=True)
                self._save()
                return
        raise ValueError("This Take is not awaiting review.")

    def preview(self, output: Path) -> None:
        master_mp3(self._complete_audio(), output, 0, None)

    def _complete_audio(self) -> list[Path]:
        missing = [
            str(index + 1) for index in range(len(self.passages))
            if index >= len(self._takes) or not self._takes[index].intact()
        ]
        if missing:
            raise ExportBlocked(f"Audio is missing or changed for passages {', '.join(missing)}.")
        return [take.audio for take in self._takes]

    def should_retry(self, passage: Passage, transcript: str) -> bool:
        """Decide whether to re-record a failed Transcript Check. Skipping keeps the review flag."""
        return True

    def render(
        self,
        generate: Callable[..., None],
        transcribe: Callable[[Path], str | None] | None = None,
        *, retries: int = 1, on_progress: ProgressListener | None = None,
    ) -> None:
        """Generate one lossless WAV per passage and transcribe it when requested."""
        if self._proposal is not None:
            raise ValueError("Approve the Voice Cast before narration starts.")
        validate_retries(retries)
        generate = adapt_generator(generate)
        if self._checkpoint is None:
            for _, take in self._staged.values():
                take.audio.unlink(missing_ok=True)
            self._staged.clear()
            for take in self._takes:
                take.audio.unlink(missing_ok=True)
            self._takes.clear()
        total = len(self.passages)

        def reporter(index: int) -> Report | None:
            if on_progress is None:
                return None
            return lambda stage, attempt: on_progress(
                Progress(stage, index + 1, total, self.passages[index], attempt=attempt)
            )

        def finished(index: int, stage: str = "done") -> None:
            if on_progress is not None:
                on_progress(Progress(stage, index + 1, total, self.passages[index], self._takes[index]))

        measured = False
        for index, take in enumerate(self._takes):
            passage = self.passages[index]
            intact = take.intact()
            if intact and take.silence is None:
                # Saved before silence was checked. The listener has already heard an approved Take.
                checked = replace(take, silence=longest_silence(take.audio))
                if checked.long_silence and not take.approved and retries:
                    self.replace_take(take, generate, transcribe, retries=retries - 1, report=reporter(index))
                    finished(index)
                    continue
                self._takes[index] = take = checked
                measured = True
            if not intact:
                # The recording was lost rather than rejected, so repeat its attempt.
                self._takes[index] = self._record(
                    passage, generate, transcribe, retries, report=reporter(index), attempt=take.attempt,
                )
            elif transcribe is not None and take.transcript is None:
                if report := reporter(index):
                    report("checking", 1)
                checked = self._check(passage, take.audio, transcribe, take.attempt)
                if checked.transcript is None:
                    finished(index, "resumed")
                    continue
                # Whisper often invents words in silence, which must not undo an approval of that silence.
                approved = take.approved and (checked.passed or checked.long_silence)
                if not (checked.passed or approved) and retries and self.should_retry(passage, checked.transcript):
                    self.replace_take(take, generate, transcribe, retries=retries - 1, report=reporter(index))
                    finished(index)
                    continue
                self._takes[index] = replace(checked, approved=approved)
            else:
                finished(index, "resumed")
                continue
            self._save()
            finished(index)
        if measured:
            self._save()
        for index in range(len(self._takes), total):
            self._takes.append(self._record(self.passages[index], generate, transcribe, retries, report=reporter(index)))
            self._save()
            finished(index)

    def change_voice_cast(
        self, cast: VoiceCast, generate: Callable[..., None],
        transcribe: Callable[[Path], str | None], *, retries: int = 1,
        on_progress: ProgressListener | None = None,
    ) -> None:
        """Record and check only existing Takes whose voice assignment changes."""
        if self._proposal is not None:
            raise ValueError("Approve the Voice Cast before changing voices.")
        if cast.characters.keys() != self._cast.characters.keys():
            raise ValueError("Keep the same characters when changing voices.")
        if transcribe is None:
            raise ValueError("Voice changes require Transcript Checks.")
        validate_retries(retries)
        generate = adapt_generator(generate)
        approved = _preset_cast(cast, self._voices)
        passages = self._assign_voices(approved)
        previous_cast, previous_passages = self._cast, self._passages
        previous = self._takes
        updated = previous.copy()
        changed = [
            i for i in range(len(previous))
            if passages[i].voice != self.passages[i].voice.strip().lower()
        ]
        total = len(changed)

        def emit(i: int, stage: str, take: Take | None = None, attempt: int = 1) -> None:
            if on_progress is not None:
                on_progress(Progress(stage, i + 1, total, passages[i], take, attempt))

        for i in changed:
            voice = passages[i].voice
            staged = self._staged.get(i)
            if staged and staged[0] == voice and staged[1].intact():
                updated[i] = staged[1]
                emit(i, "resumed", updated[i])
                continue
            updated[i] = self._record(
                passages[i], generate, transcribe, retries, require_check=True,
                report=None if on_progress is None else lambda stage, attempt, i=i: emit(i, stage, attempt=attempt),
            )
            self._staged[i] = (voice, updated[i])
            self._save()
            emit(i, "done", updated[i])
            if staged:
                staged[1].audio.unlink(missing_ok=True)

        # Publish the complete cast and its recordings in one checkpoint.
        staged_takes, self._staged = self._staged, {}
        self._cast, self._passages, self._takes = approved, passages, updated
        try:
            self._save()
        except BaseException:
            self._cast, self._passages, self._takes = previous_cast, previous_passages, previous
            self._staged = staged_takes
            raise
        for i, (_, take) in staged_takes.items():
            if updated[i] is not take:
                take.audio.unlink(missing_ok=True)
        for i in changed:
            previous[i].audio.unlink(missing_ok=True)

    def replace_take(
        self, take: Take, generate: Callable[..., None],
        transcribe: Callable[[Path], str | None] | None = None, *, retries: int = 1, report: Report | None = None,
    ) -> None:
        """Replace only the selected recording, discarding its review decision.

        A transcriber must return a transcript, or the original recording is kept.
        """
        validate_retries(retries)
        generate = adapt_generator(generate)
        index = self._takes.index(take)
        self._takes[index] = self._record(
            self.passages[index], generate, transcribe, retries, require_check=transcribe is not None,
            report=report, attempt=take.attempt + 1,
        )
        self._save()
        take.audio.unlink(missing_ok=True)

    @staticmethod
    def _check(
        passage: Passage, audio: Path, transcribe: Callable[[Path], str | None] | None, attempt: int,
    ) -> Take:
        digest = _audio_digest(audio)
        transcript = transcribe(audio) if transcribe is not None else None
        expected = spoken_words(passage.expected_speech)
        passed = transcript is not None and bool(expected) and spoken_words(transcript) == expected
        return Take(transcript, passed, audio, digest=digest, attempt=attempt, silence=longest_silence(audio))

    def _record(
        self, passage: Passage, generate: Callable[..., None],
        transcribe: Callable[[Path], str | None] | None, retries: int, *, require_check: bool = False,
        report: Report | None = None, attempt: int = 1,
    ) -> Take:
        """Record until a Take passes. Progress counts this call's tries; attempt counts the passage's."""
        reported = 1
        while True:
            with tempfile.NamedTemporaryFile(dir=self._workspace, suffix=".wav", delete=False) as target:
                audio = Path(target.name)
            try:
                if report is not None:
                    report("generating", reported)
                generate(passage.expected_speech, passage.voice, audio, delivery=passage.delivery, attempt=attempt)
                with wave.open(str(audio), "rb") as wav:
                    if not wav.getnframes():
                        raise ValueError("Speech generation returned empty audio.")
                if report is not None and transcribe is not None:
                    report("checking", reported)
                take = self._check(passage, audio, transcribe, attempt)
                retry = retries > 0 and (take.long_silence or (
                    take.transcript is not None and not take.passed and self.should_retry(passage, take.transcript)
                ))
                if require_check and take.transcript is None and not retry:
                    raise ValueError("A replacement Take requires a Transcript Check.")
            except BaseException:
                audio.unlink(missing_ok=True)
                raise
            if not retry:
                return take
            audio.unlink()
            retries -= 1
            reported += 1
            attempt += 1

    def export(
        self, output: Path, *, require_transcript_check: bool = True,
        pause_ms: int = 0, loudness_lufs: float | None = None,
    ) -> None:
        """Publish complete audio after required checks and reviews have cleared."""
        audio = self._complete_audio()
        if reviews := self.pending_reviews:
            pending = ", ".join(str(review.number) for review in reviews)
            raise ExportBlocked(f"Passage Review is pending for passages {pending}.")
        unmeasured = [
            str(number) for number, take in enumerate(self._takes, 1)
            if take.silence is None and not take.approved
        ]
        if unmeasured:
            raise ExportBlocked(f"Render again to check passages {', '.join(unmeasured)} for long silence.")
        if require_transcript_check:
            unchecked = [
                str(number) for number, take in enumerate(self._takes, 1)
                if take.transcript is None
            ]
            if unchecked:
                raise ExportBlocked(f"Transcript Check is missing for passages {', '.join(unchecked)}.")
        master_mp3(audio, output, pause_ms, loudness_lufs)
