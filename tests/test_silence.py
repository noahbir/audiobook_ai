import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from audiobook_ai import Conversion, ExportBlocked, VoiceCast
from audiobook_ai.__main__ import main
from audiobook_ai.casting import DialogueCue
from audiobook_ai.epub import Chapter
from audiobook_ai.silence import longest_silence

RATE = 8000
GOOD = ((1.0, 9000),)
START = ((4.0, 0), (0.5, 9000))
MIDDLE = ((0.5, 9000), (4.0, 300), (0.5, 9000))  # Faint noise, like the silence Higgs generates.
END = ((0.5, 9000), (4.0, 0))
PAUSE = ((0.5, 9000), (2.5, 0), (0.5, 9000))
TEXTS = ("One.", "Two.", "Three.")


def write_wav(target: Path, parts, *, width: int = 2, channels: int = 1) -> None:
    """Write alternating samples at each (seconds, 16-bit level)."""
    with wave.open(str(target), "wb") as audio:
        audio.setparams((channels, width, RATE, 0, "NONE", "not compressed"))
        for seconds, level in parts:
            def sample(value: int) -> bytes:
                if width == 1:
                    return bytes([(value >> 8) + 128])
                return bytes(width - 2) + struct.pack("<h", value)
            audio.writeframes((sample(level) * channels + sample(-level) * channels) * int(seconds * RATE / 2))


class Recorder:
    """Record the planned shape for each text in turn, then good audio."""

    def __init__(self, **plans) -> None:
        self.plans = {text: list(plans.get(text.strip(".").lower(), ())) for text in TEXTS}
        self.requests: list[tuple[str, int]] = []

    def generate(self, text, voice, target, *, delivery, attempt) -> None:
        self.requests.append((text, attempt))
        plan = self.plans.get(text)
        write_wav(target, plan.pop(0) if plan else GOOD)


class LongestSilenceTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.audio = Path(temp.name) / "take.wav"

    def test_measures_every_position_width_and_channel_count(self) -> None:
        for width in (1, 2, 3, 4):
            for channels in (1, 2):
                for parts, expected in (
                    (GOOD, 0), (START, 4), (MIDDLE, 4), (END, 4), (((2.0, 0),), 2),
                    ((*PAUSE, (3.5, 0), *GOOD), 3.5),
                ):
                    with self.subTest(width=width, channels=channels, parts=parts):
                        write_wav(self.audio, parts, width=width, channels=channels)
                        self.assertAlmostEqual(longest_silence(self.audio), expected, places=3)

    def test_sound_in_one_channel_is_not_silence(self) -> None:
        with wave.open(str(self.audio), "wb") as audio:
            audio.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
            audio.writeframes(struct.pack("<4h", 0, 9000, 0, -9000) * RATE * 2)
        self.assertLess(longest_silence(self.audio), 0.001)


class LongSilenceTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.workspace = self.directory / "work"
        self.output = self.directory / "book.mp3"

    def open(self, **options) -> Conversion:
        return Conversion([Chapter(1, "One", TEXTS)], [1], "ryan", self.workspace, resume=True, **options)

    def transcribe(self, audio: Path) -> str:
        """Always hear the right words, as Whisper does when the silence follows them."""
        names = {take.audio: text for take, text in zip(self.conversion.takes, TEXTS)}
        return names.get(audio) or self.recorder.requests[-1][0]

    def old_workspace(self, transcribe=None, **plans) -> None:
        """Save a book as the previous version did, with any silence unnoticed."""
        self.recorder = Recorder(**plans)
        self.conversion = self.open()
        self.conversion.render(self.recorder.generate, transcribe, retries=0)
        self.edit_takes(lambda take: take.pop("silence"))

    def edit_takes(self, edit) -> None:
        checkpoint = self.workspace / "conversion.json"
        state = json.loads(checkpoint.read_text())
        for take in state["takes"]:
            edit(take)
        checkpoint.write_text(json.dumps(state))

    def test_long_silence_anywhere_is_retried_with_and_without_whisper(self) -> None:
        for shape in (START, MIDDLE, END):
            for transcribe in (None, self.transcribe):
                with self.subTest(shape=shape, whisper=transcribe is not None):
                    self.recorder = Recorder(two=[shape])
                    self.conversion = Conversion([Chapter(1, "One", TEXTS)], [1], "ryan", self.directory)
                    self.conversion.render(self.recorder.generate, transcribe)
                    self.assertEqual(self.recorder.requests, [("One.", 1), ("Two.", 1), ("Two.", 2), ("Three.", 1)])
                    self.assertFalse(self.conversion.pending_reviews)

    def test_persistent_silence_blocks_export_until_approved_even_after_a_restart(self) -> None:
        for transcribe in (None, self.transcribe):
            with self.subTest(whisper=transcribe is not None):
                self.workspace = self.directory / f"work-{transcribe is not None}"
                self.recorder = recorder = Recorder(two=[END, END])
                self.conversion = self.open()
                self.conversion.render(recorder.generate, transcribe)
                self.assertEqual(len(recorder.requests), 4)
                with self.assertRaisesRegex(ExportBlocked, "Passage Review is pending for passages 2"):
                    self.conversion.export(self.output, require_transcript_check=False)

                # Resuming leaves the decision to the listener instead of recording again.
                conversion = self.open()
                conversion.render(recorder.generate, transcribe)
                self.assertEqual(len(recorder.requests), 4)
                review, = conversion.pending_reviews
                self.assertEqual((review.number, review.reasons), (2, ("Long silence (4 s)",)))
                conversion.approve_take(review.take)

                approved = self.open()
                approved.render(recorder.generate, transcribe)
                self.assertEqual(len(recorder.requests), 4)
                self.assertFalse(approved.pending_reviews)
                approved.export(self.output, require_transcript_check=transcribe is not None)

    def test_zero_retries_goes_straight_to_review(self) -> None:
        recorder = Recorder(two=[END])
        conversion = self.open()
        conversion.render(recorder.generate, retries=0)
        self.assertEqual(len(recorder.requests), 3)
        self.assertEqual([review.number for review in conversion.pending_reviews], [2])

    def test_take_with_both_faults_shows_both_reasons(self) -> None:
        conversion = self.open()
        conversion.render(Recorder(one=[END]).generate, lambda audio: "Wrong.", retries=0)
        self.assertEqual(conversion.pending_reviews[0].reasons, ("Possible speech error", "Long silence (4 s)"))

    def test_silence_is_retried_even_if_speech_errors_are_not(self) -> None:
        class Lenient(Conversion):
            def should_retry(self, passage, transcript):
                return False

        recorder = Recorder(one=[END])
        conversion = Lenient([Chapter(1, "One", TEXTS)], [1], "ryan", self.directory)
        conversion.render(recorder.generate, lambda audio: "Wrong.")
        self.assertEqual([text for text, _ in recorder.requests], ["One.", "One.", "Two.", "Three."])

    def test_normal_pauses_and_mastering_pauses_are_not_flagged(self) -> None:
        recorder = Recorder(one=[PAUSE], two=[((0.5, 9000), (2.9, 0))], three=[((2.9, 0), (0.5, 9000))])
        conversion = self.open()
        conversion.render(recorder.generate)
        conversion.export(self.output, require_transcript_check=False, pause_ms=5000)
        conversion = self.open()
        conversion.render(recorder.generate)
        conversion.export(self.output, require_transcript_check=False, pause_ms=5000)
        self.assertEqual(len(recorder.requests), 3)

    def test_resuming_an_old_workspace_repairs_only_the_affected_takes(self) -> None:
        for checked_before, whisper in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(checked_before=checked_before, whisper=whisper):
                self.workspace = self.directory / f"work-{checked_before}-{whisper}"
                self.old_workspace(self.transcribe if checked_before else None, two=[END])
                self.assertEqual([take.passed for take in self.conversion.takes], [checked_before] * 3)
                saved = {path: path.read_bytes() for path in self.workspace.glob("*.wav")}
                self.recorder.requests.clear()

                conversion = self.conversion = self.open()
                with self.assertRaisesRegex(ExportBlocked, "1, 2, 3 for long silence"):
                    conversion.export(self.output, require_transcript_check=False)
                old = conversion.takes
                conversion.render(self.recorder.generate, self.transcribe if whisper else None)
                # A new attempt number gives the replacement a new seed.
                self.assertEqual(self.recorder.requests, [("Two.", 2)])
                for index in (0, 2):
                    self.assertEqual(conversion.takes[index].audio.read_bytes(), saved[old[index].audio])
                self.assertFalse(old[1].audio.exists())
                conversion.export(self.output, require_transcript_check=whisper)

                # The measurements are saved, so the next run has nothing left to check.
                with patch("audiobook_ai.conversion.longest_silence", side_effect=AssertionError):
                    self.open().render(self.recorder.generate)

    def test_old_silence_goes_to_review_without_retries(self) -> None:
        self.old_workspace(two=[END])
        conversion = self.open()
        conversion.render(self.recorder.generate, retries=0)
        self.assertEqual(len(self.recorder.requests), 3)
        self.assertEqual([review.number for review in self.open().pending_reviews], [2])

    def test_interrupted_repair_keeps_the_old_recording_and_resumes(self) -> None:
        self.old_workspace(one=[END], three=[END])
        old = self.conversion.takes
        self.recorder.requests.clear()

        def interrupt(text, voice, target, *, delivery, attempt):
            if text == "Three.":
                target.write_bytes(b"partial")
                raise KeyboardInterrupt
            self.recorder.generate(text, voice, target, delivery=delivery, attempt=attempt)

        with self.assertRaises(KeyboardInterrupt):
            self.open().render(interrupt)
        conversion = self.open()
        self.assertNotEqual(conversion.takes[0].audio, old[0].audio)
        self.assertTrue(conversion.takes[2].intact())
        self.assertEqual(conversion.takes[2].audio, old[2].audio)
        conversion.render(self.recorder.generate)
        self.assertEqual(self.recorder.requests, [("One.", 2), ("Three.", 2)])
        self.assertEqual({take.audio for take in conversion.takes}, set(self.workspace.glob("*.wav")))
        conversion.export(self.output, require_transcript_check=False)

    def test_approved_takes_stay_approved_when_checks_are_added(self) -> None:
        for heard in (None, "Two.", "Thank you for watching."):
            with self.subTest(heard=heard):
                self.workspace = self.directory / f"work-{heard}"
                self.old_workspace(two=[END])
                # An earlier version can have approved this Take for another reason.
                self.edit_takes(lambda take: take.update(approved=take["audio"] == self.conversion.takes[1].audio.name))
                conversion = self.conversion = self.open()
                kept = conversion.takes[1].audio
                transcribe = None if heard is None else (
                    lambda audio: heard if audio == kept else self.transcribe(audio)
                )
                for _ in range(2):
                    conversion = self.open()
                    conversion.render(self.recorder.generate, transcribe)
                    self.assertEqual(conversion.takes[1].audio, kept)
                    self.assertFalse(conversion.pending_reviews)
                self.assertEqual(len(self.recorder.requests), 3)
                conversion.export(self.output, require_transcript_check=heard is not None)

    def test_replacement_works_without_whisper_and_is_checked_for_silence(self) -> None:
        recorder = Recorder(two=[END, END, END])
        conversion = self.open()
        conversion.render(recorder.generate, retries=0)
        conversion.approve_take(conversion.takes[1])
        conversion.replace_take(conversion.takes[1], recorder.generate, retries=0)
        self.assertEqual([review.number for review in conversion.pending_reviews], [2])
        conversion.replace_take(conversion.takes[1], recorder.generate)
        self.assertEqual(recorder.requests[3:], [("Two.", 2), ("Two.", 3), ("Two.", 4)])
        self.assertFalse(self.open().pending_reviews)

    def test_silent_replacement_without_a_transcript_is_retried(self) -> None:
        recorder = Recorder(two=[END, END])
        conversion = self.open()
        conversion.render(recorder.generate, retries=0)
        transcripts = iter([None, "Two."])
        conversion.replace_take(conversion.takes[1], recorder.generate, lambda audio: next(transcripts))
        self.assertTrue(conversion.takes[1].passed)
        self.assertFalse(conversion.pending_reviews)

    def test_changed_voices_are_checked_for_silence(self) -> None:
        self.conversion = conversion = self.open()
        self.recorder = Recorder()
        conversion.render(self.recorder.generate, self.transcribe)
        self.recorder = Recorder(one=[END], two=[END, END])
        conversion.change_voice_cast(VoiceCast("aiden", {}), self.recorder.generate, self.transcribe)
        self.assertEqual(self.recorder.requests, [("One.", 1), ("One.", 2), ("Two.", 1), ("Two.", 2), ("Three.", 1)])
        review, = self.open().pending_reviews
        self.assertEqual((review.number, review.reasons), (2, ("Long silence (4 s)",)))

    def test_unresolved_speaker_and_silence_are_reviewed_together(self) -> None:
        cast = VoiceCast("ryan", {})
        conversion = self.open(cast_planner=lambda blocks, narrator: (cast, {2: [DialogueCue(0, 4, None, "neutral")]}))
        conversion.approve_voice_cast(cast)
        conversion.render(Recorder(two=[END]).generate, retries=0)
        review, = conversion.pending_reviews
        self.assertEqual(review.reasons, ("Unresolved speaker", "Long silence (4 s)"))

    def convert(self, recorder: Recorder, answers: list[str]) -> tuple[str, list[Path]]:
        """Run the CLI on the chapter without Whisper, and return its output and what was played."""
        played, stdout, run = [], io.StringIO(), subprocess.run

        def play_or_run(command, **options):
            if command[0] != "ffplay":
                return run(command, **options)
            self.assertTrue(Path(command[-1]).is_file())
            played.append(Path(command[-1]))
            return subprocess.CompletedProcess(command, 0)

        with (
            patch.object(sys, "argv", ["audiobook_ai", "convert", "book.epub", str(self.output), "--chapters", "1",
                                       "--voice", "ryan", "--skip-transcript-check", "--retries", "0"]),
            patch("sys.stdout", stdout), patch("sys.stderr", io.StringIO()),
            patch("builtins.input", side_effect=answers), patch("subprocess.run", side_effect=play_or_run),
            patch("audiobook_ai.__main__.read_chapters", return_value=[Chapter(1, "One", TEXTS)]),
            patch("audiobook_ai.__main__.load_cuda_speech", return_value=recorder.generate),
        ):
            main()
        return stdout.getvalue(), played

    def test_cli_review_plays_retries_and_approves_without_whisper(self) -> None:
        recorder = Recorder(three=[END, END])
        with self.assertRaises(SystemExit):
            self.convert(recorder, ["quit"])
        self.assertFalse(self.output.exists())
        shown, played = self.convert(recorder, ["preview", "play", "retry", "approve", "preview", "play", "approve"])
        self.assertEqual(shown.count("Review: Long silence (4 s)"), 2)
        self.assertNotIn("Whisper", shown)
        # Approval after a retry needs the new Take to be heard, and the preview is rebuilt.
        self.assertIn("Play the flagged Take before approving it.", shown)
        self.assertEqual([path.suffix for path in played], [".mp3", ".wav", ".mp3", ".wav"])
        self.assertNotEqual(played[1], played[3])
        self.assertEqual([attempt for _, attempt in recorder.requests], [1, 1, 1, 2])
        self.assertTrue(self.output.is_file())
        self.convert(recorder, [])  # The approval is saved.

    def test_cli_review_continues_when_the_new_take_is_good(self) -> None:
        recorder = Recorder(three=[END])
        shown, _ = self.convert(recorder, ["retry"])
        self.assertIn("The new Take passed its checks.", shown)
        self.assertTrue(self.output.is_file())


if __name__ == "__main__":
    unittest.main()
