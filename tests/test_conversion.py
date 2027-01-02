import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
import wave
from zipfile import ZipFile

from audiobook_ai import Conversion, ExportBlocked, VoiceCast, plan_voice_cast, read_chapters
from audiobook_ai.__main__ import main
from audiobook_ai.epub import Chapter
from audiobook_ai.casting import DialogueCue
from audiobook_ai.conversion import (
    HIGGS_PASSAGE_LIMIT, PASSAGE_LIMIT, PASSAGE_LIMITS, _passage_text, passage_limit,
)


class PassageSplitTest(unittest.TestCase):
    def test_short_blocks_stay_whole(self) -> None:
        block = "One sentence. Two sentences."
        self.assertEqual(list(_passage_text(block, preserve_spacing=False, limit=len(block))), [block])

    def test_long_blocks_split_at_sentence_ends_packing_whole_sentences(self) -> None:
        block = "First one here. “Second, quoted!” Third (aside?)  Fourth ends."
        self.assertEqual(list(_passage_text(block, preserve_spacing=False, limit=35)),
                         ["First one here. “Second, quoted!”", "Third (aside?)  Fourth ends."])
        self.assertEqual(list(_passage_text(block, preserve_spacing=False, limit=20)),
                         ["First one here.", "“Second, quoted!”", "Third (aside?)", "Fourth ends."])

    def test_only_an_over_long_sentence_is_cut_at_a_space(self) -> None:
        block = "Short one. " + "word " * 10 + "end. Last."
        self.assertEqual(list(_passage_text(block, preserve_spacing=False, limit=30)),
                         ["Short one.", "word word word word word word", "word word word word end. Last."])

    def test_preserved_spacing_reproduces_the_block(self) -> None:
        block = "Alpha beta.  “Gamma!”\nDelta epsilon zeta eta theta iota kappa lambda. Mu? Nu."
        for limit in (5, 12, 20, 40):
            with self.subTest(limit=limit):
                pieces = list(_passage_text(block, preserve_spacing=True, limit=limit))
                self.assertGreater(len(pieces), 1)
                self.assertEqual("".join(pieces), block)

    def test_higgs_uses_a_lower_limit_than_other_engines(self) -> None:
        self.assertEqual(passage_limit("higgs:/voices"), HIGGS_PASSAGE_LIMIT)
        self.assertLess(HIGGS_PASSAGE_LIMIT, PASSAGE_LIMIT)
        for backend in ("cuda", "drama3:/voices", ""):
            with self.subTest(backend=backend):
                self.assertEqual(passage_limit(backend), PASSAGE_LIMIT)
        chapters = [Chapter(1, "Chapter 1", ("Chapter 1", ("Sentence number one. " * 40).strip()))]
        with tempfile.TemporaryDirectory() as directory:
            for backend, limit, count in (("higgs:voices", HIGGS_PASSAGE_LIMIT, 3), ("cuda", PASSAGE_LIMIT, 2)):
                with self.subTest(backend=backend):
                    passages = Conversion(chapters, [1], "ryan", Path(directory), backend=backend).passages
                    self.assertEqual(len(passages), count)
                    self.assertTrue(all(len(p.source_text) <= limit for p in passages))
                    self.assertTrue(all(p.source_text.endswith(".") for p in passages[1:]))


def write_epub(path: Path) -> None:
    with ZipFile(path, "w") as book:
        book.writestr("mimetype", "application/epub+zip")
        book.writestr("META-INF/container.xml", """
            <container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
              <rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles>
            </container>
        """)
        book.writestr("OPS/book.opf", """
            <package xmlns="http://www.idpf.org/2007/opf" version="3.0">
              <manifest>
                <item id="two" href="text/two.xhtml" media-type="application/xhtml+xml"/>
                <item id="one" href="text/chapter%201.xhtml" media-type="application/xhtml+xml"/>
                <item id="extra" href="text/extra.xhtml" media-type="application/xhtml+xml"/>
                <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
              </manifest>
              <spine><itemref idref="one"/><itemref idref="extra" linear="no"/><itemref idref="two"/></spine>
            </package>
        """)
        book.writestr("OPS/text/chapter 1.xhtml", """
            <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
              <body><section epub:type="chapter">
                <h1>Chapter 1</h1>
                <p>Dr. <em>Vale</em> counted 12 steps<a epub:type="noteref" href="#note">1</a>.</p>
                <p>“Come in,” she said.</p>
                <aside epub:type="footnote" id="note"><p>Unspoken footnote.</p></aside>
                <figure><img src="door.jpg"/><figcaption><p>Unspoken caption.</p></figcaption></figure>
              </section></body>
            </html>
        """)
        book.writestr("OPS/text/two.xhtml", """
            <html xmlns="http://www.w3.org/1999/xhtml"><body>
              <h1 id="two">Chapter 2</h1><p>“Come in,” she repeated. It was −2 degrees.</p>
              <h1 id="three">Chapter 3</h1><p>She closed the door.</p>
            </body></html>
        """)
        book.writestr("OPS/nav.xhtml", """
            <html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"><body>
              <nav epub:type="toc"><ol>
                <li><a href="text/chapter%201.xhtml">Chapter 1</a></li>
                <li><a href="text/two.xhtml#two">Chapter 2</a></li>
                <li><a href="text/two.xhtml#three">Chapter 3</a></li>
              </ol></nav>
            </body></html>
        """)


SOURCE = [
    "Chapter 1", "Dr. Vale counted 12 steps.", "“Come in,” she said.",
    "Chapter 2", "“Come in,” she repeated. It was −2 degrees.",
]
TRANSCRIPTS = [
    "chapter one", "Doctor Vale counted twelve steps", "Come in, she said",
    "Chapter 2", "Come in, she repeated. It was minus two degrees.",
]
FREQUENCIES = [300, 450, 600, 750, 900, 1050, 1200, 1350, 1500]


def decode_mp3(output: Path) -> tuple[int, ...]:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(output), "-f", "s16le",
        "-ac", "1", "-ar", "24000", "pipe:1",
    ])
    return struct.unpack(f"<{len(raw) // 2}h", raw)


def passage_frequency(samples: tuple[int, ...], start: int) -> int:
    # Count rising zero crossings in the middle 100 ms of a 250 ms test tone.
    tone = samples[start + 1800:start + 4200]
    return 10 * sum(a < 0 <= b for a, b in zip(tone, tone[1:]))


class Speech:
    def __init__(self, transcripts: list[str | None]) -> None:
        self.transcripts = transcripts
        self.requests: list[tuple[str, str]] = []
        self.checked: list[Path] = []

    def generate(self, text: str, voice: str, target: Path) -> None:
        frequency = FREQUENCIES[len(self.requests)]
        self.requests.append((text, voice))
        with wave.open(str(target), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            samples = (int(16000 * math.sin(2 * math.pi * frequency * n / 24000)) for n in range(6000))
            audio.writeframes(struct.pack("<6000h", *samples))

    def transcribe(self, audio: Path) -> str | None:
        with wave.open(str(audio), "rb") as recording:
            assert recording.getnframes() == 6000
        self.checked.append(audio)
        return self.transcripts[len(self.checked) - 1]


class ConversionTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.epub = self.directory / "book.epub"
        write_epub(self.epub)
        self.output = self.directory / "book.mp3"

    def assert_mp3_passage_order(self, count: int, frequencies: list[int] = FREQUENCIES) -> None:
        samples = decode_mp3(self.output)
        self.assertAlmostEqual(len(samples), 6000 * count, delta=1152)
        for index, frequency in enumerate(frequencies[:count]):
            self.assertAlmostEqual(passage_frequency(samples, index * 6000), frequency, delta=10)

    def test_checks_selected_chapters_and_exports_in_spine_order(self) -> None:
        chapters = read_chapters(self.epub)
        self.assertEqual([(chapter.number, chapter.title) for chapter in chapters],
                         [(1, "Chapter 1"), (2, "Chapter 2"), (3, "Chapter 3")])
        conversion = Conversion(chapters, [2, 1], "en-us", self.directory)
        self.assertEqual([passage.source_text for passage in conversion.passages], SOURCE)
        self.assertEqual(conversion.passages[1].expected_speech, "Doctor Vale counted twelve steps.")

        speech = Speech(list(TRANSCRIPTS))
        conversion.render(speech.generate, speech.transcribe)
        self.assertEqual([voice for _, voice in speech.requests], ["en-us"] * len(SOURCE))
        self.assertEqual([text for text, _ in speech.requests],
                         [passage.expected_speech for passage in conversion.passages])
        self.assertEqual([take.transcript for take in conversion.takes], TRANSCRIPTS)
        self.assertTrue(all(take.passed for take in conversion.takes))
        conversion.export(self.output)

        self.assert_mp3_passage_order(len(SOURCE))

    def test_character_recast_rechecks_only_her_dialogue_across_chapters(self) -> None:
        cast = VoiceCast("ryan", {"Dr. Vale": "serena"})
        cue = DialogueCue(0, 10, "Dr. Vale", "soft")
        conversion = Conversion(
            read_chapters(self.epub), [1, 2], "ryan", self.directory,
            cast_planner=lambda blocks, narrator: (cast, {3: [cue], 5: [cue]}),
        )
        conversion.approve_voice_cast(cast)
        speech = Speech([
            "Chapter", "Doctor Vale counted twelve steps", "Come", "She said",
            "Chapter two", "Come in", "She repeated it was minus two degrees",
            "Come", "Come in",
        ])
        conversion.render(speech.generate, speech.transcribe, retries=0)
        for review in conversion.pending_reviews:
            conversion.approve_take(review.take)
        original = conversion.takes
        conversion.change_voice_cast(
            VoiceCast("ryan", {"Dr. Vale": "vivian"}), speech.generate, speech.transcribe, retries=0,
        )
        self.assertEqual(speech.requests[7:], [("“Come in,”", "vivian")] * 2)
        self.assertEqual(speech.checked[7:], [conversion.takes[i].audio for i in (2, 5)])
        for index in (0, 1, 3, 4, 6):
            self.assertEqual(conversion.takes[index], original[index])
        review, = conversion.pending_reviews
        self.assertEqual(review.number, 3)
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        conversion.approve_take(review.take)
        conversion.export(self.output)
        self.assert_mp3_passage_order(7, [300, 450, 1350, 750, 900, 1500, 1200])

    def test_narrator_recast_renews_unresolved_review_and_keeps_named_speaker(self) -> None:
        cast = VoiceCast("ryan", {"Vale": "ryan"})
        chapters = [Chapter(1, "Chapter 1", ("Chapter 1", SOURCE[1], "“Come in,”", "“Thank you.”"))]
        cues = {3: [DialogueCue(0, 10, None, "soft")], 4: [DialogueCue(0, 12, "Vale", "neutral")]}
        conversion = Conversion(
            chapters, [1], "ryan", self.directory,
            cast_planner=lambda blocks, narrator: (cast, cues),
        )
        conversion.approve_voice_cast(cast)
        speech = Speech(["Chapter one", TRANSCRIPTS[1], "Come in", "Thank you",
                         "Chapter one", TRANSCRIPTS[1], "Come in"])
        conversion.render(speech.generate, speech.transcribe)
        conversion.approve_take(conversion.takes[2])
        named = conversion.takes[3]
        conversion.change_voice_cast(VoiceCast("Aiden", cast.characters), speech.generate, speech.transcribe)
        self.assertEqual(speech.requests[4:], [
            ("Chapter one", "aiden"), ("Doctor Vale counted twelve steps.", "aiden"), ("“Come in,”", "aiden"),
        ])
        self.assertEqual(speech.checked[4:], [take.audio for take in conversion.takes[:3]])
        self.assertEqual(conversion.takes[3], named)
        review, = conversion.pending_reviews
        self.assertEqual(review.reasons, ("Unresolved speaker",))

    def test_failed_recast_keeps_previous_recordings_exportable(self) -> None:
        conversion = Conversion(read_chapters(self.epub), [2], "ryan", self.directory)
        speech = Speech(TRANSCRIPTS[3:])
        conversion.render(speech.generate, speech.transcribe)
        previous = conversion.takes
        with self.assertRaises(RuntimeError):
            conversion.change_voice_cast(
                VoiceCast("aiden", {}), speech.generate,
                Mock(side_effect=["Chapter two", RuntimeError("Whisper interrupted")]),
            )
        self.assertEqual(conversion.takes, previous)
        self.assertEqual([p.voice for p in conversion.passages], ["ryan", "ryan"])
        conversion.export(self.output)
        self.assert_mp3_passage_order(2)

    def test_resume_recast_reuses_checked_passages_and_keeps_previous_cast_until_complete(self) -> None:
        def reopen():
            return Conversion(read_chapters(self.epub), [2], "ryan", self.directory, resume=True)

        conversion = reopen()
        speech = Speech(TRANSCRIPTS[3:])
        conversion.render(speech.generate, speech.transcribe)
        previous = conversion.takes
        cast = VoiceCast("aiden", {})
        with self.assertRaises(KeyboardInterrupt):
            conversion.change_voice_cast(
                cast, speech.generate, Mock(side_effect=["Chapter two", KeyboardInterrupt()]),
            )

        resumed = reopen()
        self.assertEqual(resumed.takes, previous)
        resumed.export(self.output)
        self.assert_mp3_passage_order(2)
        check = Mock(return_value=TRANSCRIPTS[4])
        resumed.change_voice_cast(cast, speech.generate, check)
        self.assertEqual(len(speech.requests), 5)
        check.assert_called_once_with(resumed.takes[1].audio)
        completed = reopen()
        self.assertEqual(completed.approved_voice_cast, cast)
        completed.export(self.output)
        self.assert_mp3_passage_order(2, [600, 900])

    def test_recast_requires_approval_same_roles_and_transcript_checks(self) -> None:
        cast = VoiceCast("ryan", {"Vale": "serena"})
        conversion = Conversion(
            read_chapters(self.epub), [1], "ryan", self.directory,
            cast_planner=lambda blocks, narrator: (cast, {3: [DialogueCue(0, 10, "Vale", "soft")]}),
        )
        speech = Speech([])
        with self.assertRaises(ValueError):
            conversion.change_voice_cast(cast, speech.generate, speech.transcribe)
        conversion.approve_voice_cast(cast)
        with self.assertRaises(ValueError):
            conversion.change_voice_cast(VoiceCast("aiden", {}), speech.generate, speech.transcribe)
        with self.assertRaises(ValueError):
            conversion.change_voice_cast(VoiceCast("aiden", cast.characters), speech.generate, None)
        with self.assertRaises(ValueError):
            conversion.change_voice_cast(cast, speech.generate, speech.transcribe, retries=-1)
        self.assertEqual(speech.requests, [])

    def test_resume_reuses_analysis_approved_cast_and_checked_takes(self) -> None:
        def reopen():
            return Conversion(
                read_chapters(self.epub), [1], "ryan", self.directory,
                cast_planner=plan_voice_cast, resume=True,
            )

        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=[self.unresolved_reply()]):
            original = reopen()
            original.approve_voice_cast(VoiceCast("aiden", {}))
            speech = Speech([*TRANSCRIPTS[:2], "Come in", "She said"])

            def interrupt(text, voice, target):
                if len(speech.requests) == 2:
                    target.write_bytes(b"partial")
                    raise KeyboardInterrupt
                speech.generate(text, voice, target)

            with self.assertRaises(KeyboardInterrupt):
                original.render(interrupt, speech.transcribe)
            resumed = reopen()

        self.assertIsNone(resumed.proposed_voice_cast)
        self.assertEqual(resumed.takes, original.takes)
        self.assertEqual(len(resumed.takes), 2)
        resumed.render(speech.generate, speech.transcribe)
        self.assertEqual(speech.requests, [
            ("Chapter one", "aiden"), ("Doctor Vale counted twelve steps.", "aiden"),
            ("“Come in,”", "aiden"), ("she said.", "aiden"),
        ])
        self.assertEqual(speech.checked, [take.audio for take in resumed.takes])
        review, = resumed.pending_reviews
        resumed.approve_take(review.take)
        resumed.export(self.output)
        self.assert_mp3_passage_order(4)

    def test_resume_retains_review_decisions_only_for_the_selected_take(self) -> None:
        def reopen():
            return Conversion(read_chapters(self.epub), [2], "ryan", self.directory, resume=True)

        speech = Speech(["Chapter three", "Come out", "Chapter three"])
        original = reopen()
        original.render(speech.generate, speech.transcribe, retries=0)
        first, second = original.pending_reviews
        original.approve_take(first.take)
        resumed = reopen()
        self.assertEqual(resumed.pending_reviews, (second,))
        self.assertTrue(resumed.takes[0].approved)
        resumed.replace_take(resumed.takes[0], speech.generate, speech.transcribe, retries=0)

        replaced = reopen()
        self.assertEqual([review.number for review in replaced.pending_reviews], [1, 2])
        self.assertEqual(replaced.takes[0].audio, speech.checked[-1])
        self.assertNotEqual(replaced.takes[0].audio, first.take.audio)
        with self.assertRaises(ExportBlocked):
            replaced.export(self.output)

    def test_resume_rejects_different_source_selection_voice_or_backend(self) -> None:
        chapters = read_chapters(self.epub)
        Conversion(chapters, [1], "ryan", self.directory, resume=True, backend="cuda")
        for source, selected, narrator, backend in [
            (chapters, [2], "ryan", "cuda"),
            ([Chapter(1, "Chapter 1", ("Updated book",))], [1], "ryan", "cuda"),
            (chapters, [1], "aiden", "cuda"),
            (chapters, [1], "ryan", "higgs"),
        ]:
            with self.subTest(selected=selected, narrator=narrator, backend=backend):
                with self.assertRaisesRegex(ValueError, "workspace"):
                    Conversion(source, selected, narrator, self.directory, resume=True, backend=backend)

    def test_resume_explains_passages_split_differently_by_another_version(self) -> None:
        chapters = [Chapter(1, "Chapter 1", ("Chapter 1", "A long sentence here. " * 30))]
        Conversion(chapters, [1], "ryan", self.directory, resume=True, backend="higgs:voices")
        with patch.dict(PASSAGE_LIMITS, {"higgs": PASSAGE_LIMIT}):
            with self.assertRaisesRegex(ValueError, "split into passages differently.*new workspace"):
                Conversion(chapters, [1], "ryan", self.directory, resume=True, backend="higgs:voices")
        # A workspace saved before the split was recorded still stops with a clear message.
        checkpoint = self.directory / "conversion.json"
        state = json.loads(checkpoint.read_text())
        del state["source"]
        state["identity"] = "older version"
        checkpoint.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "version that split passages differently.*new workspace"):
            Conversion(chapters, [1], "ryan", self.directory, resume=True, backend="higgs:voices")

    def test_cli_reopens_completed_audio_without_loading_speech_again(self) -> None:
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "2", "--voice", "ryan", "--skip-transcript-check",
        ]
        speech = Speech([])
        with (
            patch.object(sys, "argv", args),
            patch("audiobook_ai.__main__.load_cuda_speech", side_effect=[speech.generate]),
        ):
            main()
            self.output.unlink()
            main()
        self.assertEqual(len(speech.requests), 2)
        self.assert_mp3_passage_order(2)

    def test_overwritten_audio_loses_its_check_and_approval(self) -> None:
        def reopen():
            return Conversion(read_chapters(self.epub), [2], "ryan", self.directory, resume=True)

        conversion = reopen()
        speech = Speech(["Chapter two", "Wrong", "Wrong again"])
        conversion.render(speech.generate, speech.transcribe, retries=0)
        flagged = conversion.pending_reviews[0].take
        original = flagged.audio.read_bytes()
        flagged.audio.write_bytes(conversion.takes[0].audio.read_bytes())
        with self.assertRaises(ValueError):
            conversion.approve_take(flagged)
        flagged.audio.write_bytes(original)
        conversion.approve_take(flagged)
        flagged.audio.write_bytes(conversion.takes[0].audio.read_bytes())
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output, require_transcript_check=False)
        resumed = reopen()
        with self.assertRaises(ExportBlocked):
            resumed.export(self.output)
        resumed.render(speech.generate, speech.transcribe, retries=0)
        self.assertEqual(len(speech.requests), 3)
        self.assertEqual(resumed.pending_reviews[0].take.audio, speech.checked[-1])
        self.assertFalse(resumed.takes[1].approved)

    def test_resume_repairs_missing_audio_and_checks_untranscribed_recordings(self) -> None:
        def reopen():
            return Conversion(read_chapters(self.epub), [2], "ryan", self.directory, resume=True)

        speech = Speech(TRANSCRIPTS[3:])
        original = reopen()
        original.render(speech.generate)
        first, second = original.takes
        first.audio.unlink()
        resumed = reopen()
        resumed.render(speech.generate, speech.transcribe)
        self.assertEqual(len(speech.requests), 3)
        self.assertEqual(speech.checked, [resumed.takes[0].audio, second.audio])
        resumed.export(self.output)
        self.assert_mp3_passage_order(2, [600, 450])

    def test_retry_checks_a_distinct_take_and_reuses_surrounding_passages(self) -> None:
        conversion = Conversion(read_chapters(self.epub), [1], "ryan", self.directory)
        speech = Speech([TRANSCRIPTS[0], "Doctor Vale", *TRANSCRIPTS[1:3]])
        conversion.render(speech.generate, speech.transcribe)
        self.assertEqual([text for text, _ in speech.requests], [
            "Chapter one", "Doctor Vale counted twelve steps.",
            "Doctor Vale counted twelve steps.", "“Come in,” she said.",
        ])
        self.assertEqual(len(set(speech.checked)), 4)
        self.assertEqual([take.transcript for take in conversion.takes], TRANSCRIPTS[:3])
        conversion.export(self.output)

    def test_render_reports_progress_including_retries_and_resumed_passages(self) -> None:
        def run(speech: Speech) -> list[tuple[str, int, int, int]]:
            events = []
            conversion = Conversion(read_chapters(self.epub), [1], "ryan", self.directory, resume=True)
            conversion.render(speech.generate, speech.transcribe, on_progress=lambda event: events.append(
                (event.stage, event.number, event.total, event.attempt),
            ))
            return events

        self.assertEqual(run(Speech([TRANSCRIPTS[0], "Doctor Vale", *TRANSCRIPTS[1:3]])), [
            ("generating", 1, 3, 1), ("checking", 1, 3, 1), ("done", 1, 3, 1),
            ("generating", 2, 3, 1), ("checking", 2, 3, 1),
            ("generating", 2, 3, 2), ("checking", 2, 3, 2), ("done", 2, 3, 1),
            ("generating", 3, 3, 1), ("checking", 3, 3, 1), ("done", 3, 3, 1),
        ])
        self.assertEqual(run(Speech([])), [("resumed", n, 3, 1) for n in (1, 2, 3)])

    def test_listener_can_preview_and_approve_the_exact_flagged_take(self) -> None:
        conversion = Conversion(read_chapters(self.epub), [2], "ryan", self.directory)
        speech = Speech(["Chapter two", "First omission", "Come in"])
        conversion.render(speech.generate, speech.transcribe)
        review, = conversion.pending_reviews
        self.assertEqual(review.number, 2)
        self.assertEqual(review.passage.source_text, SOURCE[4])
        self.assertEqual(review.take.audio, speech.checked[-1])
        self.assertEqual(review.take.transcript, "Come in")
        self.assertTrue(review.take.audio.is_file())
        conversion.preview(self.output)
        self.assert_mp3_passage_order(2, [300, 600])
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        conversion.approve_take(review.take)
        self.assertFalse(conversion.pending_reviews)
        conversion.export(self.output)
        self.assert_mp3_passage_order(2, [300, 600])

    def test_replacement_requires_its_own_check_and_review(self) -> None:
        conversion = Conversion(read_chapters(self.epub), [2], "ryan", self.directory)
        speech = Speech(["Chapter 2", "Come in", "Come in", None])
        conversion.render(speech.generate, speech.transcribe, retries=0)
        original = conversion.pending_reviews[0].take
        conversion.approve_take(original)
        conversion.replace_take(conversion.takes[1], speech.generate, speech.transcribe, retries=0)
        replacement = conversion.pending_reviews[0].take
        self.assertNotEqual(original.audio, replacement.audio)
        self.assertEqual(replacement.audio, speech.checked[-1])
        self.assertEqual(conversion.takes[0].audio, speech.checked[0])
        with self.assertRaises(ValueError):
            conversion.approve_take(original)
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        with self.assertRaisesRegex(ValueError, "Transcript Check"):
            conversion.replace_take(replacement, speech.generate, speech.transcribe)
        self.assertEqual(conversion.pending_reviews[0].take, replacement)
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output, require_transcript_check=False)

    def test_missing_recast_transcript_keeps_previous_cast_even_for_unchecked_export(self) -> None:
        chapters = read_chapters(self.epub)
        conversion = Conversion(chapters, [2], "ryan", self.directory, resume=True)
        speech = Speech([*TRANSCRIPTS[3:], None])
        conversion.render(speech.generate, speech.transcribe)
        previous = conversion.takes
        with self.assertRaisesRegex(ValueError, "Transcript Check"):
            conversion.change_voice_cast(VoiceCast("aiden", {}), speech.generate, speech.transcribe)
        resumed = Conversion(chapters, [2], "ryan", self.directory, resume=True)
        self.assertEqual(resumed.takes, previous)
        self.assertEqual(resumed.approved_voice_cast, VoiceCast("ryan", {}))
        resumed.export(self.output, require_transcript_check=False)
        self.assert_mp3_passage_order(2)

    def test_export_requires_every_check_and_preserves_existing_file(self) -> None:
        chapters = read_chapters(self.epub)
        conversion = Conversion(chapters, [2], "en-us", self.directory)
        self.assertEqual([passage.source_text for passage in conversion.passages], SOURCE[3:])
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"existing output")

        for transcript in (
            None, "", "Come in",
            "Please come in she repeated it was minus two degrees",
            "Come out she repeated it was minus two degrees",
            "Come in she repeated it was two degrees",
        ):
            with self.subTest(transcript=transcript):
                speech = Speech(["Chapter two", transcript, transcript])
                conversion.render(speech.generate, speech.transcribe)
                self.assertTrue(conversion.takes[0].passed)
                self.assertFalse(conversion.takes[1].passed)
                with self.assertRaisesRegex(ExportBlocked, "2"):
                    conversion.export(self.output)
                self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_exports_unchecked_audio_only_when_explicitly_requested(self) -> None:
        conversion = Conversion(read_chapters(self.epub), [2], "en-us", self.directory)
        with self.assertRaisesRegex(ExportBlocked, "Audio is missing"):
            conversion.export(self.output, require_transcript_check=False)

        speech = Speech([])
        conversion.render(speech.generate)
        self.assertEqual(speech.checked, [])
        self.assertEqual([take.transcript for take in conversion.takes], [None, None])
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        conversion.export(self.output, require_transcript_check=False)
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(self.output), "-f", "null", "-"],
                       check=True)

    def test_cli_recasts_saved_narrator_and_reuses_checked_replacements(self) -> None:
        speech = Speech(TRANSCRIPTS[3:] * 2)
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "2", "--voice", "Ryan", "--whisper-model", "model.bin",
        ]
        with (
            patch("audiobook_ai.__main__.load_cuda_speech", return_value=speech.generate),
            patch("audiobook_ai.__main__.WhisperTranscriber", return_value=speech),
        ):
            with patch.object(sys, "argv", args):
                main()
            with patch.object(sys, "argv", [*args, "--recast"]), patch("builtins.input", side_effect=["Aiden", "yes"]):
                main()
            with patch.object(sys, "argv", args):
                main()
        self.assertEqual([voice.lower() for _, voice in speech.requests], ["ryan", "ryan", "aiden", "aiden"])
        self.assertEqual(len(speech.checked), 4)
        self.assert_mp3_passage_order(2, [600, 750])

    def test_cli_approves_recurring_cast_before_rendering_checked_mp3(self) -> None:
        speech = Speech([
            "Chapter one", "Doctor Vale counted twelve steps", "Come in", "She said",
            "Chapter two", "Come in", "She repeated it was minus two degrees",
        ])
        events = []
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "2", "1", "--whisper-model", "stub.bin",
        ]

        def chat(request, *, timeout):
            payload = json.loads(request.data)
            self.assertEqual(payload["model"], "qwen3.5:9b-q4_K_M")
            context = json.loads(payload["messages"][-1]["content"])
            blocks = context["blocks"]
            chapters = {block["chapter"] for block in blocks}
            events.append(("analysis", chapters, payload["keep_alive"]))
            self.assertEqual(context["known_speakers"], {"Dr. Vale": "voice_3"} if 2 in chapters else {})
            dialogue = [
                {
                    "block": block["number"], "text": "“Come in,”", "occurrence": 1,
                    "speaker": "Dr. Vale" if block["chapter"] == 1 else "dr. vale",
                    "voice": "Serena", "delivery": "whispered",
                }
                for block in blocks if block["text"].startswith("“Come in,”")
            ]
            return io.BytesIO(json.dumps({
                "done": True, "message": {"content": json.dumps({"dialogue": dialogue})},
            }).encode())

        def approve(prompt):
            events.append(("approval", prompt))
            return next(answers)

        deliveries = []

        def generate(text, voice, target, *, delivery):
            deliveries.append(delivery)
            speech.generate(text, voice, target)

        def load_speech():
            self.assertEqual(events[:2], [("analysis", {1}, "5m"), ("analysis", {2}, 0)])
            self.assertEqual(len(events), 5)
            self.assertIn("Dr. Vale [serena]", events[3][1])
            return generate

        answers = iter(["Aiden", "Vivian", "yes"])
        with (
            patch.object(sys, "argv", args),
            patch("audiobook_ai.casting.MAX_BATCH_CHARS", 60),
            patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=chat),
            patch("builtins.input", side_effect=approve),
            patch("audiobook_ai.__main__.load_cuda_speech", side_effect=load_speech),
            patch("audiobook_ai.__main__.WhisperTranscriber", return_value=speech),
        ):
            main()

        self.assertEqual(deliveries, [
            "neutral", "neutral", "whispered", "neutral", "neutral", "whispered", "neutral",
        ])
        self.assertEqual(speech.requests, [
            ("Chapter one", "aiden"), ("Doctor Vale counted twelve steps.", "aiden"),
            ("“Come in,”", "vivian"), ("she said.", "aiden"),
            ("Chapter two", "aiden"), ("“Come in,”", "vivian"),
            ("she repeated. It was minus two degrees.", "aiden"),
        ])
        self.assert_mp3_passage_order(len(speech.requests))

    def test_higgs_reads_approved_cast_in_order_with_delivery_and_checks(self) -> None:
        speech = Speech(["Chapter one", "Doctor Vale counted twelve steps", "Come in", "She said"])
        for voice in ("aiden", "vivian"):
            speech.generate("", voice, self.directory / f"{voice}.wav")
            (self.directory / f"{voice}.txt").write_text(f"I am {voice}.")
        speech.requests.clear()
        dialogue = [{
            "block": 3, "text": "“Come in,”", "occurrence": 1, "speaker": "Dr. Vale",
            "voice": "serena", "delivery": "whispered",
        }]
        analysis = io.BytesIO(json.dumps({
            "done": True, "message": {"content": json.dumps({"dialogue": dialogue})},
        }).encode())
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--voice", "ryan", "--whisper-model", "stub.bin",
            "--backend", "higgs", "--voice-cast", "--higgs-voices", str(self.directory),
        ]

        def respond():
            self.assertEqual(approve.call_count, 3)
            method, path, body, headers = connection.request.call_args.args
            self.assertEqual((method, path, headers["Content-Type"]),
                             ("POST", "/v1/audio/speech", "application/json"))
            payload = json.loads(body)
            self.assertEqual(payload["model"], "bosonai/higgs-audio-v3-tts-4b")
            self.assertEqual(payload["response_format"], "wav")
            reference, = payload["references"]
            voice = Path(reference["audio_path"]).stem
            self.assertEqual(reference, {
                "audio_path": str(self.directory / f"{voice}.wav"), "text": f"I am {voice}.",
            })
            target = self.directory / "response.wav"
            speech.generate(payload["input"], voice, target)
            return SimpleNamespace(status=200, read=target.read_bytes)

        with (
            patch.object(sys, "argv", args),
            patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=analysis),
            patch("builtins.input", side_effect=["Aiden", "Vivian", "yes"]) as approve,
            patch("http.client.HTTPConnection") as connect,
            patch("audiobook_ai.__main__.WhisperTranscriber", return_value=speech),
        ):
            connection = connect.return_value
            connection.getresponse.side_effect = respond
            main()

        self.assertEqual(speech.requests, [
            ("Chapter one", "aiden"), ("Doctor Vale counted twelve steps.", "aiden"),
            ("<|style:whispering|>“Come in,”", "vivian"), ("she said.", "aiden"),
        ])
        self.assertEqual(len(speech.checked), 4)
        self.assert_mp3_passage_order(4)

    def test_cli_plays_preview_and_flagged_take_before_approval(self) -> None:
        speech = Speech(["Chapter two", "Come in", "Come in"])
        argv = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "2", "--voice", "Ryan", "--whisper-model", "model.bin",
        ]
        stdout = io.StringIO()
        played = []
        run = subprocess.run

        def play_or_run(command, **kwargs):
            if command[0] == "ffplay":
                audio = Path(command[-1])
                self.assertTrue(audio.is_file())
                played.append(audio)
                return subprocess.CompletedProcess(command, 0)
            return run(command, **kwargs)

        with (
            patch.object(sys, "argv", argv),
            patch("sys.stdout", stdout),
            patch("builtins.input", side_effect=["preview", "play", "approve"]),
            patch("subprocess.run", side_effect=play_or_run),
            patch("audiobook_ai.__main__.load_cuda_speech", return_value=speech.generate),
            patch("audiobook_ai.__main__.WhisperTranscriber", return_value=speech),
        ):
            main()
        self.assertIn(SOURCE[4], stdout.getvalue())
        self.assertEqual(played[0].suffix, ".mp3")
        self.assertEqual(played[1], speech.checked[-1])
        self.assert_mp3_passage_order(2, [300, 600])

    def test_cli_declining_cast_never_loads_tts(self) -> None:
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--skip-transcript-check",
        ]
        reply = io.BytesIO(json.dumps({
            "done": True, "message": {"content": '{"dialogue": []}'},
        }).encode())
        load = Mock()
        with (
            patch.object(sys, "argv", args),
            patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=reply),
            patch("builtins.input", side_effect=["", "no"]),
            patch("audiobook_ai.__main__.load_cuda_speech", load),
            patch.object(sys.stderr, "write") as stderr, self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("Voice Cast approval was cancelled", stderr.call_args.args[0])
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_delivery_cues_split_exact_source_and_require_approval(self) -> None:
        text = "“Come in. Sit down!”"
        chapter = Chapter(1, "Chapter 1", ("Chapter 1", text))
        cues = [
            {
                "block": 2, "text": excerpt, "occurrence": 1,
                "speaker": "Dr. Vale", "voice": "Serena", "delivery": delivery,
            }
            for excerpt, delivery in [("“Come in.", "whispered"), ("Sit down!”", "shouted")]
        ]
        reply = io.BytesIO(json.dumps({
            "done": True, "message": {"content": json.dumps({"dialogue": cues})},
        }).encode())
        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=reply):
            conversion = Conversion([chapter], [1], "ryan", self.directory, cast_planner=plan_voice_cast)

        generate = Mock()
        with self.assertRaisesRegex(ValueError, "Approve the Voice Cast"):
            conversion.render(generate)
        generate.assert_not_called()
        conversion.approve_voice_cast(VoiceCast("aiden", {"Dr. Vale": "vivian"}))
        title, first, second = conversion.passages
        self.assertEqual(title.voice, "aiden")
        self.assertEqual(first.source_text + second.source_text, text)
        self.assertEqual([first.delivery, second.delivery], ["whispered", "shouted"])
        self.assertEqual([first.voice, second.voice], ["vivian", "vivian"])

    def test_analysis_includes_surrounding_prose_across_batch_boundaries(self) -> None:
        chapter = Chapter(1, "Arrival", ("Vale turned.", "“Who?”", "Vale asked."))
        requests = []

        def chat(request, *, timeout):
            requests.append(json.loads(json.loads(request.data)["messages"][-1]["content"]))
            return io.BytesIO(json.dumps({
                "done": True, "message": {"content": '{"dialogue": []}'},
            }).encode())

        with (
            patch("audiobook_ai.casting.MAX_BATCH_CHARS", 12),
            patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=chat),
        ):
            conversion = Conversion([chapter], [1], "ryan", self.directory, cast_planner=plan_voice_cast)
        self.assertEqual(requests[1]["preceding_text"], "Vale turned.")
        self.assertEqual(requests[1]["following_text"], "Vale asked.")
        self.assertEqual(tuple(p.source_text for p in conversion.passages), chapter.blocks)

    def looping_chat(self, stuck: str, requests: list[list[int]]):
        """Answer like Qwen, running out of tokens whenever the stuck text is included."""
        def chat(request, *, timeout):
            blocks = json.loads(json.loads(request.data)["messages"][-1]["content"])["blocks"]
            requests.append([block["number"] for block in blocks])
            if any(stuck in block["text"] for block in blocks) and (len(blocks) > 1 or stuck == "Stay"):
                return io.BytesIO(json.dumps({
                    "done": True, "done_reason": "length", "message": {"content": '{"dialogue": [{"block"'},
                }).encode())
            cues = [{
                "block": block["number"], "text": block["text"], "occurrence": 1,
                "speaker": "Vale", "voice": "serena", "delivery": "neutral",
            } for block in blocks if block["text"].startswith("“")]
            return io.BytesIO(json.dumps({
                "done": True, "message": {"content": json.dumps({"dialogue": cues})},
            }).encode())
        return chat

    def test_analysis_splits_a_batch_when_the_model_does_not_finish(self) -> None:
        chapter = Chapter(1, "Arrival", ("Vale turned.", "“Who?”", "Rain fell.", "“Go.”"))
        requests, progress = [], []
        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=self.looping_chat("Who", requests)):
            conversion = Conversion(
                [chapter], [1], "ryan", self.directory,
                cast_planner=lambda blocks, narrator: plan_voice_cast(
                    blocks, narrator, on_batch=lambda done, total: progress.append((done, total)),
                ),
            )
        self.assertEqual(requests, [[1, 2, 3, 4], [1, 2], [1], [2], [3, 4]])
        self.assertEqual(progress[-1], (3, 3))
        self.assertEqual(tuple(p.source_text for p in conversion.passages), chapter.blocks)
        self.assertEqual([p.speaker for p in conversion.passages], [None, "Vale", None, "Vale"])

    def test_analysis_never_casts_a_voice_or_the_narrator_as_a_character(self) -> None:
        chapter = Chapter(1, "Arrival", ("“Who?”", "“Me.”", "“Go.”", "“Stay.”", "“Hush.”"))
        speakers = [("voice_2", "voice_2"), ("Narrator", "voice_1"), ("Dylan", "voice_2"), ("Vale", "voice_3"), ("null", None)]
        reply = {"dialogue": [
            {"block": number, "text": text, "occurrence": 1, "speaker": speaker, "voice": voice, "delivery": "neutral"}
            for number, (text, (speaker, voice)) in enumerate(zip(chapter.blocks, speakers), 1)
        ]}
        requests = []

        def chat(request, *, timeout):
            requests.append(request.data.decode())
            return io.BytesIO(json.dumps({"done": True, "message": {"content": json.dumps(reply)}}).encode())

        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=chat):
            conversion = Conversion([chapter], [1], "ryan", self.directory, cast_planner=plan_voice_cast)
        for voice in ("ryan", "dylan", "uncle_fu", "ono_anna"):
            self.assertNotIn(voice, requests[0])
        self.assertEqual(conversion.proposed_voice_cast.characters, {"Dylan": "vivian", "Vale": "serena"})
        self.assertEqual([p.unresolved_speaker for p in conversion.passages], [True, True, False, False, True])

    def test_analysis_flags_a_single_block_the_model_cannot_finish(self) -> None:
        chapter = Chapter(1, "Arrival", ("Vale turned.", "“Stay.”", "Rain fell.", "“Go.”"))
        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", side_effect=self.looping_chat("Stay", [])):
            with self.assertRaisesRegex(ValueError, "did not finish"):
                Conversion([chapter], [1], "ryan", self.directory, cast_planner=plan_voice_cast)
            with self.assertLogs("audiobook_ai.casting", "WARNING"):
                conversion = Conversion(
                    [chapter], [1], "ryan", self.directory,
                    cast_planner=lambda blocks, narrator: plan_voice_cast(blocks, narrator, review_invalid_cues=True),
                )
        self.assertEqual([p.unresolved_speaker for p in conversion.passages], [False, True, False, False])

    def unresolved_reply(self) -> io.BytesIO:
        cue = {
            "block": 3, "text": "“Come in,”", "occurrence": 1,
            "speaker": None, "voice": None, "delivery": "soft",
        }
        return io.BytesIO(json.dumps({
            "done": True, "message": {"content": json.dumps({"dialogue": [cue]})},
        }).encode())

    def test_cli_shows_unresolved_speaker_and_voice_without_whisper(self) -> None:
        argv = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--skip-transcript-check",
        ]
        stdout = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch("sys.stdout", stdout),
            patch("sys.stderr", io.StringIO()),
            patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=self.unresolved_reply()),
            patch("audiobook_ai.__main__.load_cuda_speech", return_value=Speech([]).generate),
            patch("builtins.input", side_effect=["aiden", "yes", "quit"]),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("Unresolved speaker", stdout.getvalue())
        self.assertIn("Voice: aiden", stdout.getvalue())
        self.assertIn("“Come in,”", stdout.getvalue())
        self.assertNotIn("Whisper: None", stdout.getvalue())
        self.assertFalse(self.output.exists())

    def unresolved_dialogue(self) -> Conversion:
        with patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=self.unresolved_reply()):
            conversion = Conversion(
                read_chapters(self.epub), [1], "ryan", self.directory, cast_planner=plan_voice_cast,
            )
        return conversion

    def test_passing_dialogue_needs_speaker_review_for_each_take(self) -> None:
        conversion = self.unresolved_dialogue()
        conversion.approve_voice_cast(VoiceCast("aiden", {}))
        speech = Speech([*TRANSCRIPTS[:2], "Come in", "She said", "Come in"])
        conversion.render(speech.generate, speech.transcribe)
        review, = conversion.pending_reviews
        self.assertEqual(review.reasons, ("Unresolved speaker",))
        self.assertEqual(review.passage.source_text, "“Come in,”")
        self.assertEqual(review.take.audio, speech.checked[2])
        self.assertTrue(review.take.passed)
        conversion.preview(self.output)
        self.assert_mp3_passage_order(4)
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        conversion.approve_take(review.take)
        conversion.export(self.output)
        conversion.replace_take(conversion.takes[2], speech.generate, speech.transcribe)
        with self.assertRaises(ValueError):
            conversion.approve_take(review.take)
        with self.assertRaises(ExportBlocked):
            conversion.export(self.output)
        replacement, = conversion.pending_reviews
        conversion.approve_take(replacement.take)
        conversion.export(self.output)
        self.assert_mp3_passage_order(4, [300, 450, 900, 750])

    def test_skipping_whisper_still_requires_speaker_review(self) -> None:
        conversion = self.unresolved_dialogue()
        conversion.approve_voice_cast(VoiceCast("ryan", {}))
        conversion.render(Speech([]).generate)
        with self.assertRaisesRegex(ExportBlocked, "Passage Review"):
            conversion.export(self.output, require_transcript_check=False)
        conversion.preview(self.output)
        self.assert_mp3_passage_order(4)
        review, = conversion.pending_reviews
        self.assertEqual(review.reasons, ("Unresolved speaker",))
        conversion.approve_take(review.take)
        conversion.export(self.output, require_transcript_check=False)

    def test_unresolved_dialogue_retains_delivery_and_uses_approved_narrator(self) -> None:
        conversion = self.unresolved_dialogue()
        self.assertEqual(conversion.proposed_voice_cast, VoiceCast("ryan", {}))
        conversion.approve_voice_cast(VoiceCast("aiden", {}))
        self.assertEqual([p.unresolved_speaker for p in conversion.passages], [False, False, True, False])
        self.assertEqual("".join(p.source_text for p in conversion.passages[2:]), SOURCE[2])
        speech = Speech([])
        deliveries = []

        def generate(text, voice, target, *, delivery):
            deliveries.append(delivery)
            speech.generate(text, voice, target)

        conversion.render(generate)
        self.assertEqual(deliveries, ["neutral", "neutral", "soft", "neutral"])
        self.assertEqual(speech.requests[2:], [("“Come in,”", "aiden"), ("she said.", "aiden")])

    def test_cast_rejects_rewritten_dialogue_and_dialogue_on_titles(self) -> None:
        chapters = read_chapters(self.epub)
        for block, text in [(1, "Chapter 1"), (3, "“Go away,”")]:
            with self.subTest(block=block):
                cue = {
                    "block": block, "text": text, "occurrence": 1,
                    "speaker": "Dr. Vale", "voice": "Serena", "delivery": "neutral",
                }
                reply = io.BytesIO(json.dumps({
                    "done": True, "message": {"content": json.dumps({"dialogue": [cue]})},
                }).encode())
                with (
                    patch("audiobook_ai.casting.LOCAL_OLLAMA.open", return_value=reply),
                    self.assertRaisesRegex(ValueError, "does not match the Source Text"),
                ):
                    Conversion(chapters, [1], "ryan", self.directory, cast_planner=plan_voice_cast)

    def test_cli_loads_cuda_qwen_once_and_exports_selected_passages(self) -> None:
        speech = Speech([])

        def write_wav(target: Path, text: str, sample_rate: int, *, subtype: str) -> None:
            self.assertEqual(sample_rate, 24000)
            self.assertEqual(subtype, "PCM_16")
            speech.generate(text, "aiden", target)

        model = Mock()
        model.generate_custom_voice.side_effect = lambda *, text, **kwargs: ([text], 24000)
        load = Mock(return_value=model)
        cuda = SimpleNamespace(
            is_available=Mock(return_value=True),
            is_bf16_supported=Mock(return_value=True),
        )
        bfloat16 = object()
        modules = {
            "torch": SimpleNamespace(version=SimpleNamespace(cuda="12.8"), cuda=cuda, bfloat16=bfloat16),
            "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)),
            "soundfile": SimpleNamespace(write=write_wav),
        }
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--voice", "Aiden", "--skip-transcript-check",
        ]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", args):
            main()

        load.assert_called_once_with(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", device_map="cuda:0",
            dtype=bfloat16, attn_implementation="eager",
        )
        self.assertEqual(model.generate_custom_voice.call_args_list, [
            call(text=text, speaker="aiden", language="English", non_streaming_mode=True)
            for text in ("Chapter one", "Doctor Vale counted twelve steps.", "“Come in,” she said.")
        ])
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(self.output), "-f", "null", "-"],
                       check=True)

    def test_cli_reports_unavailable_cuda_before_loading_model(self) -> None:
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--voice", "Aiden", "--backend", "cuda", "--skip-transcript-check",
        ]
        for cuda_version, gpu_available in [("12.8", False), (None, True)]:
            with self.subTest(cuda_version=cuda_version, gpu_available=gpu_available):
                modules = {
                    "torch": SimpleNamespace(
                        version=SimpleNamespace(cuda=cuda_version),
                        cuda=SimpleNamespace(is_available=Mock(return_value=gpu_available)),
                    ),
                    "qwen_tts": None,
                }
                with (
                    patch.dict(sys.modules, modules), patch.object(sys, "argv", args),
                    patch.object(sys.stderr, "write") as stderr, self.assertRaises(SystemExit) as error,
                ):
                    main()

                self.assertEqual(error.exception.code, 1)
                self.assertIn("PyTorch cannot access a CUDA GPU", stderr.call_args.args[0])
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
