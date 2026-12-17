import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from audiobook_ai import Conversion, read_chapters
from audiobook_ai.__main__ import main
from audiobook_ai.epub import Chapter
from test_conversion import FREQUENCIES, Speech, TRANSCRIPTS, decode_mp3, passage_frequency, write_epub


class MasteringTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        source = directory / "book.epub"
        write_epub(source)
        self.output = directory / "book.mp3"
        self.conversion = Conversion(read_chapters(source), [1], "ryan", directory)
        self.speech = Speech(TRANSCRIPTS[:3])
        self.conversion.render(self.speech.generate, self.speech.transcribe)

    def test_remaster_from_selected_takes_in_source_order(self) -> None:
        requests = self.speech.requests.copy()
        checked = self.speech.checked.copy()
        originals = [path.read_bytes() for path in checked]
        levels = []
        for pause_ms, target in [(0, -20), (200, -20), (200, -30)]:
            self.conversion.export(self.output, pause_ms=pause_ms, loudness_lufs=target)
            samples = decode_mp3(self.output)
            gap = pause_ms * 24
            self.assertAlmostEqual(len(samples), 3 * 6000 + 2 * gap, delta=576)
            for index, frequency in enumerate(FREQUENCIES[:3]):
                start = index * (6000 + gap)
                self.assertAlmostEqual(passage_frequency(samples, start), frequency, delta=10)
                if index and gap:
                    silence = samples[start - gap + 600:start - 600]
                    self.assertLess(max(map(abs, silence)), 20)
            levels.append(math.sqrt(sum(x*x for x in samples) / len(samples)))
        self.assertAlmostEqual(20 * math.log10(levels[1] / levels[2]), 10, delta=0.5)
        self.assertEqual(self.speech.requests, requests)
        self.assertEqual(self.speech.checked, checked)
        self.assertEqual([path.read_bytes() for path in checked], originals)

    def test_target_loudness_for_a_single_quarter_second_take(self) -> None:
        chapter = Chapter(1, "Hello", ("Hello",))
        with tempfile.TemporaryDirectory(dir=self.output.parent) as workspace:
            conversion = Conversion([chapter], [1], "ryan", Path(workspace))
            speech = Speech(["Hello"])
            conversion.render(speech.generate, speech.transcribe)
            peaks = []
            for target in (-20, -30):
                conversion.export(self.output, loudness_lufs=target)
                samples = decode_mp3(self.output)
                self.assertAlmostEqual(len(samples), 6000, delta=576)
                peaks.append(max(samples))
            self.assertAlmostEqual(20 * math.log10(peaks[0] / peaks[1]), 10, delta=0.5)

    def test_invalid_cli_mastering_stops_before_narration(self) -> None:
        args = [
            "audiobook_ai", "convert", str(self.output.with_suffix(".epub")), str(self.output),
            "--chapters", "1", "--voice", "Ryan", "--skip-transcript-check", "--pause-ms", "-1",
        ]
        with (
            patch.object(sys, "argv", args),
            patch("audiobook_ai.__main__.load_cuda_speech") as load,
            patch.object(sys.stderr, "write"),
            self.assertRaises(SystemExit),
        ):
            main()
        load.assert_not_called()

    def test_invalid_mastering_preserves_existing_output(self) -> None:
        self.output.write_bytes(b"previous")
        for options in ({"pause_ms": -1}, {"loudness_lufs": float("nan")}, {"loudness_lufs": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.conversion.export(self.output, **options)
            self.assertEqual(self.output.read_bytes(), b"previous")
