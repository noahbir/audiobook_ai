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

from audiobook_ai import Conversion, ExportBlocked, read_chapters
from audiobook_ai.__main__ import main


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
FREQUENCIES = [300, 450, 600, 750, 900]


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

        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(self.output), "-f", "s16le",
            "-ac", "1", "-ar", "24000", "pipe:1",
        ])
        samples = struct.unpack(f"<{len(raw) // 2}h", raw)
        self.assertAlmostEqual(len(samples), 6000 * len(FREQUENCIES), delta=1152)
        for index, frequency in enumerate(FREQUENCIES):
            middle = samples[index * 6000 + 1800:index * 6000 + 4200]
            crossings = sum(a < 0 <= b for a, b in zip(middle, middle[1:]))
            self.assertAlmostEqual(crossings * 10, frequency, delta=10)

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
                speech = Speech(["Chapter two", transcript])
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

    def test_cli_loads_qwen_once_and_exports_selected_passages(self) -> None:
        speech = Speech([])

        def write_wav(target: Path, text: str, sample_rate: int) -> None:
            self.assertEqual(sample_rate, 24000)
            speech.generate(text, "ryan", target)

        model = Mock()
        model.generate_custom_voice.side_effect = lambda text, **kwargs: iter(
            [SimpleNamespace(audio=text, sample_rate=24000)]
        )
        load = Mock(return_value=model)
        modules = {
            "mlx_audio.audio_io": SimpleNamespace(write=write_wav),
            "mlx_audio.tts.utils": SimpleNamespace(load_model=load),
        }
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--voice", "Ryan", "--skip-transcript-check",
        ]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", args):
            main()

        load.assert_called_once_with("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit")
        self.assertEqual(model.generate_custom_voice.call_args_list, [
            call(text, speaker="ryan", language="English", stream=False)
            for text in ("Chapter one", "Doctor Vale counted twelve steps.", "“Come in,” she said.")
        ])
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(self.output), "-f", "null", "-"],
                       check=True)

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
            "torch": SimpleNamespace(cuda=cuda, bfloat16=bfloat16),
            "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)),
            "soundfile": SimpleNamespace(write=write_wav),
        }
        args = [
            "audiobook_ai", "convert", str(self.epub), str(self.output),
            "--chapters", "1", "--voice", "Aiden", "--backend", "cuda", "--skip-transcript-check",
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
        modules = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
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
