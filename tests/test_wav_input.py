from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import wave

from audiobook_ai.__main__ import WhisperTranscriber
from audiobook_ai.mastering import master_mp3
from test_conversion import FREQUENCIES, Speech, decode_mp3, passage_frequency


class WavInputTest(unittest.TestCase):
    """Some FFmpeg builds probe short WAV Takes as MPEG-TS unless WAV input is declared."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        # The 750 Hz, 24 kHz, mono, 16-bit, 250 ms Take that FFmpeg n9.0.1 misprobed.
        speech = Speech([])
        speech.requests = [("", "")] * FREQUENCIES.index(750)
        self.take = self.directory / "take.wav"
        speech.generate("Chapter 2", "ryan", self.take)
        self.output = self.directory / "book.mp3"

    def test_preview_and_export_decode_the_take(self) -> None:
        for pause_ms, loudness_lufs in ((0, None), (500, -20)):
            with self.subTest(pause_ms=pause_ms, loudness_lufs=loudness_lufs):
                master_mp3([self.take], self.output, pause_ms, loudness_lufs)
                samples = decode_mp3(self.output)
                self.assertAlmostEqual(len(samples), 6000, delta=576)
                self.assertAlmostEqual(passage_frequency(samples, 0), 750, delta=10)

    def test_invalid_take_cannot_replace_existing_mp3(self) -> None:
        self.output.write_bytes(b"previous")
        for name, data in (("empty.wav", b""), ("noise.wav", b"RIFF\x00\x00\x00\x00not a wave file")):
            broken = self.directory / name
            broken.write_bytes(data)
            with self.subTest(take=name), self.assertRaises(subprocess.CalledProcessError):
                master_mp3([self.take, broken], self.output, 0, None)
            self.assertEqual(self.output.read_bytes(), b"previous")

    def test_whisper_receives_16khz_mono_pcm_wav(self) -> None:
        model = self.directory / "model.bin"
        model.touch()
        formats = []
        run = subprocess.run

        def fake_whisper(command: list[str], **kwargs):
            if command[0] != "whisper-cli":
                return run(command, **kwargs)
            with wave.open(command[command.index("-f") + 1], "rb") as audio:
                formats.append((audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                                audio.getcomptype(), audio.getnframes()))
            Path(command[command.index("-of") + 1]).with_suffix(".txt").write_text("Chapter 2\n")
            return subprocess.CompletedProcess(command, 0)

        with patch("audiobook_ai.__main__.subprocess.run", side_effect=fake_whisper):
            self.assertEqual(WhisperTranscriber(model).transcribe(self.take), "Chapter 2")
        self.assertEqual(formats, [(1, 2, 16000, "NONE", 4000)])


if __name__ == "__main__":
    unittest.main()
