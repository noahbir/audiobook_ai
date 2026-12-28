import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audiobook_ai.higgs import HiggsSpeech


class VoiceProfileTest(unittest.TestCase):
    """Each voice keeps one saved profile so every passage and run is generated the same way."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.voices = Path(self.temp.name)
        (self.voices / "ryan.wav").write_bytes(b"RIFF ryan reference")
        (self.voices / "ryan.txt").write_text("I am Ryan.\n", encoding="utf-8")
        self.payloads: list[dict] = []

    def tearDown(self) -> None:
        self.temp.cleanup()

    def speak(self, speech: HiggsSpeech, text: str = "Hello.", voice: str = "ryan") -> None:
        def respond():
            return SimpleNamespace(status=200, read=lambda: b"RIFF audio")

        with patch("http.client.HTTPConnection") as connect:
            connection = connect.return_value
            connection.getresponse.side_effect = respond
            speech(text, voice, self.voices / "out.wav", delivery="neutral")
            if connection.request.called:
                self.payloads.append(json.loads(connection.request.call_args.args[2]))

    def test_first_use_saves_a_voice_profile_and_sends_its_sampling(self) -> None:
        self.speak(HiggsSpeech(self.voices))

        profile = json.loads((self.voices / "ryan.json").read_text(encoding="utf-8"))
        self.assertEqual(profile["reference"], "ryan.wav")
        self.assertEqual(profile["transcript"], "I am Ryan.")
        self.assertEqual(len(profile["reference_sha256"]), 64)
        payload, = self.payloads
        for key in ("seed", "temperature", "top_p", "top_k"):
            self.assertEqual(payload[key], profile[key])
        self.assertLess(profile["temperature"], 0.8)

    def test_every_passage_and_later_run_reuses_the_same_profile(self) -> None:
        self.speak(HiggsSpeech(self.voices), "First passage.")
        self.speak(HiggsSpeech(self.voices), "Second passage, in a new run.")

        first, second = self.payloads
        for key in ("seed", "temperature", "top_p", "top_k", "references"):
            self.assertEqual(first[key], second[key])

    def test_edited_profile_settings_are_used(self) -> None:
        self.speak(HiggsSpeech(self.voices))
        path = self.voices / "ryan.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
        profile.update(seed=7, temperature=0.5)
        path.write_text(json.dumps(profile), encoding="utf-8")

        self.speak(HiggsSpeech(self.voices))
        self.assertEqual((self.payloads[-1]["seed"], self.payloads[-1]["temperature"]), (7, 0.5))

    def test_changed_reference_clip_is_refused(self) -> None:
        self.speak(HiggsSpeech(self.voices))
        (self.voices / "ryan.wav").write_bytes(b"RIFF a different speaker")

        with self.assertRaisesRegex(ValueError, "ryan.wav changed"):
            self.speak(HiggsSpeech(self.voices))
        self.assertEqual(len(self.payloads), 1)

    def test_changed_reference_transcript_is_refused(self) -> None:
        self.speak(HiggsSpeech(self.voices))
        (self.voices / "ryan.txt").write_text("Someone else.", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "ryan.txt changed"):
            self.speak(HiggsSpeech(self.voices))


if __name__ == "__main__":
    unittest.main()
