from base64 import b64decode
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from audiobook_ai import Conversion
from audiobook_ai.drama import DramaSpeech
from audiobook_ai.epub import Chapter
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

    def speak(self, speech: HiggsSpeech, text: str = "Hello.", voice: str = "ryan", delivery: str = "neutral") -> None:
        def respond():
            return SimpleNamespace(status=200, read=lambda: b"RIFF audio")

        with patch("http.client.HTTPConnection") as connect:
            connection = connect.return_value
            connection.getresponse.side_effect = respond
            speech(text, voice, self.voices / "out.wav", delivery=delivery)
            self.port = connect.call_args.args[1] if connect.called else None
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

    def test_drama_sends_inline_clip_and_direction_with_its_own_profile(self) -> None:
        self.speak(HiggsSpeech(self.voices))
        self.assertEqual(self.port, 8000)
        self.speak(DramaSpeech(self.voices), "Come in.", delivery="whispered")

        self.assertEqual(self.port, 8001)
        payload = self.payloads[-1]
        self.assertEqual(payload["model"], "drama-3")
        self.assertEqual(payload["input"], "[whispering] Come in.")
        self.assertEqual(payload["voice_ref"]["type"], "base64")
        self.assertEqual(b64decode(payload["voice_ref"]["data"]), b"RIFF ryan reference")
        self.assertEqual(payload["reference_text"], "I am Ryan.")
        self.assertNotIn("top_k", payload)
        profile = json.loads((self.voices / "ryan.drama3.json").read_text(encoding="utf-8"))
        self.assertEqual((payload["seed"], payload["temperature"]), (profile["seed"], 1.0))
        self.assertEqual(json.loads((self.voices / "ryan.json").read_text(encoding="utf-8"))["temperature"], 0.6)


class RetrySeedTest(unittest.TestCase):
    """A rejected Take is recorded again with a new seed, so it does not simply repeat."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.voices = Path(temp.name) / "voices"
        self.workspace = Path(temp.name) / "work"
        self.voices.mkdir()
        (self.voices / "ryan.wav").write_bytes(b"RIFF ryan reference")
        (self.voices / "ryan.txt").write_text("I am Ryan.", encoding="utf-8")
        recording = io.BytesIO()
        with wave.open(recording, "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(bytes(480))
        connect = patch("http.client.HTTPConnection").start()
        self.addCleanup(patch.stopall)
        self.connection = connect.return_value
        self.connection.getresponse.return_value = SimpleNamespace(status=200, read=recording.getvalue)

    def open(self) -> Conversion:
        return Conversion([Chapter(1, "One", ("Hello there.",))], [1], "ryan", self.workspace, resume=True)

    def seeds(self) -> list[int | None]:
        """Return the seeds requested since the last call."""
        sent = [json.loads(call.args[2]).get("seed") for call in self.connection.request.call_args_list]
        self.connection.request.reset_mock()
        return sent

    def test_each_retry_sends_a_new_reproducible_seed_and_keeps_the_profile(self) -> None:
        for engine in (HiggsSpeech, DramaSpeech):
            with self.subTest(engine.label):
                speech = engine(self.voices)
                profile = self.voices / f"ryan{engine.profile_suffix}"
                seed = speech.profile("ryan")["seed"]
                saved = profile.read_bytes()
                for _ in range(2):
                    conversion = Conversion([Chapter(1, "One", ("Hello there.",))], [1], "ryan", self.voices)
                    conversion.render(speech, lambda audio: "wrong", retries=2)
                    self.assertEqual(self.seeds(), [seed, seed + 1, seed + 2])
                self.assertEqual(profile.read_bytes(), saved)

    def test_replacements_never_resend_a_rejected_seed_even_after_a_restart(self) -> None:
        speech = HiggsSpeech(self.voices)
        seed = speech.profile("ryan")["seed"]
        self.open().render(speech, lambda audio: "wrong", retries=1)
        self.assertEqual(self.seeds(), [seed, seed + 1])

        for rejected in (1, 2):
            conversion = self.open()
            conversion.replace_take(conversion.takes[0], speech, lambda audio: "wrong", retries=0)
            self.assertEqual(self.seeds(), [seed + rejected + 1])

        # A lost recording was not rejected, so its attempt is repeated.
        conversion = self.open()
        conversion.takes[0].audio.unlink()
        conversion.render(speech, lambda audio: "Hello there.")
        self.assertEqual(self.seeds(), [seed + 3])

    def test_checking_a_saved_take_replaces_it_with_a_new_seed_in_an_old_workspace(self) -> None:
        speech = HiggsSpeech(self.voices)
        seed = speech.profile("ryan")["seed"]
        self.open().render(speech)
        checkpoint = self.workspace / "conversion.json"
        state = json.loads(checkpoint.read_text())
        del state["takes"][0]["attempt"]  # Workspaces saved before attempts were recorded.
        checkpoint.write_text(json.dumps(state))
        self.seeds()

        self.open().render(speech, lambda audio: "wrong", retries=2)
        self.assertEqual(self.seeds(), [seed + 1, seed + 2])

    def test_checking_a_saved_replacement_remembers_its_attempt(self) -> None:
        speech = HiggsSpeech(self.voices)
        seed = speech.profile("ryan")["seed"]
        self.open().render(speech)
        checkpoint = self.workspace / "conversion.json"
        state = json.loads(checkpoint.read_text())
        state["takes"][0]["attempt"] = 3
        checkpoint.write_text(json.dumps(state))
        self.seeds()

        self.open().render(speech, lambda audio: "wrong", retries=0)
        conversion = self.open()
        conversion.replace_take(conversion.takes[0], speech, lambda audio: "Hello there.")
        self.assertEqual(self.seeds(), [seed + 3])

    def test_retry_seed_stays_in_range_and_works_without_a_profile_seed(self) -> None:
        speech = HiggsSpeech(self.voices)
        profile = speech.profile("ryan")
        for seed, expected in ((2**31 - 1, [2**31 - 1, 0, 1]), (None, [None, 1, 2])):
            with self.subTest(seed=seed):
                profile.pop("seed", None)
                edited = profile if seed is None else {**profile, "seed": seed}
                (self.voices / "ryan.json").write_text(json.dumps(edited), encoding="utf-8")
                conversion = Conversion([Chapter(1, "One", ("Hello there.",))], [1], "ryan", self.voices)
                conversion.render(speech, lambda audio: "wrong", retries=2)
                self.assertEqual(self.seeds(), expected)


if __name__ == "__main__":
    unittest.main()
