"""Local Higgs Audio V3 synthesis using SGLang-Omni's speech endpoint."""

from hashlib import sha256
import http.client
import json
from pathlib import Path

from .casting import preset_voice


DELIVERY_PREFIX = {
    "neutral": "",
    "whispered": "<|style:whispering|>",
    "shouted": "<|style:shouting|>",
    "soft": "<|prosody:expressive_low|>",
    "tense": "<|emotion:fear|>",
    "excited": "<|emotion:enthusiasm|>",
    "sad": "<|emotion:sadness|>",
    "angry": "<|emotion:anger|>",
}
# Lower than the server default (0.8) so independent requests stay closer to the reference.
SAMPLING = {"temperature": 0.6, "top_p": 0.8, "top_k": 30}


class HiggsSpeech:
    def __init__(self, voices: Path) -> None:
        self.voices = voices.resolve()

    def profile(self, name: str) -> dict:
        """Load the voice's saved profile, creating it from the reference clip on first use."""
        audio = self.voices / f"{name}.wav"
        script = self.voices / f"{name}.txt"
        transcript = script.read_text(encoding="utf-8").strip() if script.is_file() else ""
        if not audio.is_file() or not transcript:
            raise ValueError(f"Higgs needs {audio} and a nonempty matching transcript.")
        digest = sha256(audio.read_bytes()).hexdigest()
        path = self.voices / f"{name}.json"
        if not path.exists():
            profile = {
                "reference": audio.name, "reference_sha256": digest, "transcript": transcript,
                "seed": int(sha256(name.encode()).hexdigest()[:8], 16) % 2**31, **SAMPLING,
            }
            path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
            return profile
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(profile, dict) or profile["reference"] != audio.name:
                raise ValueError
            saved_digest, saved_transcript = profile["reference_sha256"], profile["transcript"]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid voice profile {path}. Fix it or delete it to save a new one.") from exc
        for changed, source in ((saved_digest != digest, audio), (saved_transcript != transcript, script)):
            if changed:
                raise ValueError(
                    f"{source} changed since {path.name} was saved, so {name} would sound different. "
                    f"Restore it, or delete {path.name} to keep the new clip as {name}."
                )
        return profile

    def __call__(self, text: str, voice: str, target: Path, *, delivery: str) -> None:
        name = preset_voice(voice)
        profile = self.profile(name)
        payload = {
            "model": "bosonai/higgs-audio-v3-tts-4b",
            "voice": "default",
            "input": DELIVERY_PREFIX[delivery] + text,
            "references": [{"audio_path": str(self.voices / profile["reference"]), "text": profile["transcript"]}],
            "response_format": "wav",
            **{key: profile[key] for key in ("seed", *SAMPLING) if key in profile},
        }
        connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=600)
        try:
            connection.request("POST", "/v1/audio/speech", json.dumps(payload),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local Higgs synthesis failed (HTTP {response.status}).")
            target.write_bytes(response.read())
        except (http.client.HTTPException, OSError) as exc:
            raise RuntimeError(f"Local Higgs synthesis on port 8000 failed: {exc}") from exc
        finally:
            connection.close()
