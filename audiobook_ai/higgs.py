"""Local Higgs Audio V3 synthesis using SGLang-Omni's speech endpoint."""

from hashlib import sha256
import http.client
import json
from pathlib import Path

from .casting import PRESET_VOICES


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


def reference_voices(folder: Path) -> list[str]:
    """List every clip that has a transcript, with the user's own names before the presets."""
    names = {
        path.stem for path in folder.glob("*.wav")
        if path.stem == path.stem.strip().lower() and path.with_suffix(".txt").is_file()
    }
    return [*sorted(names - PRESET_VOICES.keys()), *(name for name in PRESET_VOICES if name in names)]


def character_presets(folder: Path, narrator: str) -> dict[str, str]:
    """Leave out presets whose clip is a copy of the narrator's, so no character shares that voice."""
    def clip(name: str) -> bytes | None:
        path = folder / f"{name}.wav"
        return path.read_bytes() if path.is_file() else None

    own = clip(narrator.strip().lower())
    return {
        name: description for name, description in PRESET_VOICES.items() if own is None or clip(name) != own
    } or PRESET_VOICES


class HiggsSpeech:
    label = "Higgs"
    model = "bosonai/higgs-audio-v3-tts-4b"
    port = 8000
    timeout = 600
    delivery_prefix = DELIVERY_PREFIX
    sampling = SAMPLING
    profile_suffix = ".json"

    def __init__(self, voices: Path) -> None:
        self.voices = voices.resolve()

    def profile(self, name: str) -> dict:
        """Load the voice's saved profile, creating it from the reference clip on first use."""
        audio = self.voices / f"{name}.wav"
        script = self.voices / f"{name}.txt"
        transcript = script.read_text(encoding="utf-8").strip() if script.is_file() else ""
        if not audio.is_file() or not transcript:
            raise ValueError(f"{self.label} needs {audio} and a nonempty matching transcript.")
        digest = sha256(audio.read_bytes()).hexdigest()
        path = self.voices / f"{name}{self.profile_suffix}"
        if not path.exists():
            profile = {
                "reference": audio.name, "reference_sha256": digest, "transcript": transcript,
                "seed": int(sha256(name.encode()).hexdigest()[:8], 16) % 2**31, **self.sampling,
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

    def voice(self, profile: dict) -> dict:
        """Describe the reference clip the way this engine's server expects it."""
        audio = str(self.voices / profile["reference"])
        return {"voice": "default", "references": [{"audio_path": audio, "text": profile["transcript"]}]}

    def __call__(self, text: str, voice: str, target: Path, *, delivery: str, attempt: int = 1) -> None:
        name = voice.strip().lower()
        profile = self.profile(name)
        payload = {
            "model": self.model,
            "input": self.delivery_prefix[delivery] + text,
            **self.voice(profile),
            "response_format": "wav",
            **{key: profile[key] for key in ("seed", *self.sampling) if key in profile},
        }
        if attempt > 1:
            # Repeating the seed can repeat the rejected Take. A profile without one counts from 0.
            payload["seed"] = ((profile.get("seed") or 0) + attempt - 1) % 2**31
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request("POST", "/v1/audio/speech", json.dumps(payload),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Local {self.label} synthesis failed (HTTP {response.status}).")
            target.write_bytes(response.read())
        except (http.client.HTTPException, OSError) as exc:
            raise RuntimeError(f"Local {self.label} synthesis on port {self.port} failed: {exc}") from exc
        finally:
            connection.close()
