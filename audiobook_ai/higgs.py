"""Local Higgs Audio V3 synthesis using SGLang-Omni's speech endpoint."""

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


class HiggsSpeech:
    def __init__(self, voices: Path) -> None:
        self.voices = voices.resolve()

    def __call__(self, text: str, voice: str, target: Path, *, delivery: str) -> None:
        name = preset_voice(voice)
        audio = self.voices / f"{name}.wav"
        transcript = (self.voices / f"{name}.txt").read_text(encoding="utf-8").strip()
        if not audio.is_file() or not transcript:
            raise ValueError(f"Higgs needs {audio} and a nonempty matching transcript.")
        payload = {
            "model": "bosonai/higgs-audio-v3-tts-4b",
            "voice": "default",
            "input": DELIVERY_PREFIX[delivery] + text,
            "references": [{"audio_path": str(audio), "text": transcript}],
            "response_format": "wav",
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
