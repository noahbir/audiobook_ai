"""Local Fish Audio Drama 3 synthesis using audio.cpp's speech endpoint."""

from base64 import b64encode

from .higgs import HiggsSpeech


class DramaSpeech(HiggsSpeech):
    label = "Drama 3"
    model = "drama-3"  # The model id in the audio.cpp server config.
    port = 8001
    timeout = 3600  # Experts stream from disk on small GPUs, so a long passage can take minutes.
    # Drama 3 reads free-form direction in square brackets.
    delivery_prefix = {
        "neutral": "",
        "whispered": "[whispering] ",
        "shouted": "[shouting] ",
        "soft": "[softly] ",
        "tense": "[tense] ",
        "excited": "[excited] ",
        "sad": "[sad] ",
        "angry": "[angry] ",
    }
    # The model's defaults. A low top-k cap can make it fall silent partway.
    sampling = {"temperature": 1.0, "top_p": 0.9}
    profile_suffix = ".drama3.json"

    def voice(self, profile: dict) -> dict:
        audio = (self.voices / profile["reference"]).read_bytes()
        return {
            "voice_ref": {"type": "base64", "data": b64encode(audio).decode("ascii")},
            "reference_text": profile["transcript"],
        }
