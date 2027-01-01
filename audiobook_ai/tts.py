"""Load Qwen3-TTS on an NVIDIA GPU and generate one WAV per passage."""

from collections.abc import Callable
from inspect import signature
from pathlib import Path


def adapt_generator(generate: Callable[..., None]) -> Callable[..., None]:
    """Keep generators usable that take three arguments, or delivery without attempt."""
    options = {"delivery": "neutral", "attempt": 1}
    try:
        accepted = signature(generate)
        # A bare **options may forward to a generator that predates attempt, so require the name.
        if "attempt" not in accepted.parameters:
            del options["attempt"]
        accepted.bind("", "", Path(), **options)
    except (TypeError, ValueError):
        options = {}
    if "attempt" in options:
        return generate

    def adapted(text: str, voice: str, target: Path, *, delivery: str, attempt: int = 1) -> None:
        generate(text, voice, target, **({"delivery": delivery} if options else {}))

    return adapted


def load_cuda_speech() -> Callable[..., None]:
    try:
        import torch
    except ImportError as exc:
        raise ValueError("The CUDA backend requires CUDA-enabled PyTorch. See the NVIDIA setup in README.md.") from exc

    if not torch.version.cuda or not torch.cuda.is_available():
        raise ValueError(
            "PyTorch cannot access a CUDA GPU. Check that nvidia-smi detects your GPU "
            "and that CUDA-enabled PyTorch is installed. See the NVIDIA setup in README.md."
        )

    try:
        from qwen_tts import Qwen3TTSModel
        from soundfile import write
    except ImportError as exc:
        raise ValueError(
            "The CUDA backend requires Qwen3-TTS. Install it with "
            "python -m pip install -r requirements-cuda.txt."
        ) from exc

    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16,
        attn_implementation="eager",
    )

    def generate(text: str, voice: str, target: Path, *, delivery: str = "neutral") -> None:
        # CustomVoice ignores instruct on 0.6B and applies it on capable checkpoints.
        options = {} if delivery == "neutral" else {"instruct": f"Use a {delivery} delivery."}
        recordings, sample_rate = model.generate_custom_voice(
            text=text, speaker=voice.strip().lower(), language="English", non_streaming_mode=True, **options,
        )
        if len(recordings) != 1:
            raise ValueError("Qwen3-TTS did not return one complete recording for the passage.")
        write(target, recordings[0], sample_rate, subtype="PCM_16")

    return generate
