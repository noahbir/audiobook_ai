"""Load local Qwen3-TTS backends that generate one WAV per passage."""

from collections.abc import Callable
from pathlib import Path


def load_mlx_speech() -> Callable[[str, str, Path], None]:
    try:
        from mlx_audio.audio_io import write
        from mlx_audio.tts.utils import load_model
    except ImportError as exc:
        raise ValueError(
            "The MLX backend requires MLX Audio. Install it with "
            "python -m pip install -r requirements.txt."
        ) from exc

    model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit")

    def generate(text: str, voice: str, target: Path) -> None:
        results = list(model.generate_custom_voice(
            text, speaker=voice.strip().lower(), language="English", stream=False,
        ))
        if len(results) != 1:
            raise ValueError("Qwen3-TTS did not return one complete recording for the passage.")
        result = results[0]
        write(target, result.audio, result.sample_rate)

    return generate


def load_cuda_speech() -> Callable[[str, str, Path], None]:
    try:
        import torch
    except ImportError as exc:
        raise ValueError("The CUDA backend requires CUDA-enabled PyTorch. See the NVIDIA setup in README.md.") from exc

    if not torch.cuda.is_available():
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

    def generate(text: str, voice: str, target: Path) -> None:
        recordings, sample_rate = model.generate_custom_voice(
            text=text, speaker=voice.strip().lower(), language="English", non_streaming_mode=True,
        )
        if len(recordings) != 1:
            raise ValueError("Qwen3-TTS did not return one complete recording for the passage.")
        write(target, recordings[0], sample_rate, subtype="PCM_16")

    return generate
