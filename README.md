# Audiobook AI

Turn selected chapters from an English EPUB into an MP3 for private listening. The CLI runs Qwen3-TTS locally and supports optional transcription.

Install FFmpeg with `libmp3lame`. The first conversion with each backend downloads its Qwen3-TTS 0.6B CustomVoice checkpoint from Hugging Face. Once it’s cached, you can set `HF_HUB_OFFLINE=1` to run offline. [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit) · [CUDA checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)

## Set up on Apple Silicon

Use macOS 14 or newer with native arm64 Python 3.11 or newer. Select `--backend mlx` (the default). [MLX installation requirements](https://ml-explore.github.io/mlx/build/html/install.html)

```sh
brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Set up on an NVIDIA PC

On Linux, install FFmpeg and use an NVIDIA driver that detects your GPU in `nvidia-smi`. On Windows, you can use the same Linux commands in WSL 2 with the NVIDIA Windows driver. [NVIDIA WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

Create a Python 3.12 environment with `uv`, then install the CUDA 12.8 PyTorch wheels and Qwen3-TTS. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/) · [Qwen3-TTS setup](https://github.com/QwenLM/Qwen3-TTS#environment-setup)

```sh
nvidia-smi
uv venv --python 3.12 --seed .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-cuda.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Try a conversion with the example EPUB. Use `--backend cuda` on the PC and `--backend mlx` on Apple Silicon.

```sh
python -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice.mp3 \
  --chapters 1 --voice Ryan --backend cuda --skip-transcript-check
```

## Set up on Asahi Linux

Install Python and FFmpeg through your distribution's package manager. The Python requirements install the MLX CPU backend on Linux, which requires glibc 2.35 or newer. [MLX Linux installation requirements](https://ml-explore.github.io/mlx/build/html/install.html#cpu-only-linux)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Convert an EPUB

Install and start [Ollama](https://ollama.com/download) for Voice Cast planning. With Ollama listening locally on port 11434, pull the [Qwen3.5 9B Q4_K_M model](https://ollama.com/library/qwen3.5:9b-q4_K_M).

```sh
ollama pull qwen3.5:9b-q4_K_M
```

List the chapters and select the chapter numbers to convert. Qwen3.5 analyzes those chapters in EPUB reading order and proposes a Voice Cast. At the prompts, press Enter to keep each proposed voice or enter a different preset. Enter `yes` at the final prompt to approve the cast and start audio generation. Qwen3.5 is asked to unload after the last analysis batch, before Qwen3-TTS loads. [Qwen3-TTS speaker list](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice#supported-speakers)

```sh
python -m audiobook_ai chapters book.epub
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --skip-transcript-check
```

Chapter titles, prose, and dialogue without a confident speaker assignment use the Narrator Voice. Each identified character uses the same approved preset across the selected chapters. Delivery cues mark passage boundaries. Audible delivery depends on the 0.6B TTS checkpoint and the spoken text.

Ryan is the default Narrator Voice proposal. Use `--voice-cast --voice Aiden` to start with Aiden. For a single narrator with no Ollama requirement, pass `--voice Ryan` by itself.

For checked conversion, install `whisper-cli` and download an English model such as `ggml-base.en.bin`. [whisper.cpp setup instructions](https://github.com/ggml-org/whisper.cpp)

```sh
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --whisper-model models/ggml-base.en.bin
```

The chapter list uses linear XHTML spine entries, EPUB 3 chapter markup, and top-level EPUB 3 table-of-contents anchors. Each passage is synthesized as a WAV. With `--whisper-model`, each passage is transcribed independently. Word comparison ignores case and punctuation and expands common English titles and decimal numbers. If a transcript is missing or the words differ, checked conversion reports the affected passage numbers and exits without publishing an MP3.

Run the workflow tests with Python and FFmpeg. The tests stub Ollama and the TTS backends and can run without a GPU.

```sh
python3 -m unittest discover -s tests -v
```
