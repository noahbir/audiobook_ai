# Audiobook AI

Turn selected chapters from an English EPUB into an MP3 for private listening. The CLI runs Qwen3-TTS locally through MLX Audio and supports optional transcription.

Use native Python 3.11 or newer and FFmpeg with `libmp3lame`. The CLI uses the 4-bit Qwen3-TTS 0.6B CustomVoice checkpoint. The first conversion downloads the model from Hugging Face. Once it’s cached, you can set `HF_HUB_OFFLINE=1` to run offline. [Checkpoint](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit)

## Set up on macOS

Use macOS 14 or newer with native arm64 Python. [MLX installation requirements](https://ml-explore.github.io/mlx/build/html/install.html)

```sh
brew install python@3.12 ffmpeg
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Set up on Asahi Linux

Install Python and FFmpeg through your distribution's package manager. The Python requirements install the MLX CPU backend on Linux, which requires glibc 2.35 or newer. [MLX Linux installation requirements](https://ml-explore.github.io/mlx/build/html/install.html#cpu-only-linux)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Convert an EPUB

List the chapters, select chapter numbers, and approve a preset narrator with `--voice`. Ryan and Aiden are the English-native presets. The MP3 follows the EPUB's reading order. [Qwen3-TTS speaker list](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice#supported-speakers)

```sh
python -m audiobook_ai chapters book.epub
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --voice Ryan --skip-transcript-check
```

For checked conversion, install `whisper-cli` and download an English model such as `ggml-base.en.bin`. [whisper.cpp setup instructions](https://github.com/ggml-org/whisper.cpp)

```sh
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --voice Ryan --whisper-model models/ggml-base.en.bin
```

The chapter list uses linear XHTML spine entries, EPUB 3 chapter markup, and top-level EPUB 3 table-of-contents anchors. Each passage is synthesized as a WAV. With `--whisper-model`, each passage is transcribed independently. Word comparison ignores case and punctuation and expands common English titles and decimal numbers. If a transcript is missing or the words differ, checked conversion reports the affected passage numbers and exits without publishing an MP3.

Run the workflow tests with Python and FFmpeg. The tests stub the TTS model and can run without Apple Silicon.

```sh
python3 -m unittest discover -s tests -v
```
