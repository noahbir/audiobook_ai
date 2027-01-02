# Audiobook AI

Turn an English EPUB into an MP3 audiobook on your own computer. Pick the chapters and a voice, and the speech is generated locally, without uploading your book to a third-party service.

- Use one narrator, or give each character their own voice.
- Stop at any time and resume where you left off.
- Optionally check the recordings against the book's text with Whisper.

You need an NVIDIA GPU on Linux, or on Windows through WSL 2.

## Preview

[Listen to a 40-second sample](https://github.com/noahbir/audiobook_ai/raw/master/example_data/alice-higgs-preview.mp3) (MP3): the opening of *Alice's Adventures in Wonderland*, AI-generated with Higgs Audio V3 and a cloned narrator voice.

## Set up on an NVIDIA PC

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), FFmpeg with `libmp3lame`, and an NVIDIA driver. On Windows, install the driver on Windows and do everything else inside [WSL 2](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
2. Check that `nvidia-smi` lists your GPU.
3. From the project folder, install the Python packages:

```sh
uv venv --python 3.12 --seed .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-cuda.txt
```

## Set up with an AI assistant

Instead of following the steps above, you can paste this prompt into an AI coding assistant that can run commands on your PC, such as Claude Code:

```text
Set up https://github.com/noahbir/audiobook_ai on this PC. Clone it if it is not
already here, then follow "Set up on an NVIDIA PC" in README.md exactly.

- Needs an NVIDIA GPU on Linux or Windows with WSL 2. On Windows, run everything
  except the NVIDIA driver install inside WSL. If `nvidia-smi` fails, stop and tell me why.
- Install only what is missing: uv, FFmpeg with libmp3lame, and the Python packages
  in `.venv-cuda`. Keep the pinned versions.
- Ask me before using sudo or changing GPU drivers.
- Skip Ollama, whisper.cpp, Higgs and Drama 3 unless I ask for them.
- Check that `torch.cuda.is_available()` is True, then convert the Alice example
  from README.md. This downloads the Qwen3-TTS model.

When it works, tell me how to open the start menu.
```

## Make an audiobook

Open the start menu and choose a book, chapters, a speech engine and a narrator:

```sh
python -m audiobook_ai
```

For your first run, choose **Qwen3-TTS**. It has built-in voices and downloads its model the first time. The other engines need their own setup.

Or use the command line. This converts the included example:

```sh
python -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice.mp3 \
  --chapters 1 --voice Ryan --skip-transcript-check
```

For your own book, run `python -m audiobook_ai chapters book.epub` to see the chapter numbers.

To resume an interrupted conversion, run the same command again. Progress is kept in a folder next to the MP3, such as `alice.mp3.work/`, which you can delete when you are finished.

## Speech engines

| Engine | Voices | Setup |
| --- | --- | --- |
| Qwen3-TTS (default) | Built-in | The steps above |
| Higgs Audio V3 | Your own reference recordings | [Higgs guide](docs/speech-engines.md#local-higgs-audio-v3) |
| Fish Audio Drama 3 | Your own reference recordings | [Drama 3 guide](docs/speech-engines.md#fish-audio-drama-3) |

## Options

| To | Do this |
| --- | --- |
| Give each character a voice | Install [Ollama](https://ollama.com/download), run `ollama pull qwen3.5:9b-q4_K_M`, then leave out `--voice` |
| Check the recordings for mistakes | Install [whisper.cpp](https://github.com/ggml-org/whisper.cpp), then replace `--skip-transcript-check` with `--whisper-model PATH` |
| Change voices in a checked conversion | Repeat the command with `--recast` |
| Add pauses between passages | `--pause-ms 250` |
| Set the loudness | `--loudness-lufs -20` |

The [usage guide](docs/usage.md) explains each of these. You can also use the [Python API](docs/python-api.md).

## Contributing

The long-term goal is native support for Linux, Windows and macOS, including computers without a dedicated GPU. You can help by testing the setup, reporting where you get stuck, or adding a speech engine. In setup reports, include your operating system, CPU and GPU.

The tests need Python and FFmpeg, but no GPU:

```sh
python3 -m unittest discover -s tests -v
```
