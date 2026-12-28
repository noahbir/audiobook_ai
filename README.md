# Audiobook AI

Turn selected chapters from an English EPUB into an MP3 for private listening. The CLI supports local Qwen3-TTS on an NVIDIA GPU, [local Higgs Audio V3](#local-higgs-audio-v3), and optional transcription.

## Open source and cross-platform goals

The goal of Audiobook AI is to make it easy for anyone to turn an EPUB into an audiobook on the computer they already own. Developing the project in the open lets people see how their books are processed, adapt the code to their needs, and share improvements.

The current setup targets NVIDIA GPUs on Linux or Windows through WSL 2. The long-term goal is to support Linux, Windows, and macOS natively, including on computers without a dedicated GPU. On each platform, you should be able to choose chapters, preview voices, and export an MP3 without uploading your book to a third-party service.

You can help by testing the setup on your computer, reporting where you get stuck, or contributing support for another speech engine. If you report a setup issue, include your operating system, CPU, and GPU if you have one.

## Set up on an NVIDIA PC

On Linux, install FFmpeg with `libmp3lame` and use an NVIDIA driver that detects your GPU in `nvidia-smi`. On Windows, run the Linux setup inside WSL 2 with the NVIDIA driver installed on the Windows host. [NVIDIA WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

Create a Python 3.12 environment with `uv`, then install the CUDA 12.8 PyTorch wheels and Qwen3-TTS. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/) · [Qwen3-TTS setup](https://github.com/QwenLM/Qwen3-TTS#environment-setup)

```sh
nvidia-smi
uv venv --python 3.12 --seed .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-cuda.txt
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

Try a conversion with the example EPUB. The first conversion downloads the Qwen3-TTS 0.6B CustomVoice checkpoint from Hugging Face. After the download, `HF_HUB_OFFLINE=1` makes Qwen3-TTS use the cached checkpoint. [Qwen3-TTS checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)

```sh
python -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice.mp3 \
  --chapters 1 --voice Ryan --skip-transcript-check
```

### Live dashboard

In a terminal, `convert` shows a live dashboard. It has the current stage, a large progress bar with ETA, the passage being generated, the last few finished passages, and CPU, RAM, GPU and VRAM usage. CPU and RAM need `psutil`, and GPU figures need `nvidia-smi`. Both are installed by `requirements-cuda.txt`. When the output is piped or `rich` is missing, the CLI prints one plain line per passage instead.

## Local Higgs Audio V3

For Higgs, use Python, FFmpeg and the Ollama setup below. You can skip the Qwen3-TTS installation. In a separate environment, follow the [SGLang-Omni Higgs cookbook](https://sgl-project.github.io/sglang-omni/cookbook/higgs_tts.html) for your hardware and obtain access to the [V3 weights](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b).

Prepare a local `voices` directory. For each cast name you plan to approve, put a reference recording you have permission to use and its exact UTF-8 transcript there, for example `ryan.wav` and `ryan.txt` for the narrator and `vivian.wav` and `vivian.txt` for Alice. Use lowercase names from the cast prompt. The names are labels for your own recordings. Choose distinct clips and override proposals for which you have no clip.

Start the server from the project directory with access to just the reference directory.

```sh
hf download bosonai/higgs-audio-v3-tts-4b
sgl-omni serve --model-path bosonai/higgs-audio-v3-tts-4b \
  --allowed-local-media-path "$PWD/voices" --host 127.0.0.1 --port 8000
```

In another terminal run the conversion from the same directory.

```sh
python3 -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice-higgs.mp3 \
  --chapters 1 --backend higgs --higgs-voices voices --skip-transcript-check
ffmpeg -v error -xerror -i alice-higgs.mp3 -f null -
```

The first time a voice is used, the CLI saves a voice profile next to its clip, such as `voices/ryan.json`. It records the reference clip's SHA-256 digest, its transcript, a fixed seed and the sampling settings: temperature 0.6, top-p 0.8 and top-k 30. Every passage and every later run sends the same profile, so a character keeps one sound throughout the book. If `ryan.wav` or `ryan.txt` changes afterward, conversion stops instead of mixing two versions of the voice. Delete `ryan.json` to keep the new clip. You can edit the seed or sampling values in the profile. Lower temperatures vary less but are more likely to skip or repeat words, which Transcript Checks catch. Recordings made before a profile changed keep their old sound, so use a fresh workspace to hear the change throughout.

Higgs always requires chapter analysis and cast approval, even with `--voice`. Each passage goes to the local server with one reference clip, its transcript and any delivery token. Use `--whisper-model models/ggml-base.en.bin` in place of `--skip-transcript-check` for the same checks as Qwen3-TTS.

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

Chapter titles, prose, and dialogue without a confident speaker assignment use the Narrator Voice. Each identified character uses the same approved preset across the selected chapters. Ambiguous dialogue requires Passage Review even when Whisper accepts the words or you use `--skip-transcript-check`. The CLI shows the reason, Source Text, and voice. With `ffplay` installed, enter `preview` to hear the book or `play` to hear the flagged Take. After playing the Take, enter `approve` to accept that recording. Final export waits for all required reviews, including fresh reviews of replacement Takes with unresolved speakers. Delivery cues mark passage boundaries and reach generators that accept a `delivery` keyword. The 0.6B Qwen3-TTS checkpoint relies on the spoken text for expression.

Ryan is the default Narrator Voice proposal. Use `--voice-cast --voice Aiden` to start with Aiden. For a single narrator with no Ollama requirement, pass `--voice Ryan` by itself.

For checked conversion, install `whisper-cli` and download an English model such as `ggml-base.en.bin`. [whisper.cpp setup instructions](https://github.com/ggml-org/whisper.cpp)

```sh
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --whisper-model models/ggml-base.en.bin
```

The chapter list uses linear XHTML spine entries, EPUB 3 chapter markup, and top-level EPUB 3 table-of-contents anchors. Each passage is synthesized as a WAV. With `--whisper-model`, each passage is transcribed independently. Word comparison ignores case and punctuation and expands common English titles and decimal numbers. A mismatch triggers one new Take of that passage by default. Set `--retries 0` to check only the first recording, or raise the limit to allow more attempts. A missing transcript blocks checked export.

## Change an approved voice

Repeat the original checked conversion command with `--recast`. Keep the original `--voice` argument if you used one. The prompts start with the saved Voice Cast. Press Enter for each role you want to keep, enter a new preset for each role you want to change, then approve the revised cast.

```sh
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --whisper-model models/ggml-base.en.bin --recast
```

Only passages assigned to a changed voice are recorded and checked again. Changing the narrator includes dialogue with unresolved speakers. Each replacement needs its own applicable Passage Review. If generation fails or a transcript is missing, the previous cast and recordings remain available. Run `--recast` again and choose the same voices to reuse replacements already checked before the interruption. The new cast takes effect once all affected passages have been checked. An explicit `replace_take` also keeps the original recording if no transcript is returned.

In Python, pass the revised `VoiceCast` to `conversion.change_voice_cast(cast, generate, transcribe)`. This updates existing Takes. For an interrupted conversion, call `conversion.render(generate, transcribe)` afterward to finish the remaining passages in the saved workspace.

## Resume a conversion

Repeat the same command to resume. For `book.mp3`, the CLI keeps the chapter analysis, Voice Cast, lossless WAVs, transcripts and review decisions in `book.mp3.work/`. Each completed Narration Passage is saved before the next begins. A cancelled review resumes with the remaining flags. Changing the Mastering settings reuses completed Takes without loading Qwen3-TTS.

The workspace records a SHA-256 digest for each WAV. Missing or altered recordings block approval and export. Resuming regenerates those passages with fresh checks and review decisions. Older workspaces without digests also need to regenerate their recordings.

Use `--workspace PATH` to choose a different directory or reuse the same recordings for another output filename. Keep the original chapter selection, source wording, initial voice options and backend. Use a fresh workspace if you change the reference recordings in your Higgs directory. Keep this directory private and use it from one conversion at a time. You can remove it when you no longer need to resume or remaster the book.

In Python, pass `resume=True` to `Conversion(...)` from the first session onward and use the same workspace and arguments each time. Set `backend` to a stable name for your speech generator. Approve a proposed cast if present, then call `render` to finish missing work. Supplying a transcriber also checks previously unchecked recordings. Without `resume=True`, each call to `render` starts fresh.

## Passage Review

Install `ffplay` for playback. When a mismatch persists, compare the displayed Source Text with the Whisper transcript. Type `play` to hear the selected Take or `preview` to hear all selected Takes in book order. Type `approve` after playing an acceptable Take. Type `quit` to cancel without publishing the final MP3.

In Python, `conversion.pending_reviews` exposes each flagged passage and its recording at `review.take.audio`. Use `conversion.preview(path)` to write a listening copy. Call `conversion.approve_take(review.take)` to accept that recording or `conversion.replace_take(review.take, generate, transcribe)` to generate and check a replacement. Approval applies only to the selected recording.

See the [Alice Transcript Check results](docs/alice-transcript-checks.md) for a live Whisper comparison.

## Mastering

Add `--pause-ms 250 --loudness-lufs -20` to a conversion to insert a quarter second of silence between passages and target -20 LUFS across the assembled audio. The pause can be 0–60000 milliseconds and the loudness target can be -70 to -5 LUFS. By default, export adds no silence and leaves loudness unchanged.

In Python, call `conversion.export(output, pause_ms=250, loudness_lufs=-20)` again with new settings on the rendered conversion. Each export reads the selected WAV Takes in Source Text order and reuses their Transcript Checks. Keep the workspace available until the last export.

## Tests

Run the workflow tests with Python and FFmpeg. The tests stub Ollama and CUDA speech synthesis and can run without a GPU.

```sh
python3 -m unittest discover -s tests -v
```
