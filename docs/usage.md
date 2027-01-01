# Usage guide

The details behind the commands in the [README](../README.md). For Higgs and Drama 3, see [Voice-cloning engines](speech-engines.md). To script conversions, see [Python API](python-api.md).

## Start menu

Run the CLI with no arguments in a terminal to open the start menu.

```sh
python3 -m audiobook_ai
```

With the local Drama 3 setup in `.runtime`, `./start.sh` also starts Ollama, then stops it when you leave. Use `DRAMA3=1 ./start.sh` to start the Drama 3 server too.

Pick a book, its chapters, a speech engine (Higgs Audio V3, Fish Audio Drama 3 or Qwen3-TTS) and a narrator, then review the settings and choose Start. The book list shows EPUBs in the current folder and its immediate subfolders, and you can also type a path. In the chapter list, press Space to mark a chapter, `a` for all, or `r` to type a range such as `5-12`. The last screen warns you if something the conversion needs is missing, such as the Higgs server or Ollama. The menu does not start servers. The narrator reads the whole book unless you tick **Character voices** on that screen, which plans a Voice Cast with Ollama and asks you to choose a voice for each character.

The output name includes the chapters, engine and narrator, so making the same choices again resumes that conversion. The menu also prints the equivalent `convert` command.

## Live dashboard

In a terminal, `convert` shows a live dashboard. It has the current stage, a large progress bar with ETA, the passage being generated, the last few finished passages, and CPU, RAM, GPU and VRAM usage. CPU and RAM need `psutil`, and GPU figures need `nvidia-smi`. Both are installed by `requirements-cuda.txt`. When the output is piped or `rich` is missing, the CLI prints one plain line per passage instead.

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

Speech engines sometimes fill the end of a Take with up to a minute of silence, which Whisper cannot report because silence has no words. Every Take is therefore also checked for silence, including with `--skip-transcript-check`. More than 3 seconds of continuous audio below -35 dBFS, anywhere in the Take, triggers a new Take within the same `--retries` limit. Normal pauses are shorter than that. Silence added by `--pause-ms` is not checked, because it is added later during Mastering. The limit was measured with one Higgs narrator, so a very quiet voice could be flagged by mistake.

## Work offline

The first Qwen3-TTS conversion downloads the [0.6B CustomVoice checkpoint](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) from Hugging Face. After that, set `HF_HUB_OFFLINE=1` to use only the cached copy.

## Change an approved voice

Repeat the original checked conversion command with `--recast`. Keep the original `--voice` argument if you used one. The prompts start with the saved Voice Cast. Press Enter for each role you want to keep, enter a new preset for each role you want to change, then approve the revised cast.

```sh
python -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --whisper-model models/ggml-base.en.bin --recast
```

Only passages assigned to a changed voice are recorded and checked again. Changing the narrator includes dialogue with unresolved speakers. Each replacement needs its own applicable Passage Review. If generation fails or a transcript is missing, the previous cast and recordings remain available. Run `--recast` again and choose the same voices to reuse replacements already checked before the interruption. The new cast takes effect once all affected passages have been checked. An explicit `replace_take` also keeps the original recording if no transcript is returned.

## Resume a conversion

Repeat the same command to resume. For `book.mp3`, the CLI keeps the chapter analysis, Voice Cast, lossless WAVs, transcripts and review decisions in `book.mp3.work/`. Each completed Narration Passage is saved before the next begins. A cancelled review resumes with the remaining flags. Changing the Mastering settings reuses completed Takes without loading Qwen3-TTS.

The workspace records a SHA-256 digest for each WAV. Missing or altered recordings block approval and export. Resuming regenerates those passages with fresh checks and review decisions. Older workspaces without digests also need to regenerate their recordings.

Workspaces made before the silence check are checked the next time you resume, which takes a few milliseconds per Take. Only Takes with a long silence are recorded again, and the old recording is kept until its replacement is saved. Takes you have already approved are kept. With `--retries 0`, affected Takes go straight to Passage Review. To repair a finished book, repeat its original command, which also replaces the MP3.

Use `--workspace PATH` to choose a different directory or reuse the same recordings for another output filename. Keep the original chapter selection, source wording, initial voice options and backend. Use a fresh workspace if you change the reference recordings in your voices directory. Keep this directory private and use it from one conversion at a time. You can remove it when you no longer need to resume or remaster the book.

## Passage Review

Install `ffplay` for playback. Each flagged passage shows its reason: `Possible speech error`, `Long silence` with its length, or `Unresolved speaker`. When a mismatch persists, compare the displayed Source Text with the Whisper transcript. Type `play` to hear the selected Take or `preview` to hear all selected Takes in book order. Type `approve` after playing an acceptable Take. Type `retry` to record a new Take, which goes through the same checks. Resuming does not record a flagged Take again by itself. Type `quit` to cancel without publishing the final MP3.

See the [Alice Transcript Check results](alice-transcript-checks.md) for a live Whisper comparison.

## Mastering

Add `--pause-ms 250 --loudness-lufs -20` to a conversion to insert a quarter second of silence between passages and target -20 LUFS across the assembled audio. The pause can be 0–60000 milliseconds and the loudness target can be -70 to -5 LUFS. By default, export adds no silence and leaves loudness unchanged.
