# Audiobook AI

Turn selected chapters from an English EPUB into an MP3 for private listening. The CLI uses local synthetic narration and supports optional transcription.

Requirements are Python 3.10 or newer, FFmpeg with `libmp3lame`, and eSpeak NG. Checked conversion also requires `whisper-cli` with an English model such as `ggml-base.en.bin`. See the [eSpeak NG manual](https://github.com/espeak-ng/espeak-ng/blob/master/src/espeak-ng.1.ronn) and [whisper.cpp setup instructions](https://github.com/ggml-org/whisper.cpp).

List the chapters and available voices before choosing what to narrate.

```sh
python3 -m audiobook_ai chapters book.epub
espeak-ng --voices=en
```

Choose chapter numbers from the list and approve an eSpeak NG voice with `--voice`. The MP3 follows the EPUB's reading order.

```sh
python3 -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --voice en-us --whisper-model models/ggml-base.en.bin
```

To synthesize and export without Whisper, use `--skip-transcript-check`.

```sh
python3 -m audiobook_ai convert book.epub book.mp3 \
  --chapters 1 3 --voice en-us --skip-transcript-check
```

The chapter list uses linear XHTML spine entries, EPUB 3 chapter markup, and top-level EPUB 3 table-of-contents anchors. Each passage is synthesized as a WAV. With `--whisper-model`, each passage is transcribed independently. Word comparison ignores case and punctuation and expands common English titles and decimal numbers. If a transcript is missing or the words differ, checked conversion reports the affected passage numbers and exits without publishing an MP3.

Run the workflow tests with Python and FFmpeg.

```sh
python3 -m unittest discover -s tests -v
```
