# Alice Transcript Checks

Whisper cleared **12 of 25** Narration Passages and flagged **13** on the first attempt. Passages 2, 3, 5, 6, 8, 14, 16, 17, 19, 22, 24 and 25 passed. Some flags involve spelling or word boundaries, such as “centre” versus “center” in passage 9 and “on to” versus “onto” in passage 12.

The earlier eSpeak NG run in issue #4 cleared 2 of 25.

## Recording and method

I used the repository's Qwen3-TTS recording, `alice-chapter-1-cuda.mp3` (SHA-256 `46be386b33d142aef97e0ba67ecd443a7b32afd4bc2e925ff5c0dc2fd589fff4`). This host lacked CUDA and the original lossless Takes, so I decoded the existing MP3 and reconstructed the passage boundaries. I matched the chapter's paragraph openings to a whole-file Whisper transcript, then cut at the midpoint of each nearby gap longer than 0.8 seconds below −42 dB. All 24 interior cuts were in silence.

I ran whisper.cpp 1.8.3 with `ggml-base.en.bin` in English independently on each clip. The conversion compared each transcript with Expected Speech using its normal word comparison. Retries were disabled because there was one recording per passage. A flag indicates a possible difference and can also reflect recognition errors. MP3 compression and reconstructed boundaries may affect the results.

## Reproduce with the bundled recording

Run from the repository root with FFmpeg and `whisper-cli` on PATH. Adjust the model path if needed.

```python
from pathlib import Path
import subprocess
import tempfile
import wave

from audiobook_ai import Conversion, read_chapters
from audiobook_ai.__main__ import WhisperTranscriber

cuts = iter([
    19.8591565, 38.715688, 59.6685315, 108.393156, 116.615625, 132.0184375,
    181.418125, 197.368969, 260.4492185, 308.592594, 392.514125, 435.3148435,
    451.0275935, 493.4026875, 546.232469, 576.1524375, 633.2021875, 655.197,
    660.70625, 702.063375, 735.2558125, 779.654969, 811.8393125, 841.4667815,
])
chapters = read_chapters(Path("example_data/alice-in-wonderland-chapter-1.epub"))
whisper = WhisperTranscriber(Path("models/ggml-base.en.bin"))
with tempfile.TemporaryDirectory(dir=".") as directory:
    workspace = Path(directory)
    wav = workspace / "alice.wav"
    subprocess.run(["ffmpeg", "-i", "alice-chapter-1-cuda.mp3",
                    "-ar", "16000", "-ac", "1", str(wav)], check=True)
    conversion = Conversion(chapters, [1], "ryan", workspace)
    with wave.open(str(wav), "rb") as chapter:
        def replay(text, voice, target):
            end = round(next(cuts, chapter.getnframes() / 16000) * 16000)
            with wave.open(str(target), "wb") as clip:
                clip.setparams(chapter.getparams())
                clip.writeframes(chapter.readframes(end - chapter.tell()))

        conversion.render(replay, whisper.transcribe, retries=0)
    print("Passed", [n for n, t in enumerate(conversion.takes, 1) if t.passed])
    print("Flagged", [r.number for r in conversion.pending_reviews])
```
