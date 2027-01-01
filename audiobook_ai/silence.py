"""Find silence inside a Take that is too long to be a pause in speech."""

from array import array
from pathlib import Path
import wave

# Generated silence carries faint noise, so -50 dBFS can miss it. Ordinary pauses stay under 2.5 s.
QUIET = int(32767 * 10 ** (-35 / 20))  # -35 dBFS as a 16-bit sample.
MAX_SILENCE = 3.0


def _samples(audio: Path) -> tuple[array, int]:
    """Read integer PCM of any width as 16-bit samples, and the number of samples per second."""
    with wave.open(str(audio), "rb") as wav:
        if getattr(wav, "getformat", lambda: 1)() == 3:  # Python 3.15 also opens floating-point WAVs.
            raise wave.Error(f"{audio.name} needs integer PCM audio to check it for silence.")
        width, per_second = wav.getsampwidth(), wav.getframerate() * wav.getnchannels()
        data = wav.readframes(wav.getnframes())
    data = data[:len(data) - len(data) % width]
    if width != 2:
        # Keep the two most significant bytes. 8-bit WAVs are unsigned, so flip their top bit.
        top = bytearray(len(data) // width * 2)
        if width == 1:
            top[1::2] = data.translate(bytes(value ^ 0x80 for value in range(256)))
        else:
            top[::2], top[1::2] = data[width - 2::width], data[width - 1::width]
        data = bytes(top)
    return array("h", data), per_second


def longest_silence(audio: Path) -> float:
    """Return the longest stretch in seconds, at any position, in which every channel is quiet."""
    samples, per_second = _samples(audio)
    longest = start = 0
    while (probe := start + longest) < len(samples):
        # A longer stretch must reach the probe, so search backward from there for a loud sample.
        while probe >= start and -QUIET <= samples[probe] <= QUIET:
            probe -= 1
        if probe >= start:
            start = probe + 1
            continue
        end = start + longest + 1
        while end < len(samples) and -QUIET <= samples[end] <= QUIET:
            end += 1
        longest, start = end - start, end + 1
    return longest / per_second
