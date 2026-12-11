"""Derive and compare English words spoken by the narrator."""

import re
import unicodedata


SMALL_NUMBERS = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
)
TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
SCALES = (
    (10**12, "trillion"), (10**9, "billion"), (10**6, "million"),
    (1000, "thousand"), (100, "hundred"),
)
ABBREVIATIONS = {
    "dr": "doctor", "mr": "mister", "mrs": "missus", "ms": "miz", "prof": "professor",
}
ABBREVIATION = re.compile(r"\b(" + "|".join(ABBREVIATIONS) + r")\.(?!\w)", re.IGNORECASE)
NUMBER = re.compile(r"(?<!\w)([-−+]?)([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]+))?(?!\w)")
WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def _integer(value: int) -> str:
    if value < len(SMALL_NUMBERS):
        return SMALL_NUMBERS[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return TENS[tens] + (f"-{SMALL_NUMBERS[ones]}" if ones else "")
    for scale, name in SCALES:
        if value >= scale:
            count, remainder = divmod(value, scale)
            words = f"{_integer(count)} {name}"
            return f"{words} {_integer(remainder)}" if remainder else words
    raise AssertionError("Hundreds must match a scale")


def _number(match: re.Match[str]) -> str:
    sign, whole, fraction = match.groups()
    whole = whole.replace(",", "")
    if len(whole) > 15 or (whole.startswith("0") and len(whole) > 1):
        words = " ".join(SMALL_NUMBERS[int(digit)] for digit in whole)
    else:
        words = _integer(int(whole))
    if fraction is not None:
        words += " point " + " ".join(SMALL_NUMBERS[int(digit)] for digit in fraction)
    prefix = {"+": "plus ", "-": "minus ", "−": "minus "}.get(sign, "")
    return prefix + words


def expected_speech(text: str) -> str:
    def expand(match: re.Match[str]) -> str:
        words = ABBREVIATIONS[match[1].lower()]
        return words.capitalize() if match[1][0].isupper() else words

    return NUMBER.sub(_number, ABBREVIATION.sub(expand, text))


def spoken_words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    return WORD.findall(expected_speech(normalized))
