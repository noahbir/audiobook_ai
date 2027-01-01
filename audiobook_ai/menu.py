"""Start menu: pick a book, chapters, speech engine and narrator, then hand the choices to the CLI."""

from __future__ import annotations

from collections.abc import Collection, Sequence
import curses
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
import locale
from pathlib import Path
import re
import shutil
import socket

from .casting import PRESET_VOICES
from .drama import DramaSpeech
from .epub import Chapter, read_chapters
from .higgs import HiggsSpeech, reference_voices


ENGINES = {"higgs": "Higgs Audio V3", "drama3": "Fish Audio Drama 3", "cuda": "Qwen3-TTS"}
# Engines that speak with the user's own clips through a local server.
CLONING = {"higgs": HiggsSpeech, "drama3": DramaSpeech}
ENTER = {"\n", "\r", curses.KEY_ENTER}
BACK = {"\x1b", "q"}


# ── choices ────────────────────────────────────────────────────────────────
def find_books(root: Path) -> list[Path]:
    """List EPUBs in the project folder and its immediate, visible subfolders."""
    folders = [root, *(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))]
    books = [
        path for folder in folders for path in folder.iterdir()
        if path.suffix.lower() == ".epub" and path.is_file()
    ]
    return sorted(books, key=lambda path: path.name.casefold())


def parse_chapters(text: str, available: Collection[int]) -> set[int]:
    """Read a selection such as "1, 5-12"."""
    selected: set[int] = set()
    for part in re.split(r"[,\s]+", re.sub(r"\s*[-–]\s*", "-", text.strip())):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if match is None:
            raise ValueError("Enter chapter numbers such as 1, 5-12.")
        first, last = int(match[1]), int(match[2] or match[1])
        matched = {number for number in available if first <= number <= last}
        if not matched or first not in available or last not in available:
            raise ValueError(f"Chapters {part} are not all in this book.")
        selected |= matched
    return selected


def format_chapters(numbers: Collection[int]) -> str:
    runs: list[list[int]] = []
    for number in sorted(numbers):
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in runs)


def source_id(source: Path) -> str:
    """Identify an EPUB by its absolute path, so relative and absolute spellings agree."""
    return sha256(str(source.expanduser().resolve()).encode()).hexdigest()[:8]


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


def engine_status(engine: str) -> str:
    if engine in CLONING:
        return "server running" if _listening(CLONING[engine].port) else "server not running"
    return "installed" if find_spec("qwen_tts") and find_spec("torch") else "not installed in this Python"


@dataclass
class Settings:
    source: Path
    chapters: set[int]
    engine: str = "higgs"
    characters: bool = False
    narrator: str = "ryan"
    whisper_model: Path | None = None
    voices: Path = Path("voices")
    folder: Path = Path()
    custom_output: Path | None = None

    @property
    def narrators(self) -> list[str]:
        return reference_voices(self.voices) if self.engine in CLONING else list(PRESET_VOICES)

    @property
    def output(self) -> Path:
        """Name each combination separately so its saved workspace can be resumed.

        The short source identifier keeps books with the same title apart.
        """
        if self.custom_output is not None:
            return self.custom_output
        title = re.split(r" -- | \(", self.source.stem)[0]
        parts = [
            title, source_id(self.source), "ch" + format_chapters(self.chapters),
            "qwen" if self.engine == "cuda" else self.engine, self.narrator, "cast" if self.characters else "",
        ]
        name = re.sub(r"[^\w]+", "-", " ".join(parts).lower()).strip("-")
        if len(name) > 120:  # Many separate chapters can make a very long name.
            digest = sha256(name.encode()).hexdigest()[:8]
            name = f"{name[:100].strip('-')}-{digest}"
        return self.folder / f"{name}.mp3"

    @property
    def resumes(self) -> bool:
        return (Path(f"{self.output}.work") / "conversion.json").is_file()

    def argv(self) -> list[str]:
        args = ["convert", str(self.source), str(self.output), "--chapters", *map(str, sorted(self.chapters))]
        args += ["--backend", self.engine, "--voice", self.narrator]
        if self.characters:
            args.append("--voice-cast")
        if self.engine in CLONING:
            args += ["--voices", str(self.voices)]
        if self.whisper_model is None:
            return [*args, "--skip-transcript-check"]
        return [*args, "--whisper-model", str(self.whisper_model)]

    def problems(self) -> list[str]:
        """Describe anything that would stop the conversion partway."""
        found = []
        if self.engine in CLONING:
            server = CLONING[self.engine]
            if self.narrator not in self.narrators:
                found.append(f"{self.voices}/ has no {self.narrator}.wav with a matching {self.narrator}.txt.")
            if not _listening(server.port):
                found.append(
                    f"The {server.label} server is not running on port {server.port}. "
                    "It must be up before narration starts."
                )
        elif engine_status("cuda") != "installed":
            found.append("Qwen3-TTS is not installed in this Python. See the NVIDIA setup in README.md.")
        if self.characters and not self.resumes and not _listening(11434):
            found.append("Ollama is not running on port 11434. It is needed to plan the character voices.")
        if self.whisper_model is not None and shutil.which("whisper-cli") is None:
            found.append("whisper-cli is not on your PATH. It is needed for the speech check.")
        if shutil.which("ffmpeg") is None:
            found.append("ffmpeg is not on your PATH. It is needed to write the MP3.")
        return found


# ── screens ────────────────────────────────────────────────────────────────
Item = tuple[str, str]


class Menu:
    def __init__(self, screen: curses.window, root: Path) -> None:
        self.screen, self.root = screen, root
        self.accent = curses.A_BOLD
        self.warning = curses.A_BOLD
        if curses.has_colors():
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_YELLOW, -1)
            self.accent |= curses.color_pair(1)
            self.warning = curses.color_pair(2)
        self._cursor(0)

    @staticmethod
    def _cursor(visibility: int) -> None:
        try:
            curses.curs_set(visibility)
        except curses.error:
            pass

    def _put(self, y: int, x: int, text: str, style: int = 0) -> None:
        height, width = self.screen.getmaxyx()
        if 0 <= y < height and x < width - 1:
            try:
                self.screen.addnstr(y, x, text, width - x - 1, style)
            except curses.error:  # The window can shrink between measuring and drawing.
                pass

    def _frame(self, title: str, hint: str) -> None:
        self.screen.erase()
        self._put(0, 2, "Audiobook AI", self.accent)
        self._put(0, 16, title, curses.A_BOLD)
        self._put(self.screen.getmaxyx()[0] - 1, 2, hint, curses.A_DIM)

    def choose(
        self, title: str, items: Sequence[Item], index: int = 0, *, marked: set[int] | None = None,
        hint: str = "↑↓ move · Enter select · Esc back", notes: Sequence[str] = (), keys: str = "",
    ) -> tuple[int, str] | None:
        """Return the row and the key that ended the choice, or None for back.

        With marked, Space and a edit that set of rows in place.
        """
        index = min(index, len(items) - 1)
        top = 0
        column = min(max(len(label) for label, _ in items) + 3, 48)
        while True:
            self._frame(title, hint)
            height, width = self.screen.getmaxyx()
            rows = max(height - 4 - (len(notes) + 1 if notes else 0), 1)
            top = max(min(top, index), index - rows + 1)
            for y, row in enumerate(range(top, min(top + rows, len(items))), 2):
                label, detail = items[row]
                style = self.accent if row == index else 0
                box = "" if marked is None else ("[x] " if row in marked else "[ ] ")
                if detail and len(label) > column - 3:
                    label = label[:column - 4] + "…"
                self._put(y, 2, ("› " if row == index else "  ") + box + label, style)
                x = 4 + len(box) + column
                if detail and x < width:
                    self._put(y, x - 2, "  " + detail, style if row == index else curses.A_DIM)
            for y, note in enumerate(notes, height - 1 - len(notes) - 1):
                self._put(y, 2, note, self.warning)
            self.screen.refresh()
            key = self.screen.get_wch()
            if key in (curses.KEY_UP, "k"):
                index = (index - 1) % len(items)
            elif key in (curses.KEY_DOWN, "j"):
                index = (index + 1) % len(items)
            elif key == curses.KEY_PPAGE:
                index = max(index - rows, 0)
            elif key == curses.KEY_NPAGE:
                index = min(index + rows, len(items) - 1)
            elif key == curses.KEY_HOME:
                index = 0
            elif key == curses.KEY_END:
                index = len(items) - 1
            elif key in ENTER:
                return index, "enter"
            elif key in BACK:
                return None
            elif marked is not None and key == " ":
                marked ^= {index}
                index = min(index + 1, len(items) - 1)
            elif marked is not None and key == "a":
                everything = set(range(len(items)))
                if marked == everything:
                    marked.clear()
                else:
                    marked |= everything
            elif isinstance(key, str) and key in keys:
                return index, key

    def ask(self, title: str, label: str, value: str = "", note: str = "") -> str | None:
        self._cursor(1)
        try:
            while True:
                self._frame(title, "Enter confirm · Esc cancel")
                self._put(2, 2, label)
                visible = value[-max(self.screen.getmaxyx()[1] - 8, 1):]
                self._put(6, 2, note, self.warning)
                self._put(4, 2, "› " + visible, self.accent)
                self.screen.refresh()
                key = self.screen.get_wch()
                if key in ENTER:
                    return value.strip()
                if key == "\x1b":
                    return None
                if key in (curses.KEY_BACKSPACE, "\x7f", "\b"):
                    value = value[:-1]
                elif key == "\x15":  # Ctrl+U
                    value = ""
                elif isinstance(key, str) and key.isprintable():
                    value += key
        finally:
            self._cursor(0)

    def book(self) -> tuple[Path, tuple[Chapter, ...]] | None:
        books = find_books(self.root)
        items = [(path.stem, str(path.parent)) for path in books] + [("Enter a path…", "")]
        index, notes = 0, []
        while (choice := self.choose("Choose a book", items, index, notes=notes)) is not None:
            index = choice[0]
            if index < len(books):
                path = books[index]
            else:
                entered = self.ask("Choose a book", "Path to an EPUB file:")
                if not entered:
                    continue
                path = Path(entered.strip("'\"")).expanduser()
            try:
                return path, read_chapters(path)
            except (OSError, ValueError) as exc:
                notes = [str(exc)]
        return None

    def chapters(self, chapters: Sequence[Chapter], selected: Collection[int]) -> set[int] | None:
        numbers = [chapter.number for chapter in chapters]
        words = [sum(len(block.split()) for block in chapter.blocks) for chapter in chapters]
        items = [
            (f"{chapter.number:>3}  {chapter.title}", f"{count:,} words")
            for chapter, count in zip(chapters, words)
        ]
        marked = {row for row, number in enumerate(numbers) if number in selected}
        index = min(marked, default=0)
        while True:
            choice = self.choose(
                "Choose chapters", items, index, marked=marked, keys="r",
                hint="Space mark · a all/none · r type a range · Enter continue · Esc back",
            )
            if choice is None:
                return None
            index, key = choice
            if key == "enter":
                return {numbers[row] for row in marked or {index}}
            value, note = "", ""
            while value is not None:
                value = self.ask("Choose chapters", "Chapters to include, such as 1, 5-12:", value, note)
                if not value:
                    break
                try:
                    picked = parse_chapters(value, numbers)
                except ValueError as exc:
                    note = str(exc)
                    continue
                marked = {row for row, number in enumerate(numbers) if number in picked}
                index = min(marked)
                break

    def engine(self, current: str) -> str | None:
        engines = list(ENGINES)
        choice = self.choose(
            "Choose a speech engine", [(ENGINES[engine], engine_status(engine)) for engine in engines],
            engines.index(current),
        )
        return None if choice is None else engines[choice[0]]

    def narrator(self, settings: Settings) -> str | None:
        """Choose the voice that reads everything not given to a character."""
        names = settings.narrators
        # Cloning engines speak with the user's own clips, so the Qwen descriptions do not apply.
        items = [(name, PRESET_VOICES[name] if settings.engine == "cuda" else f"{name}.wav") for name in names]
        current = names.index(settings.narrator) if settings.narrator in names else 0
        picked = self.pick("Choose the narrator", items, current)
        return None if picked is None else names[picked]

    def pick(self, title: str, items: Sequence[Item], index: int) -> int | None:
        choice = self.choose(title, items, index)
        return None if choice is None else choice[0]

    def run(self) -> Settings | None:
        """Walk through book, chapters, engine and narrator, then show every setting for review."""
        settings: Settings | None = None
        while settings is None:
            if (book := self.book()) is None:
                return None
            source, chapters = book
            selected = {chapters[0].number} if len(chapters) == 1 else set()
            while settings is None:
                if len(chapters) > 1:
                    if (picked := self.chapters(chapters, selected)) is None:
                        break
                    selected = picked
                engine = "higgs"
                while settings is None and (picked_engine := self.engine(engine)) is not None:
                    engine = picked_engine
                    draft = self._defaults(source, selected, engine)
                    if draft.narrators:
                        if (narrator := self.narrator(draft)) is None:
                            continue
                        draft.narrator = narrator
                    settings = draft
                if settings is None and len(chapters) == 1:
                    break
        return self._review(settings, chapters)

    def _whisper_models(self) -> list[Path]:
        folder = self.root / "models"
        return sorted(folder.glob("ggml-*.bin")) if folder.is_dir() else []

    def _defaults(self, source: Path, selected: set[int], engine: str) -> Settings:
        books = self.root / "books"
        models = self._whisper_models()
        settings = Settings(
            source, selected, engine, voices=self.root / "voices", folder=books if books.is_dir() else self.root,
            whisper_model=models[0] if models and shutil.which("whisper-cli") else None,
        )
        if "narrator" in settings.narrators:
            settings.narrator = "narrator"
        self._fix_narrator(settings)
        return settings

    @staticmethod
    def _fix_narrator(settings: Settings) -> None:
        if settings.narrators and settings.narrator not in settings.narrators:
            settings.narrator = settings.narrators[0]

    def _review(self, settings: Settings, chapters: tuple[Chapter, ...]) -> Settings | None:
        index, confirming = 7, False
        while True:
            problems = settings.problems()
            words = sum(len(block.split()) for c in chapters if c.number in settings.chapters for block in c.blocks)
            state = "resumes saved progress" if settings.resumes else "replaces the existing file" \
                if settings.output.exists() else ""
            items = [
                ("Book", settings.source.stem),
                ("Chapters", f"{format_chapters(settings.chapters)}  ({words:,} words)"),
                ("Engine", f"{ENGINES[settings.engine]}  ({engine_status(settings.engine)})"),
                ("Narrator", f"{settings.narrator}  ({PRESET_VOICES[settings.narrator]})"
                 if settings.engine == "cuda" else settings.narrator),
                ("Character voices", ("[x]" if settings.characters else "[ ]") + "  a separate voice for each character"),
                ("Speech check", settings.whisper_model.name if settings.whisper_model else "Off"),
                ("Output", str(settings.output) + (f"  ({state})" if state else "")),
                ("Start anyway" if confirming and problems else "Resume" if settings.resumes else "Start", ""),
            ]
            notes = [f"! {problem}" for problem in problems]
            if confirming and problems:
                notes.append("Press Enter again to start anyway.")
            choice = self.choose(
                "Ready to convert", items, index, notes=notes, keys=" ",
                hint="↑↓ move · Enter change or start · Space tick · Esc quit",
            )
            if choice is None:
                return None
            index, key = choice
            if key == " " and index != 4:
                continue
            if index == 7:
                if not problems or confirming:
                    return settings
                confirming = True
                continue
            confirming = False
            if index == 0:
                if (book := self.book()) is not None:
                    source, new_chapters = book
                    selected = {new_chapters[0].number} if len(new_chapters) == 1 \
                        else self.chapters(new_chapters, set())
                    if selected:
                        settings.source, settings.chapters, chapters = source, selected, new_chapters
                        settings.custom_output = None
            elif index == 1:
                settings.chapters = self.chapters(chapters, settings.chapters) or settings.chapters
            elif index == 2:
                settings.engine = self.engine(settings.engine) or settings.engine
                self._fix_narrator(settings)
            elif index == 3 and settings.narrators:
                settings.narrator = self.narrator(settings) or settings.narrator
            elif index == 4:
                settings.characters = not settings.characters
            elif index == 5:
                models = [None, *self._whisper_models()]
                items = [("Off", "export without checking the spoken words")] + [
                    (model.name, "re-records passages that Whisper hears wrong") for model in models if model
                ]
                current = models.index(settings.whisper_model)
                if (picked := self.pick("Check speech with Whisper", items, current)) is not None:
                    settings.whisper_model = models[picked]
            elif index == 6:
                entered = self.ask("Output file", "Save the MP3 as (empty for the automatic name):", str(settings.output))
                if entered is not None and entered != str(settings.output):
                    path = Path(entered).expanduser() if entered else None
                    if path is not None and path.suffix.lower() != ".mp3":
                        path = path.with_name(path.name + ".mp3")
                    settings.custom_output = path


def start_menu(root: Path = Path()) -> list[str] | None:
    """Show the menu and return CLI arguments, or None if the user quits."""
    locale.setlocale(locale.LC_ALL, "")
    curses.set_escdelay(25)
    try:
        settings = curses.wrapper(lambda screen: Menu(screen, root).run())
    except KeyboardInterrupt:
        return None
    return None if settings is None else settings.argv()
