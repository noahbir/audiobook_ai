import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from audiobook_ai import menu
from audiobook_ai.__main__ import WhisperTranscriber, main, speech_backend
from audiobook_ai.epub import Chapter
from audiobook_ai.higgs import character_presets
from audiobook_ai.menu import Menu, Settings, find_books, format_chapters, parse_chapters, source_id


class MenuTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_chapter_ranges_round_trip(self) -> None:
        self.assertEqual(parse_chapters("1, 3 - 5 7", range(1, 9)), {1, 3, 4, 5, 7})
        self.assertEqual(format_chapters({7, 1, 3, 4, 5}), "1, 3-5, 7")
        for text in ("", "x", "5-3", "1-99", "0"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_chapters(text, range(1, 9))

    def test_books_come_from_visible_folders(self) -> None:
        for name in ("b.epub", "books/A.EPUB", ".hidden/c.epub", "books/a.mp3"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        self.assertEqual([path.name for path in find_books(self.root)], ["A.EPUB", "b.epub"])

    def test_choices_become_cli_arguments(self) -> None:
        higgs = Settings(Path("My Book (Saga 1) -- Author.epub"), {2, 1}, folder=Path("books"))
        book, b = source_id(Path("My Book (Saga 1) -- Author.epub")), source_id(Path("b.epub"))
        self.assertEqual(higgs.argv(), [
            "convert", "My Book (Saga 1) -- Author.epub", f"books/my-book-{book}-ch1-2-higgs-ryan.mp3",
            "--chapters", "1", "2", "--backend", "higgs", "--voice", "ryan",
            "--voices", "voices", "--skip-transcript-check",
        ])
        drama = Settings(Path("b.epub"), {1}, "drama3").argv()
        self.assertEqual(drama[2], f"b-{b}-ch1-drama3-ryan.mp3")
        self.assertEqual(drama[drama.index("--backend") + 1], "drama3")
        self.assertIn("--voices", drama)
        qwen = Settings(Path("b.epub"), {1}, "cuda", whisper_model=Path("m.bin"))
        self.assertEqual(qwen.argv(), [
            "convert", "b.epub", f"b-{b}-ch1-qwen-ryan.mp3", "--chapters", "1", "--backend", "cuda",
            "--voice", "ryan", "--whisper-model", "m.bin",
        ])

    def test_long_selections_get_short_distinct_names(self) -> None:
        odd = Settings(Path("b.epub"), set(range(1, 200, 2))).output.name
        even = Settings(Path("b.epub"), set(range(2, 200, 2))).output.name
        self.assertLess(len(odd), 130)
        self.assertNotEqual(odd, even)

    def test_different_sources_get_different_outputs_and_workspaces(self) -> None:
        sources = [
            self.root / "first/Book.epub", self.root / "second/Book.epub",
            self.root / "Book -- edition A.epub", self.root / "Book -- edition B.epub",
        ]
        outputs = [Settings(source, {1}, "cuda", folder=self.root).output for source in sources]
        self.assertEqual(len(set(outputs)), len(sources))
        self.assertEqual(len({Path(f"{output}.work") for output in outputs}), len(sources))
        for output in outputs:
            self.assertRegex(output.name, r"^book-[0-9a-f]{8}-ch1-qwen-ryan\.mp3$")
        workspace = Path(f"{outputs[0]}.work")
        workspace.mkdir()
        (workspace / "conversion.json").write_text("{}")
        self.assertTrue(Settings(sources[0], {1}, "cuda", folder=self.root).resumes)
        for other in sources[1:]:
            self.assertFalse(Settings(other, {1}, "cuda", folder=self.root).resumes)

    def test_the_same_source_and_options_keep_their_output(self) -> None:
        (self.root / "books").mkdir()
        absolute = self.root / "books" / "Book.epub"
        first = Settings(absolute, {1, 2}, "drama3", characters=True, folder=self.root).output
        self.assertEqual(Settings(absolute, {2, 1}, "drama3", characters=True, folder=self.root).output, first)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        for spelling in ("books/Book.epub", "./books/../books/Book.epub"):
            with self.subTest(spelling=spelling):
                relative = Settings(Path(spelling), {1, 2}, "drama3", characters=True, folder=self.root)
                self.assertEqual(relative.output, first)
        self.assertNotEqual(Settings(absolute, {1, 2}, "drama3", folder=self.root).output, first)

    def test_custom_outputs_are_kept_as_given(self) -> None:
        old = self.root / "book-ch1-qwen-ryan.mp3"
        settings = Settings(self.root / "Book.epub", {1}, "cuda", folder=self.root, custom_output=old)
        self.assertEqual(settings.output, old)
        self.assertEqual(settings.argv()[2], str(old))
        self.assertFalse(settings.resumes)
        Path(f"{old}.work").mkdir()
        Path(f"{old}.work/conversion.json").write_text("{}")
        self.assertTrue(settings.resumes)
        settings.custom_output = None
        self.assertNotEqual(settings.output, old)
        self.assertFalse(settings.resumes)

    def test_missing_services_are_reported(self) -> None:
        settings = Settings(Path("b.epub"), {1}, voices=self.root)
        with patch.object(menu, "_listening", return_value=False):
            problems = " ".join(settings.problems())
        for expected in ("ryan.wav", "Higgs server"):
            self.assertIn(expected, problems)
        settings.engine = "drama3"
        with patch.object(menu, "_listening", side_effect=lambda port: port == 8000):
            self.assertIn("Drama 3 server is not running on port 8001", " ".join(settings.problems()))

    def test_own_clips_are_offered_and_characters_avoid_the_narrators_clip(self) -> None:
        for name, clip in (("narrator", b"mine"), ("ryan", b"mine"), ("eric", b"eric"), ("untold", b"x")):
            (self.root / f"{name}.wav").write_bytes(clip)
            if name != "untold":
                (self.root / f"{name}.txt").write_text("Words.")
        self.assertEqual(Settings(Path("b.epub"), {1}, "drama3", voices=self.root).narrators, ["narrator", "ryan", "eric"])
        self.assertNotIn("narrator", Settings(Path("b.epub"), {1}, "cuda").narrators)
        presets = character_presets(self.root, "narrator")
        self.assertNotIn("ryan", presets)
        self.assertIn("eric", presets)

    def test_the_narrator_is_chosen_before_the_review(self) -> None:
        voices = self.root / "voices"
        voices.mkdir()
        for name in ("narrator", "eric"):
            (voices / f"{name}.wav").write_bytes(name.encode())
            (voices / f"{name}.txt").write_text("Words.")
        screen = Menu.__new__(Menu)
        screen.root = self.root
        chapters = (Chapter(1, "One", ("Words.",)),)
        titles, answers = [], [(1, "enter"), None, (1, "enter"), (1, "enter")]

        def choose(title, items, index=0, **options):
            titles.append((title, [label for label, _ in items]))
            return answers.pop(0)

        with patch.object(screen, "book", return_value=(Path("b.epub"), chapters)), \
                patch.object(screen, "choose", side_effect=choose), \
                patch.object(screen, "_review", side_effect=lambda settings, chapters: settings):
            settings = screen.run()
        engine, narrator = "Choose a speech engine", "Choose the narrator"
        self.assertEqual([title for title, _ in titles], [engine, narrator, engine, narrator])
        self.assertEqual(titles[1][1], ["narrator", "eric"])
        self.assertEqual((settings.engine, settings.narrator), ("drama3", "eric"))
        self.assertNotIn("--voice-cast", settings.argv())

    def test_character_voices_are_a_checkbox(self) -> None:
        screen = Menu.__new__(Menu)
        chapters = (Chapter(1, "One", ("Words.",)),)
        for presses, expected in (([], False), ([(4, " ")], True), ([(4, "enter"), (4, " ")], False), ([(5, " ")], False)):
            settings, rows = Settings(Path("b.epub"), {1}, "drama3", voices=self.root), []

            def choose(title, items, index, **options):
                rows.append(items[4])
                return answers.pop(0)

            answers = [*presses, (7, "enter")]
            with self.subTest(presses=presses), patch.object(Settings, "problems", return_value=[]), \
                    patch.object(screen, "choose", side_effect=choose):
                self.assertIs(screen._review(settings, chapters), settings)
                self.assertEqual("--voice-cast" in settings.argv(), expected)
                self.assertEqual(settings.output.stem.endswith("-cast"), expected)
                self.assertEqual(rows[-1][0], "Character voices")
                self.assertTrue(rows[-1][1].startswith("[x]" if expected else "[ ]"))
        with patch.object(menu, "_listening", return_value=False):
            self.assertNotIn("Ollama", " ".join(settings.problems()))
            settings.characters = True
            self.assertIn("Ollama", " ".join(settings.problems()))

    def test_cloning_engines_read_everything_with_one_voice_unless_asked_to_cast(self) -> None:
        for voice, cast, expected in (("ryan", False, False), ("ryan", True, True), (None, False, True)):
            for backend in ("higgs", "drama3"):
                args = SimpleNamespace(backend=backend, voices=self.root, voice=voice, voice_cast=cast)
                with self.subTest(voice=voice, cast=cast, backend=backend):
                    self.assertEqual(speech_backend(args)[2], expected)

    def test_whisper_logs_stay_off_the_terminal_but_explain_failures(self) -> None:
        def write(name: str, script: str) -> None:
            path = self.root / name
            path.write_text(f"#!/bin/sh\n{script}\n")
            path.chmod(0o755)

        (self.root / "model.bin").touch()
        transcriber = WhisperTranscriber(self.root / "model.bin")
        write("ffmpeg", "exit 0")
        with patch.dict("os.environ", PATH=f"{self.root}:/usr/bin:/bin"), tempfile.TemporaryFile() as terminal:
            saved = os.dup(2)
            os.dup2(terminal.fileno(), 2)
            try:
                write("whisper-cli", "echo reading audio >&2")
                self.assertIsNone(transcriber.transcribe(self.root / "a.wav"))
                write("whisper-cli", "echo bad model >&2; exit 3")
                with self.assertRaisesRegex(RuntimeError, "exit 3.*bad model"):
                    transcriber.transcribe(self.root / "a.wav")
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            terminal.seek(0)
            self.assertEqual(terminal.read(), b"")

    def test_no_arguments_opens_the_menu_only_in_a_terminal(self) -> None:
        with patch.object(sys, "argv", ["audiobook_ai"]), patch.object(menu, "start_menu", return_value=None) as start:
            with patch("sys.stdin.isatty", return_value=True, create=True), \
                    patch("sys.stdout.isatty", return_value=True, create=True), self.assertRaises(SystemExit) as quit_:
                main()
            self.assertEqual(quit_.exception.code, 0)
            start.assert_called_once()
            with patch("sys.stdin.isatty", return_value=False, create=True), \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as usage:
                main()
            self.assertEqual(usage.exception.code, 2)
            start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
