import contextlib
import io
import unittest

from audiobook_ai.conversion import Passage, Progress
from audiobook_ai.dashboard import PlainDashboard

try:
    from audiobook_ai.dashboard import RichDashboard
    import rich  # noqa: F401
except ImportError:
    RichDashboard = None

PASSAGE = Passage(2, "Come in.", "Come in", voice="aiden")


def render_pass(ui, numbers, total, stage="resumed"):
    for number in numbers:
        ui.passage(Progress(stage, number, total, PASSAGE))


class DashboardProgressTests(unittest.TestCase):
    def dashboards(self):
        yield PlainDashboard()
        if RichDashboard is not None:
            yield RichDashboard("book.epub", "book.mp3", "cuda")

    def test_each_render_pass_counts_its_own_passages(self) -> None:
        for ui in self.dashboards():
            with self.subTest(dashboard=type(ui).__name__), contextlib.redirect_stdout(io.StringIO()) as output:
                ui.stage("Render", "Re-recording voices")
                render_pass(ui, [1, 2], 2)
                self.assertEqual((ui.done, ui.total), (2, 2))
                ui.stage("Render", "Rendering")
                self.assertEqual((ui.done, ui.total), (0, 0))
                render_pass(ui, [1], 2)
                self.assertEqual((ui.done, ui.total), (1, 2))
                self.assertEqual(ui.eta, None)
                render_pass(ui, [2], 2)
                self.assertEqual((ui.done, ui.total), (2, 2))
                self.assertEqual(ui.resumed, 4)
            if isinstance(ui, PlainDashboard):
                self.assertEqual(
                    [line.split()[0] for line in output.getvalue().splitlines() if line.startswith("[")],
                    ["[1/2]", "[2/2]", "[1/2]", "[2/2]"],
                )
            else:
                header = ui._bar(80)[0].plain
                self.assertIn("2 / 2 passages", header)
                self.assertIn("100%", header)

    def test_partial_recast_then_full_render(self) -> None:
        for ui in self.dashboards():
            with self.subTest(dashboard=type(ui).__name__), contextlib.redirect_stdout(io.StringIO()):
                ui.stage("Render", "Re-recording voices")
                render_pass(ui, [3], 1)
                self.assertEqual((ui.done, ui.total), (1, 1))
                ui.stage("Render", "Rendering")
                render_pass(ui, [1, 2, 3], 3)
                self.assertEqual((ui.done, ui.total), (3, 3))


if __name__ == "__main__":
    unittest.main()
