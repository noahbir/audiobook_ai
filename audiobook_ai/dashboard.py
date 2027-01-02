"""Live terminal dashboard for a conversion, with a plain fallback for pipes and logs.

The rich dashboard needs the optional `rich` package (and `psutil` for CPU and RAM).
GPU figures come from `nvidia-smi` when it is installed. Without a terminal, or
without `rich`, PlainDashboard prints one line per finished passage instead.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import shutil
import subprocess
import sys
import threading
import time

from .casting import VoiceCast
from .conversion import PassageReview, Progress

STAGES = ("Read", "Cast", "Render", "Review", "Export")
RECENT = 3
EIGHTHS = " ▏▎▍▌▋▊▉"


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f"{hours}:{rest // 60:02}:{rest % 60:02}" if hours else f"{rest // 60}:{rest % 60:02}"


def _voice(progress: Progress) -> str:
    who = progress.passage.speaker or "narrator"
    return f"{who}·{progress.passage.voice}"


@dataclass
class Hardware:
    cpu: float | None = None
    ram_used: float | None = None
    ram_total: float | None = None
    gpu: float | None = None
    vram_used: float | None = None
    vram_total: float | None = None
    gpu_temp: float | None = None


class HardwareMonitor:
    """Sample CPU, RAM and NVIDIA GPU usage on a background thread."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.latest = Hardware()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hardware-monitor", daemon=True)
        try:
            import psutil
        except ImportError:
            psutil = None
        self._psutil = psutil
        self._nvidia_smi = shutil.which("nvidia-smi")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def sample(self) -> Hardware:
        sample = Hardware()
        if self._psutil is not None:
            sample.cpu = self._psutil.cpu_percent(interval=None)
            memory = self._psutil.virtual_memory()
            sample.ram_used, sample.ram_total = (memory.total - memory.available) / 2**30, memory.total / 2**30
        if self._nvidia_smi is not None:
            try:
                line = subprocess.run(
                    [self._nvidia_smi, "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                     "--format=csv,noheader,nounits", "--id=0"],
                    capture_output=True, text=True, timeout=2, check=True,
                ).stdout.strip()
                gpu, used, total, temp = (float(value) for value in line.split(","))
                sample.gpu, sample.vram_used, sample.vram_total, sample.gpu_temp = gpu, used / 1024, total / 1024, temp
            except (OSError, ValueError, subprocess.SubprocessError):
                self._nvidia_smi = None
        return sample

    def _run(self) -> None:
        while not self._stop.is_set():
            self.latest = self.sample()
            self._stop.wait(self.interval)


@dataclass
class _Row:
    progress: Progress
    seconds: float | None
    review: tuple[str, ...]


class _Tracker:
    """Bookkeeping shared by both dashboards."""

    def __init__(self) -> None:
        self.stage_index = 0
        self.title = "Reading EPUB"
        self.done = 0
        self.total = 0
        self.passed = self.retried = self.flagged = self.resumed = 0
        self.current: Progress | None = None
        self.recent: deque[_Row] = deque(maxlen=RECENT)
        self.started = time.monotonic()
        self._passage_started = 0.0
        self._timings: list[float] = []

    def set_stage(self, stage: str, title: str) -> None:
        self.stage_index = STAGES.index(stage)
        self.title = title
        self.current = None
        # Each stage (and each Render pass, such as a recast followed by rendering) counts its own items.
        self.done = self.total = 0

    def batch(self, done: int, total: int) -> None:
        self.done, self.total = done, total

    def finish(self, text: str) -> None:
        self.stage_index, self.title, self.current = len(STAGES), text, None
        self.done = self.total = 1

    @property
    def finished(self) -> bool:
        return self.stage_index >= len(STAGES)

    def passage(self, progress: Progress) -> _Row | None:
        if self.total != progress.total:
            self.total, self.done = progress.total, 0
        if progress.stage in {"generating", "checking"}:
            if progress.stage == "generating" and progress.attempt == 1:
                self._passage_started = time.monotonic()
            if progress.attempt > 1 and progress.stage == "generating":
                self.retried += 1
            self.current = progress
            return None
        self.current = None
        self.done += 1
        seconds = None
        if progress.stage == "resumed":
            self.resumed += 1
        else:
            seconds = time.monotonic() - self._passage_started
            self._timings.append(seconds)
        review = PassageReview(progress.number, progress.passage, progress.take).reasons if progress.take else ()
        if review and not progress.take.approved:
            self.flagged += 1
        else:
            self.passed += 1
        row = _Row(progress, seconds, review)
        self.recent.appendleft(row)
        return row

    @property
    def rate(self) -> float | None:
        return sum(self._timings) / len(self._timings) if self._timings else None

    @property
    def eta(self) -> float | None:
        return None if self.rate is None else self.rate * max(self.total - self.done, 0)


class PlainDashboard(_Tracker):
    """Line-by-line progress for pipes, logs and terminals without rich."""

    def __enter__(self) -> PlainDashboard:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def stage(self, stage: str, title: str) -> None:
        self.set_stage(stage, title)
        print(f"== {title}", flush=True)

    def status(self, text: str) -> None:
        print(text, flush=True)

    def batch(self, done: int, total: int) -> None:
        super().batch(done, total)
        if done < total:
            print(f"Voice Cast analysis {done + 1}/{total}", flush=True)

    def passage(self, progress: Progress) -> None:
        row = super().passage(progress)
        if row is None:
            return
        mark = "resumed" if progress.stage == "resumed" else "review" if row.review else "ok"
        timing = f" {row.seconds:.1f}s" if row.seconds is not None else ""
        print(f"[{self.done}/{self.total}] #{progress.number} {_voice(progress)}{timing} {mark}", flush=True)

    @contextmanager
    def paused(self) -> Iterator[None]:
        yield

    def show_cast(self, proposal: VoiceCast, presets: list[str]) -> None:
        print(f"Review the proposed Voice Cast. Available presets: {', '.join(presets)}.")

    def show_review(self, review: PassageReview, index: int, count: int) -> None:
        print(f"Passage {review.number}, chapter {review.passage.chapter}: {review.passage.source_text}")
        print(f"Review: {', '.join(review.reasons)}")
        print(f"Voice: {review.passage.voice}")
        if review.take.transcript is not None:
            print(f"Whisper: {review.take.transcript}")

    def note(self, text: str) -> None:
        print(text)

    def finish(self, text: str) -> None:
        super().finish(text)


class RichDashboard(_Tracker):
    """Full-width live panel: stage strip, large progress bar, current item, recent items, hardware."""

    def __init__(self, source: str, output: str, backend: str) -> None:
        super().__init__()
        from rich.console import Console
        from rich.live import Live

        self.heading = f"{source} → {output} · {backend}"
        self.console = Console()
        self.hardware = HardwareMonitor()
        self.message = ""
        self._live = Live(console=self.console, get_renderable=self._render, refresh_per_second=8, transient=False)

    def __enter__(self) -> RichDashboard:
        self.hardware.start()
        self._live.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._live.stop()
        self.hardware.stop()

    def stage(self, stage: str, title: str) -> None:
        self.set_stage(stage, title)
        self.message = ""

    def status(self, text: str) -> None:
        self.message = text

    @contextmanager
    def paused(self) -> Iterator[None]:
        self._live.stop()
        try:
            yield
        finally:
            self._live.start()

    def note(self, text: str) -> None:
        self.console.print(text)

    # ── prompts ────────────────────────────────────────────────────────────
    def show_cast(self, proposal: VoiceCast, presets: list[str]) -> None:
        from rich.table import Table

        table = Table(title="Proposed Voice Cast", title_style="bold", border_style="grey50", expand=False)
        table.add_column("Role", style="bold")
        table.add_column("Voice", style="cyan")
        table.add_row("Narrator", proposal.narrator)
        for name, voice in proposal.characters.items():
            table.add_row(name, voice)
        self.console.print(table)
        self.console.print(f"[dim]Presets: {', '.join(presets)}. Press Enter to keep a proposal.[/]")

    def show_review(self, review: PassageReview, index: int, count: int) -> None:
        from rich.panel import Panel
        from rich.text import Text

        body = Text()
        body.append(review.passage.source_text + "\n\n")
        body.append("Reason  ", style="dim").append(", ".join(review.reasons) + "\n", style="yellow")
        body.append("Voice   ", style="dim").append(f"{review.passage.voice}\n", style="cyan")
        if review.take.transcript is not None:
            body.append("Whisper ", style="dim").append(review.take.transcript)
        self.console.print(Panel(
            body, border_style="yellow",
            title=f"Passage Review {index}/{count} · passage {review.number} · chapter {review.passage.chapter}",
            title_align="left",
        ))

    # ── rendering ──────────────────────────────────────────────────────────
    def _render(self):
        from rich.console import Group
        from rich.panel import Panel
        from rich.rule import Rule

        width = max(self.console.width - 4, 20)
        parts = [self._stages(), "", *self._bar(width), ""]
        parts.append(self._now(width))
        if self.recent:
            parts.append(Rule(style="grey23"))
            parts.extend(self._recent_row(row, width) for row in self.recent)
        parts.append(Rule(style="grey23"))
        parts.append(self._hardware(width))
        return Panel(
            Group(*parts), title=f"[bold]Audiobook AI[/] [dim]{self.heading}[/]", title_align="left",
            border_style="grey50", padding=(0, 1),
        )

    def _stages(self):
        from rich.text import Text

        text = Text()
        for index, name in enumerate(STAGES):
            if index < self.stage_index:
                text.append(f"✔ {name}", style="green")
            elif index == self.stage_index:
                text.append(f"● {name}", style="bold cyan")
            else:
                text.append(f"○ {name}", style="grey42")
            if index < len(STAGES) - 1:
                text.append("  ─  ", style="grey30")
        return text

    def _bar(self, width: int):
        from rich.text import Text

        fraction = self.done / self.total if self.total else 0.0
        header = Text()
        header.append(self.title, style="bold")
        if self.total and not self.finished and STAGES[self.stage_index] in {"Cast", "Render"}:
            unit = "batches" if STAGES[self.stage_index] == "Cast" else "passages"
            header.append(f"  {self.done} / {self.total} {unit}", style="dim")
        percent = f"{fraction:.0%}"
        header.append(" " * max(width - len(header.plain) - len(percent), 1))
        header.append(percent, style="bold cyan")

        cells = fraction * width
        full = int(cells)
        partial = EIGHTHS[int((cells - full) * 8)] if full < width else ""
        filled = "█" * full + partial.strip()
        line = Text()
        line.append(filled, style="cyan")
        line.append("█" * (width - len(filled)), style="grey19")

        footer = Text(style="dim")
        footer.append(f"elapsed {_clock(time.monotonic() - self.started)}")
        if not self.finished and STAGES[self.stage_index] == "Render" and self.eta is not None:
            footer.append(f"  ·  ETA {_clock(self.eta)}  ·  {self.rate:.1f} s/passage")
        return [header, line, line.copy(), footer]

    def _now(self, width: int):
        from rich.spinner import Spinner
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(padding=(0, 1))
        grid.add_column(width=2)
        grid.add_column()
        current = self.current
        if current is None:
            if self.finished:
                grid.add_row(Text("✔", style="bold green"), Text(self.message or self.title, style="green"))
            else:
                grid.add_row(Spinner("dots", style="cyan"), Text(self.message or self.title, style="yellow" if self.message else "dim"))
            return grid
        line = Text()
        line.append(f"#{current.number}", style="bold")
        line.append(f"  ch.{current.passage.chapter}  ")
        line.append(_voice(current), style="cyan")
        line.append(f"  {current.stage}", style="yellow")
        if current.attempt > 1:
            line.append(f"  retry {current.attempt - 1}", style="magenta")
        excerpt = Text(" ".join(current.passage.source_text.split()), style="italic grey70",
                       no_wrap=True, overflow="ellipsis")
        grid.add_row(Spinner("dots", style="cyan"), line)
        grid.add_row("", excerpt)
        return grid

    def _recent_row(self, row: _Row, width: int):
        from rich.text import Text

        progress = row.progress
        text = Text(no_wrap=True, overflow="ellipsis")
        if progress.stage == "resumed":
            text.append("↺ ", style="grey50")
        elif row.review:
            text.append("⚠ ", style="yellow")
        else:
            text.append("✔ ", style="green")
        text.append(f"#{progress.number:<5}", style="bold")
        text.append(f"{_voice(progress):<22}", style="cyan")
        text.append(f"{row.seconds:5.1f}s  " if row.seconds is not None else "  —    ", style="dim")
        if progress.stage == "resumed":
            text.append("resumed", style="grey50")
        elif row.review:
            text.append(", ".join(row.review).lower(), style="yellow")
        elif progress.take is not None and progress.take.transcript is not None:
            text.append("whisper ✓", style="green")
        return text

    def _hardware(self, width: int):
        from rich.console import Group
        from rich.text import Text

        hw = self.hardware.latest

        def gauge(label: str, percent: float | None, detail: str) -> Text:
            text = Text(no_wrap=True)
            text.append(f"{label:<5}", style="bold")
            if percent is None:
                return text.append(f"{'n/a':<23}", style="grey42")
            style = "green" if percent < 60 else "yellow" if percent < 85 else "red"
            cells = round(percent / 12.5)
            text.append("▰" * cells, style=style).append("▱" * (8 - cells), style="grey30")
            return text.append(f" {detail:<14}")

        def share(used: float | None, total: float | None) -> float | None:
            return None if used is None or not total else used / total * 100

        gpu = f"{hw.gpu:.0f}%" if hw.gpu is not None else ""
        if hw.gpu_temp is not None:
            gpu += f" {hw.gpu_temp:.0f}°C"
        gauges = [
            gauge("CPU", hw.cpu, f"{hw.cpu:.0f}%" if hw.cpu is not None else ""),
            gauge("RAM", share(hw.ram_used, hw.ram_total),
                  f"{hw.ram_used:.1f}/{hw.ram_total:.0f} GB" if hw.ram_total else ""),
            gauge("GPU", hw.gpu, gpu),
            gauge("VRAM", share(hw.vram_used, hw.vram_total),
                  f"{hw.vram_used:.1f}/{hw.vram_total:.0f} GB" if hw.vram_total else ""),
        ]
        rows = [gauges] if width >= 4 * 28 else [gauges[:2], gauges[2:]]
        lines = [Text("").join(row) for row in rows]
        stats = Text(style="dim")
        stats.append(f"✔ {self.passed} ok", style="green").append("   ")
        stats.append(f"↻ {self.retried} retried", style="magenta").append("   ")
        stats.append(f"⚠ {self.flagged} to review", style="yellow")
        if self.resumed:
            stats.append(f"   ↺ {self.resumed} resumed", style="grey50")
        return Group(*lines, stats)


def make_dashboard(source: str, output: str, backend: str) -> RichDashboard | PlainDashboard:
    if sys.stdout.isatty():
        try:
            return RichDashboard(source, output, backend)
        except ImportError:
            pass
    return PlainDashboard()
