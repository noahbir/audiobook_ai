"""Read selectable chapters in EPUB spine order."""

from dataclasses import dataclass, field
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile


EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"
HEADINGS = frozenset(f"h{level}" for level in range(1, 7))
BLOCKS = HEADINGS | {
    "address", "article", "blockquote", "dd", "div", "dl", "dt", "footer",
    "header", "li", "main", "ol", "p", "pre", "section", "table", "td", "ul",
}
ANCILLARY_TYPES = {
    "caption", "cover", "endnote", "endnotes", "footnote", "footnotes", "note",
    "noteref", "rearnote", "rearnotes", "toc",
}


@dataclass(frozen=True)
class Chapter:
    number: int
    title: str
    blocks: tuple[str, ...]
    heading_blocks: tuple[int, ...] | None = field(default=None, compare=False)


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _ancillary(element: ET.Element) -> bool:
    roles = {role.removeprefix("doc-") for role in element.get("role", "").split()}
    types = set(element.get(EPUB_TYPE, "").split())
    return (
        _tag(element) in {
            "aside", "caption", "figcaption", "img", "nav", "rt", "rp", "script", "style", "svg",
        }
        or bool((roles | types) & ANCILLARY_TYPES)
        or "hidden" in element.attrib
        or element.get("aria-hidden") == "true"
    )


def _document_chapters(body: ET.Element, anchors: set[str]) -> list[list[tuple[str, str]]]:
    chapters: list[list[tuple[str, str]]] = [[]]
    pending: list[str] = []

    def flush(kind: str) -> None:
        text = re.sub(r"[ \t\r\n]+", " ", "".join(pending)).strip()
        pending.clear()
        if text:
            chapters[-1].append((kind, text))

    def walk(element: ET.Element, kind: str) -> None:
        if _ancillary(element):
            return
        tag = _tag(element)
        heading = tag if tag in HEADINGS else kind
        starts_chapter = (
            "chapter" in element.get(EPUB_TYPE, "").split()
            or element.get("id", "") in anchors
        )
        if starts_chapter or tag in BLOCKS:
            flush(kind)
        if starts_chapter and chapters[-1]:
            chapters.append([])
        pending.append(" " if tag == "br" else element.text or "")
        for child in element:
            walk(child, heading)
            pending.append(child.tail or "")
        if tag in BLOCKS:
            flush(heading)

    walk(body, "")
    flush("")
    return [chapter for chapter in chapters if chapter]


def _member(relative_to: str, href: str) -> str:
    url = urlsplit(href)
    if url.scheme or url.netloc or url.path.startswith("/"):
        raise ValueError("EPUB content must reference files inside the archive.")
    return posixpath.normpath(posixpath.join(posixpath.dirname(relative_to), unquote(url.path)))


def _chapter_anchors(book: ZipFile, package_path: str, manifest: dict[str, ET.Element]) -> dict[str, set[str]]:
    anchors: dict[str, set[str]] = {}
    for item in manifest.values():
        if "nav" not in item.get("properties", "").split():
            continue
        nav_path = _member(package_path, item.attrib["href"])
        nav_doc = ET.fromstring(book.read(nav_path))
        for nav in nav_doc.iterfind(".//{*}nav"):
            if "toc" not in nav.get(EPUB_TYPE, "").split():
                continue
            for link in nav.findall("./{*}ol/{*}li/{*}a"):
                href = link.get("href", "")
                url = urlsplit(href)
                if url.path and url.fragment:
                    anchors.setdefault(_member(nav_path, href), set()).add(unquote(url.fragment))
    return anchors


def read_chapters(source: Path) -> tuple[Chapter, ...]:
    """Read linear XHTML content and expose the text available for narration."""
    chapters: list[Chapter] = []
    try:
        with ZipFile(source) as book:
            container = ET.fromstring(book.read("META-INF/container.xml"))
            rootfile = container.find("./{*}rootfiles/{*}rootfile")
            if rootfile is None:
                raise ValueError("EPUB has no package document.")
            package_path = rootfile.attrib["full-path"]
            package = ET.fromstring(book.read(package_path))
            manifest = {item.attrib["id"]: item for item in package.findall("./{*}manifest/{*}item")}
            anchors = _chapter_anchors(book, package_path, manifest)
            for reference in package.findall("./{*}spine/{*}itemref"):
                if reference.get("linear") == "no":
                    continue
                item = manifest[reference.attrib["idref"]]
                if item.get("media-type") != "application/xhtml+xml":
                    continue
                filename = _member(package_path, item.attrib["href"])
                document = ET.fromstring(book.read(filename))
                body = document.find("./{*}body")
                if body is None:
                    continue
                for chapter in _document_chapters(body, anchors.get(filename, set())):
                    number = len(chapters) + 1
                    title = next((text for kind, text in chapter if kind in HEADINGS), f"Chapter {number}")
                    headings = tuple(index for index, (kind, _) in enumerate(chapter) if kind in HEADINGS)
                    chapters.append(Chapter(number, title, tuple(text for _, text in chapter), headings))
    except (BadZipFile, ET.ParseError, KeyError) as exc:
        raise ValueError(f"Invalid or unsupported EPUB: {source}") from exc
    if not chapters:
        raise ValueError("EPUB has no readable chapters.")
    return tuple(chapters)
