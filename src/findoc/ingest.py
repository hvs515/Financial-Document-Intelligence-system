"""Turn files into Documents: PyMuPDF for PDFs, Tesseract for scans, Unstructured for the rest."""

from __future__ import annotations

import importlib
import io
import logging
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf
from PIL import Image

from .config import Settings
from .models import Document, Element

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_PARTITIONERS = {
    ".docx": ("docx", "partition_docx"),
    ".html": ("html", "partition_html"),
    ".htm": ("html", "partition_html"),
    ".txt": ("text", "partition_text"),
    ".md": ("md", "partition_md"),
    ".eml": ("email", "partition_email"),
}
SUPPORTED_SUFFIXES = {".pdf"} | IMAGE_SUFFIXES | set(_PARTITIONERS)

# The UB-Mannheim Windows installer does not add itself to PATH.
WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


class OCRUnavailable(RuntimeError):
    pass


def find_tesseract(settings: Settings) -> str:
    candidate = settings.tesseract_cmd or shutil.which("tesseract")
    if candidate:
        return candidate
    if WINDOWS_TESSERACT.exists():
        return str(WINDOWS_TESSERACT)
    raise OCRUnavailable(
        "Tesseract was not found. Install it, or set FINDOC_TESSERACT_CMD to its path."
    )


def ocr_image(image: Image.Image, settings: Settings) -> str:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = find_tesseract(settings)
    # psm 6 reads the page as one block, which keeps statement rows on one line.
    config = "--psm 6 -c preserve_interword_spaces=1"
    return pytesseract.image_to_string(image, lang=settings.ocr_lang, config=config).strip()


# (x0, y0, x1, y1, text, block number, line number, word number), as PyMuPDF returns it.
Word = tuple[float, float, float, float, str, int, int, int]

# What marks a single phrase above a table as a column label, rather than a title or prose.
_PERIOD_RE = re.compile(
    r"\b(?:19|20)\d\d\b|\b(?:years?|months|weeks|quarters?) ended\b|\b(?:thousands|millions|billions)\b",
    re.IGNORECASE,
)
_FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _inside(word: Word, box: pymupdf.Rect) -> bool:
    x, y = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1


def _visual_lines(words: list[Word]) -> list[list[Word]]:
    """Group words that share a baseline. PDFs often store every cell of a row as its own line."""
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda item: (item[3], item[0])):
        if lines and word[3] - lines[-1][-1][3] <= 3:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line) for line in lines]


def _phrases(line: list[Word]) -> list[str]:
    """Join a line's words, splitting where a gap is wider than the text is tall: a column gap."""
    phrases = [line[0][4]]
    for left, right in zip(line, line[1:]):
        if right[0] - left[2] > left[3] - left[1]:
            phrases.append(right[4])
        else:
            phrases[-1] += f" {right[4]}"
    return phrases


def _column_header(words: list[Word], box: pymupdf.Rect) -> list[list[Word]]:
    """Find the lines just above a table that label its columns.

    Table detection often starts at the first row of figures and leaves out the years above it.
    Without them, nothing downstream can tell this year's figure from last year's.
    """
    above = [
        word for word in words
        if (word[1] + word[3]) / 2 < box.y0 and box.x0 - 5 <= (word[0] + word[2]) / 2 <= box.x1 + 5
    ]
    header: list[list[Word]] = []
    edge = box.y0
    for line in reversed(_visual_lines(above)):
        top, bottom = min(word[1] for word in line), max(word[3] for word in line)
        phrases = _phrases(line)
        is_label = len(phrases) > 1 or _PERIOD_RE.search(phrases[0])
        if edge - bottom > 1.2 * (bottom - top) or not is_label or max(map(len, phrases)) > 60:
            break
        header.insert(0, line)
        edge = top
    return header


def _table_markdown(table) -> str:
    """Render a table, keeping its own first row as the header.

    Not table.extract(): it can corrupt cells, for example turning 84.1 into "841\\n.".
    to_markdown() reads cells correctly, but may promote text above the table to a header row.
    """
    lines = table.to_markdown().strip().splitlines()
    if table.header.external and len(lines) > 3:
        lines = [lines[2], lines[1], *lines[3:]]
    return "\n".join(lines)


def _table_text(table, words: list[Word], header: list[list[Word]]) -> str:
    """Render a table under its column labels, and never lose a figure silently.

    Detection sometimes misses a cell. When a figure inside the table is absent from the result,
    the table is rebuilt from the position of its words instead.
    """
    text = _table_markdown(table)
    figures = Counter(_FIGURE_RE.findall(" ".join(word[4] for word in words)))
    if figures - Counter(_FIGURE_RE.findall(text)):
        text = "\n".join(" | ".join(_phrases(line)) for line in _visual_lines(words))
    return "\n".join([*(" | ".join(_phrases(line)) for line in header), text])


def _load_pdf(path: Path, settings: Settings) -> Document:
    doc = Document(source=path.name)
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            native_chars = len(page.get_text("text").strip())
            if native_chars < settings.ocr_min_chars and page.get_images():
                pixmap = page.get_pixmap(dpi=settings.ocr_dpi, colorspace=pymupdf.csGRAY)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                try:
                    text = ocr_image(image, settings)
                except OCRUnavailable as exc:
                    log.warning("%s page %d looks scanned and was skipped: %s", path.name, number, exc)
                    doc.skipped_pages.append(number)
                    continue
                if text:
                    doc.elements.append(Element("text", text, number, ocr=True))
                continue

            tables = page.find_tables().tables
            boxes = [pymupdf.Rect(table.bbox) for table in tables]
            words: list[Word] = page.get_text("words")
            loose = [word for word in words if not any(_inside(word, box) for box in boxes)]
            placed = []
            for box, table in zip(boxes, tables):
                header = _column_header(loose, box)
                used = {word for line in header for word in line}
                loose = [word for word in loose if word not in used]
                text = _table_text(table, [word for word in words if _inside(word, box)], header)
                placed.append((box.y0, Element("table", text, number)))

            # Text blocks can straddle a table, so drop only the words that the table already holds.
            sizes = Counter(word[5] for word in words)
            remaining = defaultdict(list)
            for word in loose:
                remaining[word[5]].append(word)
            for block in page.get_text("blocks", sort=True):
                rest = remaining.get(block[5])
                if block[6] != 0 or not rest:
                    continue
                if len(rest) == sizes[block[5]]:
                    text = block[4].strip()
                else:
                    text = "\n".join(" ".join(word[4] for word in line) for line in _visual_lines(rest))
                placed.append((min(word[1] for word in rest), Element("text", text, number)))
            doc.elements.extend(element for _, element in sorted(placed, key=lambda p: p[0]))
    return doc


def _load_image(path: Path, settings: Settings) -> Document:
    doc = Document(source=path.name)
    try:
        with Image.open(path) as image:
            text = ocr_image(image.convert("L"), settings)
    except OCRUnavailable as exc:
        log.warning("%s was skipped: %s", path.name, exc)
        doc.skipped_pages.append(1)
        return doc
    if text:
        doc.elements.append(Element("text", text, 1, ocr=True))
    return doc


def _load_with_unstructured(path: Path) -> Document:
    # Not partition.auto: its file-type detection imports python-magic, which can hang at import
    # on Windows. The extension already says which partitioner applies.
    module_name, function_name = _PARTITIONERS[path.suffix.lower()]
    try:
        module = importlib.import_module(f"unstructured.partition.{module_name}")
    except ImportError as exc:
        raise RuntimeError(
            f"Reading {path.suffix} files needs Unstructured: pip install 'findoc[office]'"
        ) from exc

    doc = Document(source=path.name)
    for element in getattr(module, function_name)(filename=str(path)):
        text = (element.text or "").strip()
        if not text:
            continue
        page = element.metadata.page_number or 1
        if element.category == "Table":
            doc.elements.append(Element("table", element.metadata.text_as_html or text, page))
        else:
            doc.elements.append(Element("text", text, page))
    return doc


def load_document(path: Path, settings: Settings) -> Document:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, settings)
    if suffix in IMAGE_SUFFIXES:
        return _load_image(path, settings)
    if suffix in _PARTITIONERS:
        return _load_with_unstructured(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def iter_paths(paths: list[Path]) -> list[Path]:
    """Expand directories into the supported files they contain."""
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES))
        else:
            found.append(path)
    return found
