"""Find a filing's balance sheet, income statement and cash flow statement, by page."""

from __future__ import annotations

import re
from collections import defaultdict

from .models import Chunk

BALANCE, INCOME, CASH_FLOW = "balance sheet", "income statement", "cash flow statement"

# Titles are compared without spaces, because PDFs break words: "Balance Shee t".
_TITLES = {
    BALANCE: re.compile(r"balancesheets?|statements?offinancial(?:position|condition)"),
    INCOME: re.compile(
        r"statements?of(?:consolidated)?(?:net)?(?:income|operations|earnings)|incomestatements?"
    ),
    CASH_FLOW: re.compile(r"statements?of(?:consolidated)?cashflows?"),
}
# A note, an index or a commentary mentions a statement without being one.
_NOT_A_TITLE = re.compile(r"^(?:see|refer|theaccompanying|notesto)|analysisof|discussionof")
_COMPREHENSIVE = re.compile(r"statements?ofcomprehensive")

_LINE_ITEMS = {
    BALANCE: (
        r"total assets",
        r"total current assets|total liabilities",
        r"total current liabilities|accounts payable",
        r"(?:stockholders|shareholders|shareowners).{0,3} (?:equity|investment)|total equity",
    ),
    INCOME: (
        r"net (?:income|earnings|loss|\(loss\))",
        r"per (?:common )?share|diluted",
        r"revenue|sales",
        r"income tax|provision for",
    ),
    CASH_FLOW: (r"operating activities", r"investing activities", r"financing activities", r"depreciation"),
}


def _has_title(statement: str, lines: list[str]) -> bool:
    for line in lines:
        title = re.sub(r"[^a-z]", "", line.lower())
        if len(title) > 95 or _NOT_A_TITLE.search(title) or not _TITLES[statement].search(title):
            continue
        if statement != INCOME or not _COMPREHENSIVE.search(title):
            return True
    return False


def _rate_page(chunks: list[Chunk]) -> dict[str, tuple[int, int]]:
    """For each statement: how clearly the page has its title, and how many of its usual lines."""
    tables = [chunk for chunk in chunks if chunk.kind == "table"]
    if not tables:
        return dict.fromkeys(_TITLES, (0, 0))
    figures = re.sub(r"[\s*_]+", " ", "\n".join(chunk.text for chunk in tables)).lower().replace("’", "'")
    lines = "\n".join(chunk.text for chunk in chunks).splitlines()
    lines = [line for line in lines if len(line) <= 130 and not line.startswith("|")][:40]
    rating = {}
    for statement, patterns in _LINE_ITEMS.items():
        # The heading right above a table is kept as the table's section.
        title = 2 if _has_title(statement, [table.section for table in tables]) else _has_title(statement, lines)
        rating[statement] = (int(title), sum(bool(re.search(pattern, figures)) for pattern in patterns))
    return rating


def find_statements(chunks: list[Chunk]) -> dict[str, list[int]]:
    """The pages that hold each statement in one file. One that runs over two pages gives both."""
    pages = defaultdict(list)
    for chunk in chunks:
        pages[chunk.page].append(chunk)
    ratings = {page: _rate_page(on_page) for page, on_page in pages.items()}

    found: dict[str, list[int]] = {}
    for statement in _TITLES:
        titled = {
            page: rating[statement] for page, rating in ratings.items() if all(rating[statement])
        }
        lines = {page: count for page, (_, count) in titled.items()}
        # Halves of a statement count together. A full one has most of its usual lines.
        complete = {page: max(n, 4 * (n + lines.get(page + 1, -4) >= 4)) for page, n in lines.items()}
        candidates = [(titled[page][0], n, -page) for page, n in complete.items() if n >= 3]
        if not candidates:
            found[statement] = []
            continue
        first = -max(candidates)[2]
        found[statement] = [first, first + 1] if lines[first] < 4 and first + 1 in lines else [first]
    return found
