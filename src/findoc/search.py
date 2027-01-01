"""Search one file with keywords and vectors, and open the financial statements a question needs.

A question and the page that answers it can share few words. Where the question says "capex", the
cash flow statement says "purchases of property, plant and equipment". So questions are put in the
words that filings use, and the statements they need are opened directly.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .models import Chunk, Hit
from .statements import BALANCE, CASH_FLOW, INCOME, find_statements

_NAMED_STATEMENTS = {
    BALANCE: r"balance sheet|statements? of financial position",
    CASH_FLOW: r"cash ?flow statement|statements? of cash flows?",
    INCOME: r"income statement|p ?& ?l\b|profit and loss|statements? of (?:income|operations|earnings)",
}

# How a question names a topic, the statements that show it, and the words that filings use for it.
_TOPICS = [
    (r"cap(?:ital)? ?ex|capital expenditure|capital spending", [CASH_FLOW],
     "purchases of property plant and equipment additions to property capital expenditures"),
    (r"capital[- ]intensive|capital intensity", [BALANCE, CASH_FLOW, INCOME],
     "property plant and equipment net purchases of property total assets"),
    (r"free cash ?flow|\bfcf\b|cash ?flow conversion", [CASH_FLOW],
     "net cash provided by operating activities purchases of property plant and equipment"),
    (r"operating cash ?flow|cash ?flows? from operat|cash from operat|operating activities", [CASH_FLOW],
     "net cash provided by operating activities"),
    (r"investing activities|financing activities", [CASH_FLOW],
     "net cash used in investing activities net cash used in financing activities"),
    (r"\bd ?& ?a\b|depreciation|amortization|ebitda", [CASH_FLOW], "depreciation and amortization"),
    (r"dividend", [CASH_FLOW], "dividends paid cash dividends"),
    (r"repurchase|buy ?back", [CASH_FLOW], "repurchases of common stock"),
    (r"working capital|current ratio|quick ratio|acid[- ]test|liquidity", [BALANCE],
     "total current assets total current liabilities inventories cash and cash equivalents accounts receivable"),
    (r"\bpp ?& ?e|\bppn?e\b|property,? plant|fixed asset", [BALANCE], "property plant and equipment net"),
    (r"total assets|return on assets|\broa\b|asset turnover", [BALANCE], "total assets"),
    (r"inventor", [BALANCE], "inventories total inventories"),
    (r"payable|\bdpo\b", [BALANCE], "accounts payable"),
    (r"receivable|\bdso\b", [BALANCE], "accounts receivable net"),
    (r"\bdebt\b|leverage|borrowing", [BALANCE], "long-term debt current portion short-term borrowings"),
    (r"liabilities|(?:share|stock)holders.? equity|goodwill|retained earnings|return on equity|\broe\b",
     [BALANCE], "total liabilities total equity"),
    (r"revenue|net sales|\bsales\b|top ?line|turnover", [INCOME], "total net revenue net sales revenues"),
    (r"margin|profitab|net income|net earnings|earnings per share|\beps\b|return on|payout", [INCOME],
     "net income net earnings gross profit operating income"),
    (r"\bcogs\b|cost of (?:goods|sales|revenue)|gross margin|gross profit|payables? outstanding|inventory turnover",
     [INCOME], "cost of sales cost of revenue cost of goods sold"),
    (r"operating income|operating margin|operating profit|\bebit(?:da)?\b", [INCOME],
     "operating income income from operations"),
    (r"tax rate|income tax", [INCOME], "provision for income taxes income before income taxes"),
    (r"interest (?:coverage|expense)|restructuring|sg ?& ?a|r ?& ?d\b", [INCOME],
     "interest expense restructuring selling general and administrative research and development"),
    (r"\bm ?& ?a\b|acquired|acquisition", [], "acquisitions divestitures acquired business combination"),
    (r"segment|business line|division", [], "by business segment segments net sales operating income"),
    (r"region|geograph|international|\bcountr", [], "by geographic area region international"),
    (r"customer concentration|major customer|largest customer", [],
     "customers accounted for more than 10% of net revenue"),
    (r"retiree|pension", [], "pension postretirement benefit payments expected"),
    (r"legal|lawsuit|litigation", [], "legal proceedings litigation contingencies"),
    (r"guidance|outlook|expected to|forecast", [], "outlook guidance expects fiscal year"),
]

# What a question says about the form of its answer doesn't say where the answer is.
_INSTRUCTION = re.compile(
    r"[^.?!;:]*\b(?:round|answer in|answer the (?:following )?question|give a (?:response|solution)|respond"
    r"|assum(?:e|ing)|approach the question|you are an?|as if you|please|help us|state that|explain why"
    r"|bas(?:e|ing) your|judgments?|lost internet|do not have access|here's the question"
    r"|calculate what was asked|address the question|drawing conclusions|best of your abilities"
    r"|according to the details|considering the data|using only the information)\b[^.?!;:]*[.?!;:]?",
    re.IGNORECASE,
)
_ASKS_FOR_REASONS = re.compile(
    r"\b(?:drove|drives?|drivers?|driven|dragged|caused?|led to|contribut\w+|reasons?|why"
    r"|worst|biggest|increased? the most)\b",
    re.IGNORECASE,
)
_COMMENTARY = re.compile(r"management.s\s+discussion|^\s*item\s*7\b", re.IGNORECASE)

_STOP_WORDS = frozenset(
    "a an and any are as at based be been by can could data did do does for formerly from had has have how if "
    "in information into is it its known like many much not of on or our than that the their them then there "
    "these they this those to under up us was we were what when where which who why will with would you your".split()
)


class KeywordIndex:
    """BM25 over a list of texts."""

    def __init__(
        self, texts: list[str], k1: float = 1.5, b: float = 0.75, stop_words: frozenset[str] = frozenset()
    ) -> None:
        self._k1, self._stop_words, self._count = k1, stop_words, len(texts)
        self._postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lengths = np.zeros(len(texts))
        for index, text in enumerate(texts):
            words = self._words(text)
            lengths[index] = len(words)
            for word, count in Counter(words).items():
                rows, counts = self._postings[word]
                rows.append(index)
                counts.append(count)
        self._norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1)) if texts else lengths

    def _words(self, text: str) -> list[str]:
        words = re.findall(r"[a-z]+|\d[\d,.]*\d|\d", text.lower())
        return [word for word in words if word not in self._stop_words]

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self._count)
        for word in set(self._words(query)):
            if word not in self._postings:
                continue
            rows, counts = map(np.array, self._postings[word])
            idf = math.log(1 + (self._count - len(rows) + 0.5) / (len(rows) + 0.5))
            scores[rows] += idf * counts * (self._k1 + 1) / (counts + self._norm[rows])
        return scores


def strip_instructions(question: str) -> str:
    """Drop phrases such as "Round to two decimals", unless nearly nothing would be left."""
    question = re.sub(r"[‘’]", "'", question)
    kept = _INSTRUCTION.sub(" ", question)
    return kept if len(re.findall(r"\w+", kept)) >= 4 else question


def translate(question: str) -> str:
    """Add the words that filings use for what the question is about."""
    added = [words for pattern, _, words in _TOPICS if re.search(pattern, question.lower())]
    return " ".join([question, *added])


def statements_for(question: str) -> tuple[list[str], int]:
    """The statements to open for a question, and how many chunks to take from each."""
    named = [name for name, pattern in _NAMED_STATEMENTS.items() if re.search(pattern, question.lower())]
    if named:
        return named, {1: 3, 2: 2}.get(len(named), 1)
    topic = strip_instructions(question).lower()
    implied = [name for pattern, names, _ in _TOPICS if re.search(pattern, topic) for name in names]
    implied = list(dict.fromkeys(implied))
    return implied, 2 if len(implied) == 1 else 1


def _fuse(rankings: list[np.ndarray]) -> np.ndarray:
    """Reciprocal rank fusion, which needs no common scale for the scores."""
    fused = np.zeros(len(rankings[0]))
    for scores in rankings:
        ranks = np.empty(len(scores))
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        fused += np.where(scores > 0, 1 / (60 + ranks), 0)
    return fused


class FileSearch:
    """Search the chunks of one file. Vector scores are optional and only change the ranking."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        texts = [chunk.embedding_text() for chunk in chunks]
        self._keywords = KeywordIndex(texts, k1=1.2, stop_words=_STOP_WORDS)
        self._statements = find_statements(chunks)

    def search(self, question: str, k: int, vector_scores: np.ndarray | None = None) -> list[Hit]:
        if not self.chunks:
            return []
        topic = strip_instructions(question)
        translated = self._keywords.scores(translate(topic))
        rankings = [translated, self._keywords.scores(topic)]
        fused = _fuse(rankings if vector_scores is None else [*rankings, vector_scores])

        chosen: list[int] = []
        statements, count = statements_for(question)
        for statement in statements:
            pages = self._statements[statement]
            rows = [i for i, chunk in enumerate(self.chunks) if chunk.page in pages and chunk.kind == "table"]
            chosen += sorted(rows, key=lambda i: -translated[i])[:count]
        if _ASKS_FOR_REASONS.search(topic):
            rows = [i for i, chunk in enumerate(self.chunks) if _COMMENTARY.search(chunk.section)]
            chosen += sorted(set(rows) - set(chosen), key=lambda i: (-fused[i], i))[:2]

        # Fill up with the best of the rest, but from as many pages as possible.
        on_page = Counter(self.chunks[i].page for i in chosen)
        for i in np.argsort(-fused, kind="stable").tolist():
            if len(chosen) >= k:
                break
            if i not in chosen and on_page[self.chunks[i].page] < 2:
                chosen.append(i)
                on_page[self.chunks[i].page] += 1
        return [Hit(self.chunks[i], float(fused[i])) for i in chosen[:k]]
