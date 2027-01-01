"""Measure retrieval and answers on real filings, using the open-source FinanceBench questions.

    python -m findoc.benchmark --retriever bm25              # retrieval only, no model downloads
    python -m findoc.benchmark --retriever dense --answers   # the real pipeline, with the LLM

FinanceBench pairs 84 public filings with 150 questions, each with an answer and evidence pages
chosen by people. It is licensed CC BY-NC 4.0, so it is downloaded into data/, not copied here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx
import numpy as np
import pymupdf

from .chunking import chunk_document
from .config import Settings
from .embedding import Embedder, SentenceTransformerEmbedder
from .finetune.evaluate import YEAR_RE
from .ingest import load_document
from .llm import build_llm, generate_all
from .models import Answer, Chunk, Document, Element, Hit
from .qa import NOT_FOUND, question_messages, to_answer

BASE_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS = "data/financebench_open_source.jsonl"
CUTOFFS = (1, 3, 6, 10)

# An answer that is only a figure can be scored by a program. Anything else needs a reader.
_FIGURE_RE = re.compile(r"^-?\$?\d[\d,]*(?:\.\d+)?%?$")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CITATION_RE = re.compile(r"\[\d+\]")


# --- data ---


def fetch(name: str, cache: Path) -> Path:
    path = cache / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(f"{BASE_URL}/{name}", timeout=300, follow_redirects=True)
        response.raise_for_status()
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(response.content)
        partial.replace(path)
    return path


def parse_filing(name: str, cache: Path, settings: Settings) -> Document:
    """Parse one filing, or reuse an earlier parse if the code and settings behind it are the same.

    Finding tables takes a minute or more on a long 10-K. Chunking is fast, so it isn't cached.
    """
    here = Path(__file__).parent
    code = b"".join((here / module).read_bytes() for module in ("ingest.py", "models.py"))
    options = (settings.ocr_lang, settings.ocr_min_chars, settings.ocr_dpi, version("pymupdf"))
    key = hashlib.sha1(code + repr(options).encode()).hexdigest()[:12]
    path = cache / "parsed" / f"{name}.{key}.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))["document"]
        elements = [Element(**element) for element in saved["elements"]]
        return Document(saved["source"], elements, saved["skipped_pages"])
    document = load_document(fetch(f"pdfs/{name}.pdf", cache), settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"document": asdict(document)}), encoding="utf-8")
    return document


def count_figures(document: Document, source: Path) -> dict:
    """Compare the numbers in each page's text with those that survive parsing."""
    parsed = defaultdict(Counter)
    for element in document.elements:
        parsed[element.page].update(_NUMBER_RE.findall(element.text))
    total = lost = 0
    with pymupdf.open(source) as pdf:
        for number, page in enumerate(pdf, start=1):
            expected = Counter(_NUMBER_RE.findall(page.get_text()))
            total += expected.total()
            lost += (expected - parsed[number]).total()
        return {"pages": len(pdf), "figures_in_pdf": total, "figures_lost": lost}


def read_filing(name: str, cache: Path, settings: Settings) -> tuple[Document, dict]:
    document = parse_filing(name, cache, settings)
    return document, count_figures(document, fetch(f"pdfs/{name}.pdf", cache))


def select_questions(rows: list[dict], docs: int | None) -> list[dict]:
    """Keep every question on the `docs` most-questioned filings. None keeps them all."""
    if docs is None:
        return rows
    counts = Counter(row["doc_name"] for row in rows)
    chosen = set(sorted(counts, key=lambda name: (-counts[name], name))[:docs])
    return [row for row in rows if row["doc_name"] in chosen]


def evidence(row: dict) -> set[tuple[str, int]]:
    """The (file, page) pairs holding the evidence. FinanceBench counts pages from 0."""
    return {(f"{item['doc_name']}.pdf", item["evidence_page_num"] + 1) for item in row["evidence"]}


def make_unanswerable(rows: list[dict], count: int) -> list[dict]:
    """Ask about one company in another company's filing, where the right reply is a refusal.

    Only questions that name their company qualify. Without the name, the other filing might
    hold a perfectly good answer.
    """
    named = [row for row in rows if row["company"].split()[0].lower() in row["question"].lower()]
    step = max(len(named) // max(count, 1), 1)
    made = []
    for index, row in enumerate(named[::step][:count]):
        others = sorted({other["doc_name"] for other in rows if other["company"] != row["company"]})
        if others:
            made.append({**row, "doc_name": others[index * 7 % len(others)], "unanswerable": True})
    return made


# --- retrieval ---


class Index:
    """Exact search over all chunks, optionally limited to one file, as the real stores do it."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        rows = defaultdict(list)
        for index, chunk in enumerate(chunks):
            rows[chunk.source].append(index)
        self._rows = {source: np.array(indexes) for source, indexes in rows.items()}

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int, source: str | None = None) -> list[Hit]:
        scores = self.scores(query)
        rows = self._rows.get(source, np.empty(0, int)) if source else np.arange(len(self.chunks))
        best = rows[np.argsort(-scores[rows], kind="stable")[:k]]
        return [Hit(self.chunks[index], float(scores[index])) for index in best]


class BM25(Index):
    """Keyword baseline. A dense retriever that can't beat this isn't earning its cost."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        super().__init__(chunks)
        self._k1 = k1
        self._postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        lengths = np.zeros(len(chunks))
        for index, chunk in enumerate(chunks):
            words = self._words(chunk.embedding_text())
            lengths[index] = len(words)
            for word, count in Counter(words).items():
                rows, counts = self._postings[word]
                rows.append(index)
                counts.append(count)
        self._norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1))

    @staticmethod
    def _words(text: str) -> list[str]:
        return re.findall(r"[a-z]+|\d[\d,.]*\d|\d", text.lower())

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for word in set(self._words(query)):
            if word not in self._postings:
                continue
            rows, counts = map(np.array, self._postings[word])
            idf = math.log(1 + (len(self.chunks) - len(rows) + 0.5) / (len(rows) + 0.5))
            scores[rows] += idf * counts * (self._k1 + 1) / (counts + self._norm[rows])
        return scores


class Dense(Index):
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        super().__init__(chunks)
        self._embedder = embedder
        self._vectors = embedder.embed_documents([chunk.embedding_text() for chunk in chunks])

    def scores(self, query: str) -> np.ndarray:
        return self._vectors @ self._embedder.embed_query(query)


# --- scoring ---


def _places(hits: list[Hit]) -> list[tuple[str, int]]:
    return [(hit.chunk.source, hit.chunk.page) for hit in hits]


def first_hit_rank(places: list[tuple[str, int]], wanted: set[tuple[str, int]]) -> int | None:
    return next((rank for rank, place in enumerate(places, 1) if place in wanted), None)


def score_figure(prediction: str, gold: str) -> bool:
    """True when the answer's final number is the gold figure.

    It may be off by 0.5%, or by rounding at the gold figure's precision, and 12% matches 0.12.
    Years and citations are ignored. So is the sign, because filings print outflows in brackets.
    """
    text = YEAR_RE.sub(" ", _CITATION_RE.sub(" ", prediction))
    numbers = _NUMBER_RE.findall(text)
    if not numbers:
        return False
    digits = _NUMBER_RE.search(gold).group().replace(",", "")
    target, value = float(digits), float(numbers[-1].replace(",", ""))
    decimals = len(digits.partition(".")[2])
    rounding = 0.5 * 10**-decimals if decimals else 0.0
    allowed = max(target * 0.005, rounding, 1e-9) * (1 + 1e-9)
    return any(abs(value * scale - target) <= allowed for scale in (1, 100, 0.01))


def grade(row: dict, answer: Answer) -> dict:
    unanswerable = row.get("unanswerable", False)
    wanted = set() if unanswerable else evidence(row)
    cited = {_places(answer.hits)[number - 1] for number in answer.citations}
    figure = not unanswerable and bool(_FIGURE_RE.match(row["answer"].strip()))
    return {
        "prediction": answer.text,
        "correct": score_figure(answer.text, row["answer"]) if figure else None,
        "refused": NOT_FOUND.lower().rstrip(".") in answer.text.lower(),
        "cites_evidence": bool(cited & wanted),
        "warned": bool(not answer.citations or answer.invalid_citations or answer.unverified_numbers),
        "before_correction": answer.model_text,
    }


def _share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 3) if flags else None


def summarize_retrieval(records: list[dict], setting: str) -> dict:
    by_type = defaultdict(list)
    for record in records:
        if not record["unanswerable"]:
            by_type[record["type"]].append(record[setting])
    scored = [score for scores in by_type.values() for score in scores]
    summary = {
        f"page_hit@{k}": _share([bool(s["rank"] and s["rank"] <= k) for s in scored]) for k in CUTOFFS
    }
    summary["all_evidence_pages@6"] = _share([s["all_pages_in_top_6"] for s in scored])
    summary["mrr@10"] = round(sum(1 / s["rank"] for s in scored if s["rank"]) / max(len(scored), 1), 3)
    summary["page_hit@6_by_type"] = {
        name: _share([bool(s["rank"] and s["rank"] <= 6) for s in scores])
        for name, scores in sorted(by_type.items())
    }
    return summary


def summarize_answers(records: list[dict]) -> dict:
    answerable = [record for record in records if not record["unanswerable"]]
    figures = [record for record in answerable if record["correct"] is not None]
    wrong = [r for r in figures if not r["correct"] and not r["refused"]]
    return {
        "figure_questions": len(figures),
        "figure_accuracy": _share([r["correct"] for r in figures]),
        "questions_needing_a_reader": len(answerable) - len(figures),
        "arithmetic_corrected": sum(bool(r["before_correction"]) for r in answerable),
        "cites_an_evidence_page": _share([r["cites_evidence"] for r in answerable]),
        "answerable_but_refused": _share([r["refused"] for r in answerable]),
        "unanswerable_questions": len(records) - len(answerable),
        "unanswerable_refused": _share([r["refused"] for r in records if r["unanswerable"]]),
        # Whether the CLI's warnings separate wrong figures from right ones.
        "wrong_figures_with_warning": _share([r["warned"] for r in wrong]),
        "right_figures_with_warning": _share([r["warned"] for r in figures if r["correct"]]),
    }


def _versions() -> dict:
    """Package versions, because table detection changes between PyMuPDF releases."""
    found = {}
    for package in ("pymupdf", "sentence-transformers", "transformers", "torch"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--retriever", choices=["bm25", "dense"], default="dense")
    parser.add_argument("--answers", action="store_true", help="also run the configured LLM")
    parser.add_argument("--batch-size", type=int, default=8, help="lower it if memory runs out")
    parser.add_argument("--docs", type=int, help="only the N most-questioned filings, for a quick run")
    parser.add_argument("--unanswerable", type=int, default=20, help="refusal questions (default 20)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="parsing processes")
    parser.add_argument("--cache", type=Path, default=Path("data/financebench"))
    parser.add_argument("--out", type=Path, help="default: results/benchmark_<retriever>.json")
    args = parser.parse_args()

    settings = Settings.from_env()
    with fetch(QUESTIONS, args.cache).open(encoding="utf-8") as handle:
        rows = select_questions([json.loads(line) for line in handle], args.docs)
    names = sorted({row["doc_name"] for row in rows})

    chunks: list[Chunk] = []
    filings = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(read_filing, name, args.cache, settings) for name in names]
        for done, (name, job) in enumerate(zip(names, jobs), start=1):
            document, counts = job.result()
            pieces = chunk_document(document, settings.chunk_chars, settings.chunk_overlap)
            chunks.extend(pieces)
            filings[name] = {
                **counts,
                "chunks": len(pieces),
                "table_chunks": sum(chunk.kind == "table" for chunk in pieces),
                "ocr_chunks": sum(chunk.ocr for chunk in pieces),
                "skipped_pages": document.skipped_pages,
            }
            print(f"[{done}/{len(names)}] {name}: {filings[name]}", flush=True)
    figures = sum(filing["figures_in_pdf"] for filing in filings.values())
    lost = sum(filing["figures_lost"] for filing in filings.values())

    index: Index
    if args.retriever == "dense":
        index = Dense(chunks, SentenceTransformerEmbedder(settings.embed_model))
    else:
        index = BM25(chunks)

    questions = rows + (make_unanswerable(rows, args.unanswerable) if args.answers else [])
    records, shown = [], []
    for row in questions:
        unanswerable = row.get("unanswerable", False)
        wanted = set() if unanswerable else evidence(row)
        record = {
            "id": row["financebench_id"],
            "filing": row["doc_name"],
            "type": row["question_type"],
            "unanswerable": unanswerable,
            "evidence_pages": sorted(page for _, page in wanted),
        }
        within = index.search(row["question"], max(CUTOFFS), f"{row['doc_name']}.pdf")
        across = index.search(row["question"], max(CUTOFFS))
        for setting, hits in (("within_filing", within), ("across_all_filings", across)):
            places = _places(hits)
            record[setting] = {
                "rank": first_hit_rank(places, wanted),
                "all_pages_in_top_6": bool(wanted) and wanted <= set(places[:6]),
            }
        records.append(record)
        shown.append(within[: settings.top_k])

    if args.answers:
        prompts = [question_messages(row["question"], hits) for row, hits in zip(questions, shown)]
        texts = generate_all(build_llm(settings), prompts, settings.max_new_tokens, args.batch_size)
        for row, record, hits, text in zip(questions, records, shown, texts):
            record |= grade(row, to_answer(text, hits))

    report = {
        "benchmark": "FinanceBench open-source sample",
        "questions": len(rows),
        "filings": len(names),
        "retriever": settings.embed_model if args.retriever == "dense" else "BM25",
        "llm": " + ".join(filter(None, (settings.llm_model, settings.llm_adapter))) if args.answers else None,
        "settings": {
            "chunk_chars": settings.chunk_chars,
            "chunk_overlap": settings.chunk_overlap,
            "top_k": settings.top_k,
        },
        "versions": _versions(),
        "parsing": {
            "pages": sum(filing["pages"] for filing in filings.values()),
            "chunks": len(chunks),
            "figures_in_pdf_text": figures,
            "figures_kept": round(1 - lost / max(figures, 1), 5),
        },
        "retrieval": {
            setting: summarize_retrieval(records, setting)
            for setting in ("within_filing", "across_all_filings")
        },
        "answers": summarize_answers(records) if args.answers else None,
        "parsed_filings": filings,
        "records": records,
    }
    out = args.out or Path(f"results/benchmark_{args.retriever}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("retriever", "llm", "parsing", "retrieval", "answers")}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
