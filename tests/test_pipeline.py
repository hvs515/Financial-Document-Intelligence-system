"""Fast tests: no model downloads. Hashing embeddings and a scripted LLM stand in for the models."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest

from findoc import ingest
from findoc.arithmetic import redo
from findoc.benchmark import (
    BM25, Dense, InFile, evidence, first_hit_rank, grade, held_out_companies, make_unanswerable,
    parse_filing, score_figure,
)
from findoc.chunking import _split_prose, _split_table, chunk_document
from findoc.config import Settings
from findoc.finetune.evaluate import ask_for_format, is_correct, pick_examples, show_examples
from findoc.finetune.prepare import convert, work_out, write_answer
from findoc.llm import OpenAICompatibleLLM, generate_all
from findoc.models import Chunk, Document, Element, Hit
from findoc.pipeline import Pipeline
from findoc.qa import NOT_FOUND, answer_question, check_answer, extract_field, to_answer
from findoc.search import FileSearch, statements_for, strip_instructions
from findoc.statements import BALANCE, CASH_FLOW, INCOME, find_statements
from findoc.stores import FaissStore, QdrantStore

ROOT = Path(__file__).resolve().parents[1]


class HashEmbedder:
    dim = 256

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vector(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


class ScriptedLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[dict] = []

    def generate(self, messages: list[dict], max_new_tokens: int = 400) -> str:
        self.messages = messages
        return self.reply


def _hit(text: str, page: int = 1, source: str = "a.pdf") -> Hit:
    return Hit(Chunk(id=f"{source}{page}{text[:8]}", text=text, source=source, page=page), 1.0)


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> Path:
    spec = importlib.util.spec_from_file_location("make_sample", ROOT / "scripts" / "make_sample.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path_factory.mktemp("samples") / "northwind.pdf"
    module.build(path)
    return path


@pytest.fixture
def no_tesseract(monkeypatch):
    def missing(settings):
        raise ingest.OCRUnavailable("Tesseract was not found.")

    monkeypatch.setattr(ingest, "find_tesseract", missing)


# --- ingestion ---


def test_pdf_extracts_prose_and_table_and_reports_scanned_page(sample_pdf, no_tesseract):
    doc = ingest.load_document(sample_pdf, Settings())
    tables = [element for element in doc.elements if element.kind == "table"]
    assert len(tables) == 1
    assert "842.6" in tables[0].text and "Diluted earnings per share" in tables[0].text
    assert tables[0].page == 2
    prose = " ".join(element.text for element in doc.elements if element.kind == "text")
    assert "18.5%" in prose
    # The table's cells must not also be indexed as loose prose.
    assert "Diluted earnings per share" not in prose
    assert doc.skipped_pages == [3]


def test_scanned_page_is_routed_to_ocr(sample_pdf, monkeypatch):
    seen = []

    def fake_ocr(image, settings):
        seen.append(image.size)
        return "Total assets 1,204.7"

    monkeypatch.setattr(ingest, "ocr_image", fake_ocr)
    doc = ingest.load_document(sample_pdf, Settings())
    ocr_elements = [element for element in doc.elements if element.ocr]
    assert [element.page for element in ocr_elements] == [3]
    assert doc.skipped_pages == []
    assert len(seen) == 1  # the native-text pages never reach OCR


def test_real_tesseract_reads_scanned_page(sample_pdf):
    try:
        ingest.find_tesseract(Settings())
    except ingest.OCRUnavailable:
        pytest.skip("Tesseract is not installed")
    doc = ingest.load_document(sample_pdf, Settings())
    text = " ".join(element.text for element in doc.elements if element.ocr)
    assert "1,204.7" in text and "612.3" in text and "131.5" in text


def test_table_uses_its_own_first_row_as_header_and_heading_is_metadata(sample_pdf, no_tesseract):
    doc = ingest.load_document(sample_pdf, Settings())
    table = next(element for element in doc.elements if element.kind == "table")
    assert table.text.splitlines()[0] == "|(in millions, except per share)|FY2025|FY2024|"
    chunks = chunk_document(doc)
    table_chunk = next(chunk for chunk in chunks if chunk.kind == "table")
    assert table_chunk.section == "Consolidated Statements of Income"
    assert "Consolidated Statements of Income" not in [chunk.text.strip() for chunk in chunks]


def test_blank_page_is_not_reported_as_scanned(tmp_path, no_tesseract):
    import pymupdf

    path = tmp_path / "blank.pdf"
    pdf = pymupdf.open()
    pdf.new_page()
    pdf.save(path)
    pdf.close()
    doc = ingest.load_document(path, Settings())
    assert doc.elements == [] and doc.skipped_pages == []


def test_years_above_a_table_stay_with_its_figures(tmp_path):
    import pymupdf

    path = tmp_path / "statement.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((60, 90), "Consolidated Statements of Income", fontsize=11)
    page.insert_text((60, 112), "Years ended June 30", fontsize=10)
    page.insert_text((60, 126), "(in millions)", fontsize=10)
    for x, year in ((325, "2023"), (415, "2022")):
        page.insert_text((x, 126), year, fontsize=10)
    for index, row in enumerate((("Net sales", "14,694", "14,544"), ("Cost of sales", "11,969", "11,724"), ("Net income", "1,058", "815"))):
        for x, cell in zip((65, 325, 415), row):
            page.insert_text((x, 146 + 24 * index), cell, fontsize=10)
    for x in (60, 320, 410, 500):
        page.draw_line((x, 130), (x, 202))
    for y in (130, 154, 178, 202):
        page.draw_line((60, y), (500, y))
    pdf.save(path)
    pdf.close()

    chunks = chunk_document(ingest.load_document(path, Settings()))
    table = next(chunk for chunk in chunks if chunk.kind == "table")
    assert table.text.index("2023") < table.text.index("2022") < table.text.index("14,694")
    assert table.section == "Consolidated Statements of Income"


def test_table_is_rebuilt_from_words_when_detection_loses_a_figure():
    class Table:
        class header:
            external = False

        def to_markdown(self):
            return "|One Year|994,856|\n|---|---|\n|Two Years|Two Years|"

    def line(y, label, figure):
        return [(10, y, 60, y + 10, label, 0, 0, 0), (200, y, 240, y + 10, figure, 0, 0, 1)]

    words = line(0, "One", "994,856") + line(20, "Two", "4,331")
    assert ingest._table_text(Table(), words, []) == "One | 994,856\nTwo | 4,331"
    assert ingest._table_text(Table(), words[:2], []).startswith("|One Year|")  # nothing lost


def test_unstructured_reads_docx_tables(tmp_path):
    docx = pytest.importorskip("docx")
    pytest.importorskip("unstructured")
    path = tmp_path / "memo.docx"
    document = docx.Document()
    document.add_paragraph("Quarterly revenue commentary for the board of directors.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Metric", "Value"
    table.cell(1, 0).text, table.cell(1, 1).text = "Revenue", "42.5"
    document.save(path)
    doc = ingest.load_document(path, Settings())
    assert any(element.kind == "table" and "42.5" in element.text for element in doc.elements)
    assert any(element.kind == "text" and "commentary" in element.text for element in doc.elements)


def test_unsupported_type_is_rejected():
    with pytest.raises(ValueError):
        ingest.load_document(Path("report.xyz"), Settings())


# --- chunking ---


def test_chunks_never_span_pages_and_carry_sections():
    doc = Document(
        "a.pdf",
        [
            Element("text", "Item 7. Management's Discussion and Analysis", 1),
            Element("text", "Revenue grew.", 1),
            Element("text", "Costs fell.", 2),
        ],
    )
    chunks = chunk_document(doc)
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert not any("Revenue" in chunk.text and "Costs" in chunk.text for chunk in chunks)
    assert all(chunk.section.startswith("Item 7") for chunk in chunks)


def test_long_standard_headings_count_and_mentions_of_a_section_do_not():
    mda = "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations"
    mentions = [
        "Item 8 of this Annual Report has details.",
        "Note 13 (Pension and Postretirement Plans) for the service cost components of net periodic benefit costs.",
    ]
    texts = ["Item 6. [Reserved]", mda, "Net sales rose 3%.", *mentions, "Margins fell."]
    chunks = chunk_document(Document("a.pdf", [Element("text", text, 1) for text in texts]))
    assert chunks[-1].section == mda
    assert next(chunk for chunk in chunks if "Net sales" in chunk.text).section == mda


def test_prose_split_never_cuts_a_figure_and_covers_all_text():
    text = " ".join(f"Segment {i} revenue was $1,234.{i:02d} million." for i in range(100))
    pieces = _split_prose(text, 200, 40)
    assert all(len(piece) <= 200 for piece in pieces)
    joined = " ".join(pieces)
    for i in range(100):
        assert f"$1,234.{i:02d} million." in joined
    for piece in pieces:
        for number in re.findall(r"\d[\d,]*\.\d+", piece):
            assert re.fullmatch(r"1,234\.\d\d", number)


def test_prose_split_terminates_on_unbroken_text():
    pieces = _split_prose("x" * 5000, 200, 40)
    assert "".join(pieces).count("x") >= 5000


def test_oversized_table_repeats_header_in_every_part():
    header = "| Metric | FY25 |\n| --- | --- |"
    rows = "\n".join(f"| Row {i} | {i} |" for i in range(200))
    parts = _split_table(f"{header}\n{rows}", 300)
    assert len(parts) > 1
    assert all(part.startswith(header) for part in parts)
    assert sum(part.count("| Row ") for part in parts) == 200

    labels = "(in millions) | 2023 | 2022"
    parts = _split_table(f"{labels}\n{header}\n{rows}", 300)
    assert len(parts) > 1 and all(part.startswith(f"{labels}\n{header}") for part in parts)

    nil = _split_table("\n".join(["Total | 5", "- | -", *(f"Row {i} | {i}" for i in range(100))]), 300)
    assert all(len(part) <= 300 for part in nil)  # a row of dashes is data, not a header to repeat


# --- stores share one contract ---


@pytest.fixture(params=["faiss", "qdrant"])
def store(request, tmp_path):
    if request.param == "faiss":
        instance = FaissStore(tmp_path / "faiss", 3)
    else:
        pytest.importorskip("qdrant_client")
        instance = QdrantStore(3, "test", path=tmp_path / "qdrant")
    yield instance
    instance.close()


def _chunks(source: str, count: int) -> list[Chunk]:
    return [Chunk(id=f"{source}-{i}", text=f"{source} {i}", source=source, page=i + 1) for i in range(count)]


def test_store_search_ranks_filters_and_replaces(store):
    a = np.array([[1, 0, 0], [0.9, 0.436, 0]], dtype=np.float32)
    b = np.array([[0, 1, 0]], dtype=np.float32)
    store.replace_source("a.pdf", _chunks("a.pdf", 2), a)
    store.replace_source("b.pdf", _chunks("b.pdf", 1), b)

    query = np.array([1, 0, 0], dtype=np.float32)
    assert [hit.chunk.id for hit in store.search(query, 2)] == ["a.pdf-0", "a.pdf-1"]
    assert [hit.chunk.source for hit in store.search(query, 5, source="b.pdf")] == ["b.pdf"]
    assert store.sources() == {"a.pdf": 2, "b.pdf": 1}

    store.replace_source("a.pdf", _chunks("a.pdf", 1), a[:1])
    assert store.sources() == {"a.pdf": 1, "b.pdf": 1}
    store.replace_source("a.pdf", [], np.empty((0, 3), dtype=np.float32))
    assert store.sources() == {"b.pdf": 1}


def test_faiss_persists_across_reopen_and_rejects_wrong_dimension(tmp_path):
    store = FaissStore(tmp_path, 3)
    store.replace_source("a.pdf", _chunks("a.pdf", 1), np.array([[1, 0, 0]], dtype=np.float32))
    reopened = FaissStore(tmp_path, 3)
    assert reopened.search(np.array([1, 0, 0], dtype=np.float32), 1)[0].chunk.text == "a.pdf 0"
    with pytest.raises(ValueError):
        FaissStore(tmp_path, 4)


# --- search within a file ---


def _page(page: int, text: str, kind: str = "text", section: str = "") -> Chunk:
    return Chunk(id=f"{page}{kind}{text[:20]}", text=text, source="a.pdf", page=page, kind=kind, section=section)


@pytest.fixture
def filing() -> list[Chunk]:
    income = "|Net revenue|900|\n|Provision for income taxes|20|\n|Net income|80|\n|Diluted earnings per share|1.1|"
    return [
        _page(1, "Consolidated Balance Sheets 4\nConsolidated Statements of Cash Flows 6"),
        _page(2, "Analysis of Consolidated Statements of Income\nRevenue grew on higher prices.",
              section="Item 7. Management's Discussion and Analysis"),
        _page(2, income, "table", "Item 7. Management's Discussion and Analysis"),
        _page(3, income, "table", "Consolidated Statements of Operations"),
        # A balance sheet over two pages, with the non-breaking spaces some PDFs use.
        _page(4, "|Total\xa0current\xa0assets|500|\n|Total\xa0assets|900|", "table", "Consolidated Balance Sheets"),
        _page(5, "|Total current liabilities|300|\n|Total stockholders’ equity|400|", "table", "Consolidated Balance Sheets"),
        # A title that the PDF broke apart.
        _page(6, "Example Company\nConsolidated Statement of Cash Flow s"),
        _page(6, "|Net cash from operating activities|90|\n|Purchases of property, plant and equipment|(40)|\n"
                 "|Net cash used in investing activities|(35)|\n|Net cash used in financing activities|(10)|", "table"),
        *[_page(7, f"The capital of the joint venture is discussed in paragraph {n}.") for n in range(5)],
    ]


def test_statement_pages_are_told_from_pages_that_mention_them(filing):
    assert find_statements(filing) == {INCOME: [3], BALANCE: [4, 5], CASH_FLOW: [6]}
    assert find_statements([]) == {INCOME: [], BALANCE: [], CASH_FLOW: []}


@pytest.mark.parametrize("question, statements", [
    ("What was the capex?", [CASH_FLOW]),
    ("Is the quick ratio healthy?", [BALANCE]),
    ("What is the inventory turnover ratio?", [BALANCE, INCOME]),
    ("Going by the balance sheet, what was net income?", [BALANCE]),  # a named statement comes first
    ("Who is the new chief executive?", []),
])
def test_questions_open_the_statements_they_need(question, statements):
    assert sorted(statements_for(question)[0]) == sorted(statements)


def test_instructions_about_the_answer_are_ignored_in_a_search():
    question = "Assume you are an analyst. What was the capex in FY2018? Round to two decimals."
    assert strip_instructions(question).split() == "What was the capex in FY2018?".split()
    assert strip_instructions("Please round it.") == "Please round it."


def test_search_finds_a_statement_that_shares_no_word_with_the_question(filing):
    assert FileSearch(filing).search("What was the capex?", 3)[0].chunk.page == 6
    # Vectors change the ranking of the rest, but not which statements are opened.
    vectors = np.array([float(chunk.page == 1) for chunk in filing])
    assert [hit.chunk.page for hit in FileSearch(filing).search("What was the capex?", 2, vectors)] == [6, 1]


def test_questions_about_reasons_open_the_commentary(filing):
    pages = [hit.chunk.page for hit in FileSearch(filing).search("What drove revenue?", 3)]
    assert pages == [3, 2, 2] and FileSearch([]).search("What drove revenue?", 3) == []


def test_no_page_crowds_out_the_others(filing):
    pages = [hit.chunk.page for hit in FileSearch(filing).search("capital of the joint venture", 6)]
    assert pages.count(7) == 2


def test_pipeline_searches_a_single_file_in_full_and_several_by_vector(tmp_path, filing):
    pipeline = Pipeline(Settings(data_dir=tmp_path), embedder=HashEmbedder(), llm=ScriptedLLM(""))

    def store(source, chunks):
        chunks = [Chunk(**{**chunk.to_dict(), "source": source}) for chunk in chunks]
        vectors = pipeline.embedder.embed_documents([chunk.embedding_text() for chunk in chunks])
        pipeline.store.replace_source(source, chunks, vectors)

    store("a.pdf", filing)
    assert pipeline.search("What was the capex?")[0].chunk.page == 6
    store("b.pdf", [_page(1, "What was the capex?")])
    assert pipeline.search("What was the capex?")[0].chunk.source == "b.pdf"
    assert pipeline.search("What was the capex?", source="a.pdf")[0].chunk.page == 6


# --- answers ---


def test_grounding_check_treats_formatting_differences_as_the_same_number():
    hits = [_hit("Total assets were 1,204.70 million in 2025.")]
    valid, invalid, unverified = check_answer("Assets were 1204.7 million in 2025 [1].", hits)
    assert (valid, invalid, unverified) == ([1], [], [])


def test_grounding_check_flags_invented_numbers_and_bad_citations():
    hits = [_hit("Revenue was 842.6 million.")]
    valid, invalid, unverified = check_answer("Revenue was 900.1 million [1][7].", hits)
    assert valid == [1] and invalid == [7] and unverified == ["900.1"]


def test_grounding_check_flags_a_real_number_cited_to_the_wrong_excerpt():
    hits = [_hit("Total liabilities 612.3 587.9", 3), _hit("Net income 84.1", 2)]
    assert check_answer("Liabilities were 587.9 [2].", hits)[2] == ["587.9"]
    assert check_answer("Liabilities were 587.9 [1].", hits)[2] == []
    assert check_answer("Liabilities were 587.9.", hits)[2] == []  # uncited: any excerpt counts


def test_answer_without_hits_does_not_call_the_model():
    llm = ScriptedLLM("should not be used")
    answer = answer_question(llm, "What was revenue?", [])
    assert answer.text == NOT_FOUND and llm.messages == []


def test_prompt_numbers_excerpts_and_labels_pages_and_ocr():
    hit = _hit("Revenue was 5.", page=9)
    hit.chunk.ocr = True
    llm = ScriptedLLM("Revenue was 5 [1].")
    answer_question(llm, "What was revenue?", [hit])
    assert "[1] (a.pdf, page 9, OCR, may contain errors)" in llm.messages[1]["content"]


@pytest.mark.parametrize(
    "reply, status, value, page",
    [
        ('{"value": "842.6", "unit": "millions", "period": "FY2025", "excerpt": 2}', "ok", "842.6", 2),
        ('Sure! {"value": "999.9", "unit": null, "period": null, "excerpt": 2}', "unverified", "999.9", 2),
        ('{"value": "842.6", "excerpt": 9}', "bad_citation", "842.6", None),
        ('{"value": null, "excerpt": null}', "not_found", None, None),
        ("no json here", "unparseable", None, None),
    ],
)
def test_extract_field_statuses(reply, status, value, page):
    hits = [_hit("Unrelated.", 1), _hit("Total revenue 842.6", 2)]
    result = extract_field(ScriptedLLM(reply), "total revenue", hits)
    assert (result["status"], result["value"], result["page"]) == (status, value, page)


def test_openai_backend_sends_a_deterministic_request():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": " hi "}}]})

    client = httpx.Client(base_url="http://test/v1", transport=httpx.MockTransport(handler))
    llm = OpenAICompatibleLLM("http://test/v1", "qwen", client=client)
    assert llm.generate([{"role": "user", "content": "x"}], max_new_tokens=5) == "hi"
    assert captured["temperature"] == 0 and captured["max_tokens"] == 5


def test_batched_generation_returns_answers_in_the_order_asked():
    class BatchLLM:
        def __init__(self):
            self.sizes = []

        def count_tokens(self, messages):
            return len(messages[0]["content"])

        def generate_batch(self, batch, max_new_tokens):
            self.sizes.append(len(batch))
            return [messages[0]["content"].upper() for messages in batch]

    prompts = [[{"role": "user", "content": text}] for text in ("bb", "a", "dddd", "ccc", "eeeee")]
    llm = BatchLLM()
    assert generate_all(llm, prompts, 5, batch_size=2) == ["BB", "A", "DDDD", "CCC", "EEEEE"]
    assert llm.sizes == [2, 2, 1]
    llm = BatchLLM()
    assert generate_all(llm, prompts, 1, batch_size=2) == ["BB", "A", "DDDD", "CCC", "EEEEE"]
    assert llm.sizes == [2, 3]  # the three shortest take up no more room than the two longest
    assert generate_all(ScriptedLLM("same"), prompts[:2], 5) == ["same", "same"]  # no batch support


def test_pipeline_end_to_end_with_stub_models(sample_pdf, tmp_path, no_tesseract):
    settings = Settings(data_dir=tmp_path)
    llm = ScriptedLLM("Net income was 84.1 million [1].")
    pipeline = Pipeline(settings, embedder=HashEmbedder(), llm=llm)
    reports = pipeline.ingest([sample_pdf])
    assert reports[0].tables == 1 and reports[0].skipped_pages == [3]

    answer = pipeline.ask("net income diluted earnings per share")
    assert answer.hits[0].chunk.kind == "table" and answer.hits[0].chunk.page == 2
    assert answer.citations == [1] and answer.unverified_numbers == []

    # Re-ingesting replaces the document instead of duplicating it.
    pipeline.ingest([sample_pdf])
    assert pipeline.store.sources() == {sample_pdf.name: reports[0].chunks}


# --- fine-tuning data and scoring ---


def _finqa_row(question: str, program: str, result: float, answer: str, text: str = "Context.") -> dict:
    qa = {"question": question, "program": program, "exe_ans": result, "answer": answer}
    return {"pre_text": [text], "table": [["", "2018"], ["revenue", "15"]], "post_text": ["."], "qa": qa}


def test_finqa_programs_become_written_arithmetic():
    assert work_out("subtract(959.2, 991.1), divide(#0, 991.1)") == (
        "959.2 - 991.1 = -31.9; -31.9 / 991.1 = -0.03219", pytest.approx(-0.032187, abs=1e-6),
    )
    assert work_out("subtract(5, -3), multiply(#0, const_100)")[0] == "5 - (-3) = 8; 8 * 100 = 800"
    assert work_out("multiply(200, 12.5%)") == ("200 * 12.5% = 25", 25.0)
    for unusable in ("table_average(net income ( loss ), none)", "greater(3, 2)", "divide(1, const_0)", "add(#4, 1)"):
        assert work_out(unusable) is None


@pytest.mark.parametrize("written, redone", [
    ("47162 / 83659 = 0.5594, so the answer is 55.94% [1].",
     "47162 / 83659 = 0.5637, so the answer is 56.37% [1]."),
    # A corrected result is carried into the steps that use it.
    ("6569200 * 4.55 = 29847580; 29847580 / 1000000 = 2.985, so the answer is 2.985 [1].",
     "6569200 * 4.55 = 29889860; 29889860 / 1000000 = 29.89, so the answer is 29.89 [1]."),
    ("7 / 5 = 1, so the answer is 1 [1].", "7 / 5 = 1.4, so the answer is 1.4 [1]."),
    ("0.25 * 100 = 29%, so the answer is 29% [1].", "0.25 * 100 = 25%, so the answer is 25% [1]."),
    ("12.5% - 10% = 3%, so the answer is 3% [1].", "12.5% - 10% = 2.5%, so the answer is 2.5% [1]."),
])
def test_redo_corrects_written_arithmetic(written, redone):
    assert redo(written)[0] == redone


@pytest.mark.parametrize("text", [
    "15 - 12 = 3; 3 / 12 = 0.25, so the answer is 25% [1].",
    "3 / 7 = 0.43, so the answer is 43% [1].",  # right to the precision it shows
    "1.8 * 64.2 = 115.56, so the answer is 115.56 [1].",
    "173 / 503 = 0.344; 0.344 * 100 = 34.4%, so the answer is 34.4% [1].",
    "Revenue rose from 12 to 15, which is 26% [1].",  # not in the fixed form
    "19 / 19 + 57 = 0.25, so the answer is 25% [1].",
    "10 / 4 = 2.6, so the answer is 99 [1].",  # not the result of its own working
    "10 / 0 = 5, so the answer is 5 [1].",
    NOT_FOUND,
])
def test_redo_leaves_everything_else_alone(text):
    assert redo(text)[0] == text


def test_the_prompted_format_is_one_the_calculator_reads():
    plain = {"messages": [{"role": "system", "content": "Rules:"}, {"role": "user", "content": "?"}]}
    prompted = ask_for_format(plain)["messages"]
    examples = re.findall(r'"([^"]+)"', prompted[0]["content"])
    assert len(examples) == 2
    for text in examples:
        redone, figures = redo(text)
        assert redone == text and figures
    assert prompted[1] == plain["messages"][1] and plain["messages"][0]["content"] == "Rules:"


def test_worked_examples_go_before_the_question():
    def row(question, answer):
        roles = (("system", "Rules:"), ("user", question), ("assistant", answer))
        return {"messages": [{"role": role, "content": text} for role, text in roles], "gold": answer}

    rows = [row("long " * 999, "1"), row("a", "2"), row("b", NOT_FOUND), row("c", "3"), row("d", NOT_FOUND), row("e", "4")]
    shown = pick_examples(rows, calculations=2)
    assert [r["gold"] for r in shown] == ["2", "3", NOT_FOUND]
    texts = [message["content"] for message in show_examples(row("q", "5"), shown)["messages"]]
    assert texts == ["Rules:", "a", "2", "c", "3", "b", NOT_FOUND, "q", "5"]


def test_answers_are_recalculated_before_they_are_checked():
    hits = [_hit("Long-term debt 47,162. Total obligations 83,659.")]
    answer = to_answer("47162 / 83659 = 0.5594, so the answer is 55.94% [1].", hits)
    assert "56.37%" in answer.text and "55.94%" in answer.model_text and answer.citations == [1]
    # A calculated number needs no source, but each figure behind it does.
    assert answer.unverified_numbers == []
    assert to_answer("47162 / 99 = 476.4, so the answer is 476.4 [1].", hits).unverified_numbers == ["99"]
    assert to_answer("10 - 5 = 5, so the answer is 5 [1].", hits).unverified_numbers == ["10", "5"]
    assert to_answer("10 / 4 = 2.6, so the answer is 99 [1].", hits).unverified_numbers == ["10", "2.6", "4", "99"]


def test_training_answers_show_their_working_and_distrust_bad_labels():
    def answer(program, result, written):
        return write_answer({"program": program, "exe_ans": result, "answer": written})

    growth = "subtract(15, 12), divide(#0, 12)"
    assert answer(growth, 0.25, "25%") == "15 - 12 = 3; 3 / 12 = 0.25, so the answer is 25% [1]."
    assert answer(f"{growth}, multiply(#1, const_100)", 25.0, "25%").endswith("the answer is 25% [1].")
    assert answer("divide(7, 2)", 3.5, "3.5").endswith("the answer is 3.5 [1].")
    assert answer(growth, 0.25, "56.25%") is None  # the annotator disagrees with the calculation
    assert answer(growth, 0.5, "") is None  # so does FinQA's own result
    assert answer("greater(3, 2)", "yes", "yes") is None


def test_convert_uses_the_production_prompt_and_adds_refusals():
    rows = [_finqa_row(f"question {i}?", f"add({i}, 1)", i + 1.0, str(i + 1), f"context {i}") for i in range(20)]
    examples = convert(rows, negatives=0.25)
    assert len(examples) == 25
    refusals = [e for e in examples if e["gold"] == NOT_FOUND]
    assert len(refusals) == 5
    for example in refusals:
        assert example["messages"][-1]["content"] == NOT_FOUND
        user = example["messages"][1]["content"]
        number = re.search(r"question (\d+)\?", user).group(1)
        assert f"context {number}\n" not in user  # the evidence really is absent
    answered = next(e for e in examples if e["gold"] != NOT_FOUND)
    assert answered["messages"][0]["role"] == "system"
    assert "||2018|\n|---|---|\n|revenue|15|" in answered["messages"][1]["content"]
    assert is_correct(answered["messages"][-1]["content"], answered["gold"])


def test_training_skips_unchecked_rows_but_the_test_set_keeps_them():
    rows = [_finqa_row("a?", "add(1, 1)", 2.0, "2"), _finqa_row("b?", "table_max(revenue, none)", 15.0, "15")]
    assert [example["gold"] for example in convert(rows)] == ["2.0"]
    assert sorted(example["gold"] for example in convert(rows, keep_all=True)) == ["15.0", "2.0"]


@pytest.mark.parametrize(
    "prediction, gold, expected",
    [
        ("The interest expense was $3.8 million [1]", "3.8 [1]", True),
        ("12.0% [1]", "0.12 [1]", True),
        ("1,204.7", "1204.7 [1]", True),
        ("3.9", "3.8 [1]", False),
        ("It was 3.8 in one year. It then rose to 9.0 [1].", "3.8 [1]", False),  # the last sentence decides
        ("3.8 + 5.2 = 9, so the answer is 9 [1].", "3.8", False),  # the working doesn't count
        ("18.75% of the loans exceed a 90% ratio [1].", "0.1875", True),  # any figure in the result does
        ("It fell 2.91% from 2010 to 2011 [1].", "-0.0291", True),  # years don't count
        ("It was 10.84% as of December 31, 2010 [1].", "0.1084", True),
        ("It was 10.84% as of December 31, 2010 [1].", "31", False),
        ("26 / 217 = 11.98%\nSo the share at December 31, 2010 is [5].", "0.1198", True),  # a slip in citing
        ("The plan ends in 2011 [1].", "2011.0", True),  # unless the answer is a year
        ("199 / 1037 = 0.1919, so the answer is 0.1919 [1].", "0.1919", True),  # not the year 1919
        ("The ratio in FY2011 was 0.2027%.", "0.00203", True),
        ("no figure here", "3.8 [1]", False),
        ("yes, it did [1]", "yes [1]", True),
        ("no [1]", "yes [1]", False),
        ("57.7 < 68.9, so the answer is yes [1].", "yes", True),
        (NOT_FOUND, NOT_FOUND, True),
        ("3.8", NOT_FOUND, False),
    ],
)
def test_is_correct(prediction, gold, expected):
    assert is_correct(prediction, gold) is expected


def test_training_masks_the_prompt_and_drops_oversized_examples():
    pytest.importorskip("peft")
    from findoc.finetune.train import PadCollator, encode_example

    class Tokenizer:
        eos_token = "<e>"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return " ".join(message["content"] for message in messages)

        def __call__(self, text, add_special_tokens):
            return {"input_ids": list(range(len(text.split())))}

    messages = [{"role": "user", "content": "a b c"}, {"role": "assistant", "content": "d e"}]
    encoded = encode_example(Tokenizer(), messages, 100)
    assert encoded["labels"][:3] == [-100, -100, -100]
    assert all(label != -100 for label in encoded["labels"][3:])
    assert encode_example(Tokenizer(), messages, 3) is None

    shorter = {key: value[1:] for key, value in encoded.items()}
    batch = PadCollator(0)([encoded, shorter])
    assert batch["input_ids"].shape == (2, len(encoded["input_ids"]))
    assert batch["attention_mask"][1].tolist() == [0] + shorter["attention_mask"]
    # Labels keep the answer and the prompt token just before it, which predicts its first token.
    answer = [label for label in encoded["labels"] if label != -100]
    assert batch["labels"].tolist() == [[-100, *answer]] * 2
    assert batch["logits_to_keep"] == len(answer) + 1


# --- benchmark on real filings ---


def _question(company: str, doc: str, question: str, page: int = 59) -> dict:
    proof = [{"doc_name": doc, "evidence_page_num": page}]
    return {"company": company, "doc_name": doc, "question": question, "evidence": proof}


def test_evidence_pages_are_converted_to_the_page_numbers_chunks_use():
    wanted = evidence(_question("3M", "3M_2018_10K", "What is 3M's capex?", page=59))
    assert wanted == {("3M_2018_10K.pdf", 60)}
    assert first_hit_rank([("3M_2018_10K.pdf", 59), ("3M_2018_10K.pdf", 60)], wanted) == 2
    assert first_hit_rank([("3M_2017_10K.pdf", 60)], wanted) is None  # right page, wrong filing


def test_unanswerable_questions_name_a_company_the_filing_is_not_about():
    rows = [
        _question("3M", "3M_2018_10K", "What is 3M's capex?"),
        _question("Nike", "NIKE_2019_10K", "What are Nike's current assets?"),
        _question("Nike", "NIKE_2019_10K", "Did inventories fall?"),  # any filing might answer this
    ]
    made = make_unanswerable(rows, 10)
    assert [(row["company"], row["doc_name"]) for row in made] == [
        ("3M", "NIKE_2019_10K"), ("Nike", "3M_2018_10K"),
    ]


def test_a_parsed_filing_is_reused_until_its_settings_change(sample_pdf, tmp_path, monkeypatch, no_tesseract):
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "filing.pdf").write_bytes(sample_pdf.read_bytes())
    document = parse_filing("filing", tmp_path, Settings())
    parsed_again = []
    monkeypatch.setattr(ingest, "load_document", lambda path, settings: parsed_again.append(path) or document)
    assert parse_filing("filing", tmp_path, Settings()) == document and not parsed_again
    parse_filing("filing", tmp_path, Settings(ocr_dpi=99))
    assert len(parsed_again) == 1


def test_bm25_ranks_matching_text_first_and_can_be_limited_to_one_file():
    texts = [("a.pdf", "capital expenditures 1,577"), ("a.pdf", "legal matters"), ("b.pdf", "capital expenditures")]
    index = BM25([Chunk(id=str(i), text=text, source=source, page=i + 1) for i, (source, text) in enumerate(texts)])
    assert index.search("capital expenditures of 1,577", 3)[0].chunk.page == 1
    assert [hit.chunk.page for hit in index.search("capital expenditures", 5, "b.pdf")] == [3]


def test_benchmark_uses_the_search_of_the_pipeline_within_a_file(filing):
    for across in (BM25(filing), Dense(filing, HashEmbedder())):
        index = InFile(filing, across)
        assert index.search("What was the capex?", 3, "a.pdf")[0].chunk.page == 6
        assert index.search("joint venture", 3) == across.search("joint venture", 3)


def test_half_of_the_companies_are_held_out():
    rows = [{"company": name} for name in ("Delta", "alpha", "Beta", "Gamma", "Beta")]
    assert held_out_companies(rows) == {"beta", "gamma"}


@pytest.mark.parametrize(
    "prediction, gold, expected",
    [
        ("Capital expenditure was $1,577 million in FY2018 [2].", "$1577.00", True),  # the year isn't the answer
        ("It was $1,373 million [2].", "$1577.00", False),
        ("The ratio is 24.3", "24.26", True),
        ("ROA was 1.43%", "0.01", True),  # rounds to the gold figure
        ("ROA was 2.1%", "0.01", False),
        ("The ratio was 0.1919 in FY2019", "0.19", True),  # 1919 here isn't a year
        ("The margin was 0.654", "65.4%", True),
        ("The change was (3.7) days", "-3.7", True),
        ("Restructuring costs were 0 [1]", "0", True),
        ("Restructuring costs were 0.4 [1]", "0", False),
        (NOT_FOUND, "$1577.00", False),
    ],
)
def test_score_figure(prediction, gold, expected):
    assert score_figure(prediction, gold) is expected


def test_grade_separates_right_answers_right_pages_and_refusals():
    row = {**_question("3M", "3M_2018_10K", "What is 3M's capex?", page=0), "answer": "$1577.00"}
    hits = [_hit("Purchases of PP&E 1,577", 1, "3M_2018_10K.pdf"), _hit("Dividends 3,193", 2, "3M_2018_10K.pdf")]

    right = grade(row, to_answer("Capex was $1,577 million [1].", hits))
    assert right["correct"] and right["cites_evidence"] and not right["warned"]
    wrong = grade(row, to_answer("Capex was $3,193 million [1].", hits))  # a real figure, wrongly cited
    assert not wrong["correct"] and wrong["cites_evidence"] and wrong["warned"]
    refusal = grade({**row, "unanswerable": True}, to_answer(NOT_FOUND, hits))
    assert refusal["refused"] and refusal["correct"] is None and not refusal["cites_evidence"]
    assert grade({**row, "answer": "Yes, it is."}, to_answer("Yes [1].", hits))["correct"] is None
