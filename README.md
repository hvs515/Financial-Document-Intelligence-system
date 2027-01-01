# findoc: Financial Document Intelligence

Ask questions of financial documents and get answers that cite the page they came from, or pull key figures out as JSON. Runs locally with open models.

| Component | Technology | Where |
|---|---|---|
| Document ingestion | PyMuPDF, Unstructured | `src/findoc/ingest.py`, `chunking.py` |
| OCR | Tesseract | `src/findoc/ingest.py` |
| LLM | Qwen or Llama, local or over an OpenAI-compatible server | `src/findoc/llm.py`, `qa.py` |
| Fine-tuning | Hugging Face, PEFT, LoRA/QLoRA | `src/findoc/finetune/` |
| Retrieval | FAISS or Qdrant, BGE embeddings | `src/findoc/stores.py`, `embedding.py` |

## How it works

```
file -> parse (PDF text and tables, OCR for scans) -> one-page chunks -> embeddings -> vector store
question -> top excerpts -> LLM -> answer with [n] citations -> checks -> warnings
```

Design choices made for financial documents:

- **Chunks never cross a page**, so a citation names an exact page.
- **Tables keep their headers.** The years above a table stay attached to its figures. A table too big for one chunk is split by row, with the headers repeated.
- **Figures aren't dropped silently.** If table detection misses a cell, the table is rebuilt from the position of its words.
- **Unreadable pages are reported.** A scanned page that can't be read is listed as not indexed, and `ingest` exits with code 2.
- **Answers are checked.** Numbers must appear in the excerpts the answer cites, otherwise the CLI warns. This catches some errors, not all: it can't catch the right number from the wrong row of a cited table.
- **Training uses the production prompt**, because both import it from `qa.py`.

## Results on real filings

Measured on the open-source sample of [FinanceBench](https://github.com/patronus-ai/financebench): 150 questions on 84 public company filings (12,013 pages), with answers and evidence pages chosen by people. It is a hard test: its authors report that GPT-4-Turbo with a retrieval system [failed on 81% of a 150-question sample](https://arxiv.org/abs/2311.11944).

**Retrieval.** How often a page holding the evidence is found:

| Retriever | Search in | Top 1 | Top 6 | MRR@10 |
|---|---|---|---|---|
| BM25 keyword baseline | The right filing | 11% | 28% | 0.17 |
| BM25 keyword baseline | All 84 filings | 6% | 13% | 0.08 |

With 150 questions, each percentage is accurate to about ±7 points. Keyword search does worst on the 50 questions that ask for a calculated metric: 10% in the top 6 of the right filing, against 52% for the 50 written about a specific filing. Terms like "days payable outstanding" rarely appear in the statements that hold their inputs.

BGE, the retriever this project uses by default, and the LLM's answers **haven't been measured on this set yet**. The [Colab notebook](notebooks/finetune_colab.ipynb) measures both.

**Parsing.** None of the 481,460 numbers in the filings' text are lost in parsing. This test also exposed three faults, all fixed since:

| On the 168 evidence pages | Before | After |
|---|---|---|
| Tables of figures with no year attached | 50 of 149 | 7 of 149 |
| Pages where a year was lost | 21 | 0 |
| Numbers lost | 76 of 12,576 | 0 |

The third fault gave the Management's Discussion section the wrong label in 38 of the 64 10-Ks, usually that of Item 6, because its standard heading was longer than the code allowed. These fixes were made using the same filings, so the parsing figures aren't an independent test.

Reproduce the baseline with `python -m findoc.benchmark --retriever bm25`. The first run takes about an hour on two CPU cores. Per-question results are in [results/benchmark_bm25.json](results/benchmark_bm25.json).

## Setup

Requires Python 3.10+. On Windows, keep the virtual environment on a short path, because the install can exceed the Windows path limit.

```bash
git clone https://github.com/hvs515/Financial-Document-Intelligence-system.git
cd Financial-Document-Intelligence-system
python -m venv ~/.venvs/findoc
source ~/.venvs/findoc/Scripts/activate    # Linux and macOS: source ~/.venvs/findoc/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[llm,finetune,qdrant,office,dev]"
```

On Windows, run these in Git Bash. The `torch` line installs CPU-only PyTorch, so skip it on a GPU machine.

For scanned documents, install Tesseract. On Windows:

```bash
winget install --id UB-Mannheim.TesseractOCR --exact
```

## Usage

```bash
python scripts/make_sample.py
findoc ingest samples
findoc sources
findoc search "net income"
findoc ask "What was net income in FY2025?"
findoc extract northwind_annual_report.pdf --out fields.json
```

Use `findoc --store qdrant ...` for Qdrant. Each store has its own index, so ingest into the one you plan to query.

Settings come from `FINDOC_*` environment variables (see `src/findoc/config.py`):

| Goal | Variables |
|---|---|
| Use a larger model | `FINDOC_LLM_MODEL=Qwen/Qwen2.5-7B-Instruct` |
| Use a trained adapter | `FINDOC_LLM_ADAPTER=outputs/qwen-finqa` |
| Use Ollama, vLLM or a llama.cpp server | `FINDOC_LLM_BACKEND=openai`, `FINDOC_LLM_BASE_URL`, `FINDOC_LLM_MODEL` |
| Use a Qdrant server | `FINDOC_STORE=qdrant`, `FINDOC_QDRANT_URL` |

Llama models also work, but Meta gates them on Hugging Face, so accept the license there first.

## Fine-tuning

QLoRA needs a CUDA GPU. Without one, [run the notebook in Colab](https://colab.research.google.com/github/hvs515/Financial-Document-Intelligence-system/blob/main/notebooks/finetune_colab.ipynb). It uses Qwen2.5-3B, which fits a free T4. For Qwen2.5-7B on a larger GPU, run the commands below. The first line adds `bitsandbytes`, which the setup above leaves out.

```bash
python -m pip install -e ".[qlora]"
python -m findoc.finetune.prepare --out data/finetune --negatives 0.1
python -m findoc.finetune.train --mode qlora --train data/finetune/train.jsonl --eval data/finetune/valid.jsonl --output outputs/qwen-finqa
python -m findoc.finetune.evaluate --load-in-4bit --model Qwen/Qwen2.5-7B-Instruct --adapter outputs/qwen-finqa --test data/finetune/test.jsonl
```

Keep an adapter only if `evaluate` shows it beating the base model on accuracy, refusal rate and citation rate.

Training data is [FinQA](https://github.com/czyssrs/FinQA) (MIT license). Training answers show their calculation, as the prompt asks. An example is used only if its calculation reproduces FinQA's result and agrees with the annotator's answer, which leaves 88% of the training set. The test set keeps every question.

At the default 2,048-token limit, 98.2% of a 1,500-example sample fits. Longer examples are dropped, not truncated.

## Tests

```bash
python -m pytest
```

## Current status

Parsing and keyword retrieval are measured on real filings, above. Everything else has been tried only on a 3-page fictional sample, on CPU, with Qwen 1.5B.

| Area | Status |
|---|---|
| PDF text and tables | Measured on 84 real filings |
| BGE retrieval and LLM answers on real filings | **Not measured yet** |
| OCR | Read 42 image-only pages in the real filings, though its accuracy isn't scored; not tried on a noisy scan |
| `.docx` through Unstructured | Works in a test; `.html`, `.txt`, `.md` and `.eml` are wired up but untested |
| FAISS and Qdrant | Both work |
| LoRA training | 2-step run on CPU completes and saves an adapter; that proves the code runs, not that it helps |
| Adapter loading and evaluation | Runs on CPU, but on too few examples to say anything about quality |
| QLoRA and the Colab notebook | **Not run yet**, as they need a GPU |
| Qwen 7B and Llama | **Not run** |
| OpenAI-compatible backend | Tested only against a mocked server |

Known problems:

- **Wrong figures are possible.** Qwen 1.5B answered one question with the prior-year column and a wrong citation. Don't rely on answers without checking the cited page.
- **Citations aren't reliable.** Qwen 1.5B sometimes leaves them out, and the CLI warns when it does.
- **Table layout is rough.** When a table's labels sit above it, its first row of figures is treated as the header row, and currency signs often get their own column.
- **Parsing is slow.** A 250-page 10-K takes about two minutes, mostly to find tables.
- **Sections** are found with a regex written for 10-K-style headings.
