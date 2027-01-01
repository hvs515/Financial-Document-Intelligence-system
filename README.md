# findoc: Financial Document Intelligence

Ask questions of financial documents and get answers that cite the page they came from, or pull key figures out as JSON. Runs locally with open models.

This is a working prototype, measured on 84 real company filings. It isn't accurate enough to rely on yet: see [Results](#results).

| Component | Technology | Where |
|---|---|---|
| Document ingestion | PyMuPDF, Unstructured | `src/findoc/ingest.py`, `chunking.py` |
| OCR | Tesseract | `src/findoc/ingest.py` |
| LLM | Qwen or Llama, local or over an OpenAI-compatible server | `src/findoc/llm.py`, `qa.py` |
| Fine-tuning | Hugging Face, PEFT, LoRA/QLoRA | `src/findoc/finetune/` |
| Retrieval | Keyword search and statement lookup, with BGE embeddings in FAISS or Qdrant | `src/findoc/search.py`, `statements.py`, `stores.py`, `embedding.py` |

## How it works

```
file -> parse (PDF text and tables, OCR for scans) -> one-page chunks -> embeddings -> vector store
question -> statements it needs + keyword and vector search -> top excerpts -> LLM -> answer with [n] citations -> checks -> warnings
```

Design choices made for financial documents:

- **Chunks never cross a page**, so a citation names an exact page.
- **Tables keep their headers.** The years above a table stay attached to its figures. A table too big for one chunk is split by row, with the headers repeated.
- **Figures aren't dropped silently.** If table detection misses a cell, the table is rebuilt from the position of its words.
- **Financial statements are opened, not searched for.** Most questions about figures are answered by the balance sheet, income statement or cash flow statement. Each file's statement pages are found by title and typical lines, and a question about, say, the quick ratio opens the balance sheet directly.
- **Questions are put in the words filings use.** "Capex" also searches for "purchases of property, plant and equipment".
- **Unreadable pages are reported.** A scanned page that can't be read is listed as not indexed, and `ingest` exits with code 2.
- **Arithmetic is redone in code.** Fine-tuning teaches the model to show its working in one fixed form, which the pipeline then calculates again. If that changes the answer, the CLI also shows what the model wrote.
- **Answers are checked.** Figures must appear in the excerpts the answer cites, otherwise the CLI warns. This catches some errors, not all: it can't catch the right number from the wrong row of a cited table.
- **Training uses the production prompt**, because both import it from `qa.py`.

## Results

All answers come from Qwen2.5-3B on a free Colab T4, and every one of them is in [results/](results/).

### Fine-tuning

The model was trained with QLoRA on 2,000 examples from [FinQA](https://github.com/czyssrs/FinQA), which took 56 minutes. FinQA hands the model the right page of a filing and asks for a calculation. These are the scores on its whole test set of 1,147 questions, and on 114 more that come with a page from another filing, where the right reply is a refusal:

| Qwen2.5-3B | Correct | Correct, with arithmetic redone in code | Refused when given the wrong page | Cited its source |
|---|---|---|---|---|
| As it is | 47% | 47% | 99% | 94% |
| Told the answer format | 48% | 48% | 98% | 96% |
| **Fine-tuned** | **56%** | **64%** | 97% | 99% |

Each score is accurate to about ±3 points.

- **Training teaches working that code can check.** The fine-tuned model often picks the right figures and then miscalculates. It wrote 47162 / 83659 = 0.5594, for example, when the result is 0.5637. Its working always has the same form, so a calculator in the pipeline can redo it.
- **Describing that format in the prompt isn't enough.** The base model followed the description in only 1 of its 1,147 answers. Showing it worked examples may do better, but that hasn't been measured yet. Add `--examples data/finetune/train.jsonl` to the `evaluate` command below to try it.
- **The gain holds on unseen questions.** The first 200 test examples were studied while building that calculator. There, the base model scored 49% and the fine-tuned one 48%, or 55% with the calculator. On the other 963 questions it was 47%, 57% and 65%.
- **It doesn't carry over to real filings yet.** The next section shows why.

### Real filings

The open-source sample of [FinanceBench](https://github.com/patronus-ai/financebench) has 150 questions on 84 public company filings (12,013 pages), with answers and evidence pages chosen by people. It is a hard test: its authors report that GPT-4-Turbo with a retrieval system [failed on 81% of a 150-question sample](https://arxiv.org/abs/2311.11944).

**Retrieval.** How often a page that holds the evidence is found within the right filing:

| Search | Top 1 | Top 6 | Every evidence page in the top 6 |
|---|---|---|---|
| BM25 keyword baseline | 10% | 29% | 25% |
| BGE embeddings alone | 22% | 39% | 35% |
| **findoc's search, before adding vectors** | **55%** | **78%** | **76%** |

These scores are for the 83 questions on 16 companies that were held out. The search was tuned on the 67 questions about the other 16, where it finds 85% in the top 6. Each score is accurate to about ±10 points, and the lead over BGE is far too large to be chance (p < 0.001). It finds the page for all 27 held-out questions about a standard metric, for 20 of the 31 about a company's business and for 18 of the other 25.

Two things are still open. The pipeline also mixes in BGE's ranking by default, which hasn't been measured yet. And searching all 84 filings at once still uses vectors alone, and finds the page in the top 6 for only 18% of questions, so name the file with `--source`.

**Answers.** These were measured with BGE embeddings alone, before the search above existed, and haven't been repeated yet. The model gets the six best excerpts from the right filing. In 52 of the 150 questions the answer is a single figure, which code can score:

| | Base model | Fine-tuned |
|---|---|---|
| Right figure | 4 of 52 | 1 of 52 |
| Wrong figure | 15 | 24 |
| Refused to answer | 33 | 27 |
| Cited a page that holds the evidence | 24 of 150 | 21 of 150 |
| Refused a question about another company's filing | 19 of 20 | 20 of 20 |

**This isn't accurate enough to rely on.** The causes:

- **Retrieval:** for 32 of the 52 questions, BGE alone put no page with the evidence among the six excerpts. Even when one was, the base model got only 3 of 20 right.
- **Training data:** each training example has a single excerpt, and every answer is either a calculation or a refusal. So the fine-tuned model cited only the first excerpt in 59 of its 65 answers, and it calculates even when asked to look a figure up. Use the base model until there is one trained on several excerpts at a time.

The other 98 questions need a reader to judge, so they aren't scored.

**Parsing.** None of the 481,460 numbers in the filings' text are lost in parsing. This test also exposed three faults, all fixed since:

| On the 168 evidence pages | Before | After |
|---|---|---|
| Tables of figures with no year attached | 50 of 149 | 7 of 149 |
| Pages where a year was lost | 21 | 0 |
| Numbers lost | 76 of 12,576 | 0 |

The third fault gave the Management's Discussion section the wrong label in 38 of the 64 10-Ks, usually that of Item 6, because its standard heading was longer than the code allowed. These fixes were made using the same filings, so the parsing figures aren't an independent test.

Reproduce the search scores with `python -m findoc.benchmark --retriever keywords`, which needs no GPU or model, and the baseline with `--retriever bm25`. Most of the first run goes into parsing, which took about an hour on two CPU cores and would take over three on free Colab. Per-question results for every table here are in [results/](results/).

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
FINDOC_LLM_ADAPTER=outputs/qwen-finqa python -m findoc.benchmark --answers
```

Keep an adapter only if it beats the base model in both of the last two commands. A gain on FinQA alone isn't enough, as the results above show.

Training data is [FinQA](https://github.com/czyssrs/FinQA) (MIT license). Training answers show their calculation, as the prompt asks. An example is used only if its calculation reproduces FinQA's result and agrees with the annotator's answer, which leaves 88% of the training set. The test set keeps every question.

At the default 2,048-token limit, 98.2% of a 1,500-example sample fits. Longer examples are dropped, not truncated.

## Tests

```bash
python -m pytest
```

## Current status

| Area | Status |
|---|---|
| PDF text and tables | Measured on 84 real filings |
| Search within a file | Finds the evidence page in the top 6 for 78% of questions on held-out companies |
| Search across files | Vectors only, and weak: 18% |
| Answers | **Not accurate enough to rely on**, as measured on real filings with Qwen 3B and the older search |
| QLoRA | Helps on FinQA, but not on real filings |
| LoRA without a GPU | A 2-step run on CPU works |
| OCR | Read 42 image-only pages in the real filings, though its accuracy isn't scored; not tried on a noisy scan |
| `.docx` through Unstructured | Works in a test; `.html`, `.txt`, `.md` and `.eml` are wired up but untested |
| FAISS and Qdrant | Both work |
| Qwen 7B and Llama | **Not run** |
| OpenAI-compatible backend | Tested only against a mocked server |

Known problems:

- **Most answers about real filings are refusals or wrong.** Always check the cited page.
- **Warnings are blunt.** They flagged 12 of the base model's 15 wrong figures, but also all 4 of its right ones.
- **Table layout is rough.** When a table's labels sit above it, its first row of figures is treated as the header row, and currency signs often get their own column.
- **Parsing is slow.** A 250-page 10-K takes about two minutes, mostly to find tables.
- **Sections** are found with a regex written for 10-K-style headings.
