# Local Agentic RAG Chatbot for Any PDF

Chat with your PDFs, with answers that cite page numbers. The whole thing runs on a free Colab T4 GPU, using open-weight models and no paid APIs.

[![tests](https://github.com/ISHANT57/agentic-rag-pdf-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/ISHANT57/agentic-rag-pdf-chatbot/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ISHANT57/agentic-rag-pdf-chatbot/blob/main/Agentic_RAG_PDF_Chatbot.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Overview

Basic RAG retrieves a few passages and hopes they hold the answer. This project wraps hybrid retrieval in a LangGraph agent that checks its own work. It grades the passages it retrieves, rewrites the query when the evidence is weak, checks the answer against the sources, and says "not found" instead of guessing. Everything lives in one Colab notebook ([`Agentic_RAG_PDF_Chatbot.ipynb`](Agentic_RAG_PDF_Chatbot.ipynb)). The notebook also benchmarks the agent against naive and advanced RAG baselines. The committed copy was run end to end on a free T4 on 2026-10-31, with all outputs saved.

## Features

- **Any PDF:** handles papers, reports, scanned pages (Tesseract OCR), tables (extracted as Markdown and summarised by the LLM) and figures (described by the vision-capable LLM).
- **Cited answers:** each answer points to the pages it came from and shows a page-level source list.
- **Self-checking agent:** grades relevance, verifies that the answer is grounded, rewrites the query (keywords + HyDE) and retries, with every loop bounded by `max_iterations`.
- **Honest refusals:** if the documents do not contain the answer, it says so.
- **Chat memory:** handles follow-up questions such as "which of them was best?"
- **Question routing:** sends greetings to a chit-chat path, broad questions to map-reduce summarisation, and splits multi-part questions into sub-questions.
- **Multiple documents:** you can upload several PDFs and search all of them or only the ones you pick.
- **Gradio UI:** shows the agent trace live, lists sources and exports the chat to Markdown.
- **Benchmark included:** 36 hand-written questions, a retrieval ablation, LLM-judge scoring, bootstrap confidence intervals and a robustness suite.

## Tech stack

| Part | Choice |
|---|---|
| LLM | `qwen3.5:9b` (Q4) via Ollama, also used as the vision model for figures. Falls back to `qwen3.5:4b` when host RAM is tight, and to `qwen3:8b` / `llama3.1:8b` if the main model cannot be pulled |
| Embeddings | `BAAI/bge-m3` in a FAISS inner-product index |
| Sparse search | BM25 (`bm25s` with stemming and stop-words) |
| Fusion and rerank | Reciprocal Rank Fusion, then the `BAAI/bge-reranker-v2-m3` cross-encoder |
| Chunking | `RecursiveCharacterTextSplitter`, 1200 characters with 200 overlap, page numbers tracked per chunk |
| Parsing | PyMuPDF4LLM, Tesseract OCR, VLM figure descriptions |
| Agent | LangGraph state machine; each control decision is a JSON-schema-constrained Ollama call |
| UI | Gradio |
| Evaluation judge | `gemma3:4b`, a different model family from the generator (fallback `qwen3:4b`) |

## How it works

![Agent workflow graph](docs/agent_graph.png)

```
analyze (condense follow-up · route · decompose)
 ├─ chitchat ──────────────► END
 ├─ summary ─► map-reduce ─► END
 └─ retrieve ─► grade ─┬─ none relevant ─► rewrite (keywords + HyDE) ─► retrieve
                       ├─ still nothing after the loops ─► not_found ─► END
                       └─► generate (cited, or NOT_FOUND) ─► verify
                                                              ├─ ungrounded ─► generate (strict)
                                                              ├─ incomplete ─► rewrite
                                                              └─ ok ─► finalize ─► END
```

1. **Ingest:** PyMuPDF4LLM turns each page into Markdown. Pages with almost no text are OCR'd, and figures and tables get LLM descriptions. The text is then chunked and indexed in both FAISS (dense) and BM25 (sparse).
2. **Retrieve:** dense and BM25 candidates are fused with RRF and reranked by the cross-encoder. Weak candidates are dropped by a rerank-score threshold.
3. **Agent:** the LangGraph graph above routes the question, grades the evidence, generates a cited answer and verifies it. It loops back to rewrite or regenerate at most `max_iterations` times (default 2).

## Results (free Colab T4, 2026-10-31)

36 questions over 4 public PDFs (88 pages). Generator `qwen3.5:9b`, judge `gemma3:4b`. Full report: [`results/REPORT.md`](results/REPORT.md). Scorecard: [`results/scorecard.json`](results/scorecard.json). Per-answer scores: [`results/scored_answers.jsonl`](results/scored_answers.jsonl).

| | naive RAG | advanced RAG | agentic RAG |
|:--|--:|--:|--:|
| Correctness, answerable questions (LLM judge) | 0.906 | **0.953** | **0.953** |
| Keyword accuracy | 0.786 | 0.929 | 0.929 |
| Faithfulness (claims supported by context) | 0.969 | 0.973 | 0.954 |
| Citation page accuracy | 0.963 | 1.000 | 1.000 |
| Refusal accuracy, unanswerable questions | 1.000 | 1.000 | 1.000 |
| False refusal rate, answerable questions | 0.031 | 0.031 | **0.000** |
| Correctness on summary questions | 0.875 | 0.875 | **1.000** |
| Latency mean / p95 (s) | 6.4 / 10.5 | 6.9 / 10.2 | 29.8 / 84.9 |
| LLM calls per question | 1.0 | 1.0 | 5.3 |

Naive RAG uses dense top-5 retrieval and one LLM call. Advanced RAG uses hybrid retrieval with reranking and one call. In the retrieval ablation, hybrid + rerank reaches the best evidence recall@5 (0.964, against 0.875 for BM25 and 0.804 for dense alone).

**Honest limits:**
- On this test set the agent ties advanced RAG on correctness (paired difference 0.000, 95% CI [-0.042, 0.042]). Its measurable gains are zero false refusals and full marks on summary questions. It trails on multi-hop questions (0.812 vs 0.875).
- It costs about 4x the latency, at 5.3 LLM calls per question.
- 36 questions are too few to separate the systems with statistical confidence.
- Robustness suite: 9 of 10 checks passed. The scanned-PDF check got the right answer, but its OCR page counter read 0. The counter has since been fixed in `notebook_src.py`; the committed run predates the fix.
- Peak GPU memory was 9.6 GB of the T4's 15 GB. Ingestion took about 5.1 s per page, including figure descriptions.

![Benchmark](results/benchmark.png)
![Retrieval ablation](results/retrieval.png)

## Getting started

### Prerequisites

- A Google Colab runtime with a T4 GPU (the free tier is enough). The notebook installs Ollama, Tesseract and the Python packages itself.
- No API keys are required. `HF_TOKEN` is optional (an environment variable or a Colab secret) and only raises the Hugging Face download rate limits.

### Run in Colab

1. Open the notebook with the **Open in Colab** badge above.
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`.
   - Setup takes about 5–7 minutes.
   - The Gradio app appears in section 9, along with a public `gradio.live` link (set `RAG_SHARE=0` to keep it local).
   - The benchmark (section 10) is **on by default**. It downloads a judge model and 4 PDFs and takes 30–40 minutes. Untick `RUN_BENCHMARK` in cell 10.0 to skip it, or set `RAG_BENCH_LIMIT=12` for a quick run.
   - Section 13 zips the report, CSVs, charts and raw answers for download. It also tries to copy them to `MyDrive/agentic_rag_results`; if Drive access is not granted, the copy is skipped.

### Configuration

To override a setting, set an environment variable in a new cell before cell 2.1, for example `%env RAG_LLM=qwen3.5:4b`.

| Variable | Default | Effect |
|---|---|---|
| `RAG_LLM` | `qwen3.5:9b` | Main model, e.g. `qwen3.5:4b` for faster answers |
| `RAG_LLM_LOWMEM` | `qwen3.5:4b` | Model used automatically when system RAM is too tight |
| `RAG_JUDGE` | `gemma3:4b` | Evaluation judge |
| `RAG_EMBED` / `RAG_RERANK` | `BAAI/bge-m3` / `BAAI/bge-reranker-v2-m3` | Embedding and reranker models |
| `RAG_FIGURES` | `1` | `0` turns off figure descriptions (faster ingestion) |
| `RAG_TABLES` | `1` | `0` turns off LLM table summaries |
| `RAG_DATA_DIR` | `/content/rag_data` | Point it at Google Drive to keep the index between sessions |
| `RAG_BENCHMARK` | on | `0` skips section 10, `1` forces it on |
| `RAG_BENCH_LIMIT` | `0` | Number of benchmark questions (0 = all) |
| `RAG_SHARE` | `1` | `1` creates a public `gradio.live` link (anyone who has the link can use the app); `0` keeps the app local |
| `RAG_NUM_CTX` | `12288` | Context window in tokens |

### Development and tests

The unit tests need no GPU, no Ollama and no model downloads:

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests
```

CI also builds the notebook and runs every cell on CPU against a fake Ollama API (`tests/mock_ollama.py`) with small models. That run checks that every code path works, not answer quality. See [`.github/workflows/tests.yml`](.github/workflows/tests.yml) for the exact packages and environment variables.

`notebook_src.py` (jupytext percent format) is the source of truth. `python scripts/build_notebook.py` regenerates the notebook from it and embeds the gold set. Note that this **overwrites** `Agentic_RAG_PDF_Chatbot.ipynb` with a clean copy that has no outputs.

## Project structure

```
Agentic_RAG_PDF_Chatbot.ipynb   # the deliverable: executed Colab notebook (2026-10-31 T4 run)
notebook_src.py                 # source of truth for the notebook (jupytext percent format)
scripts/build_notebook.py       # builds the notebook from notebook_src.py and embeds the gold set
benchmark/gold_qa.json          # 36 questions with gold answers, pages and evidence quotes
results/                        # report, scorecard, CSVs, charts and per-answer scores from the T4 run
docs/agent_graph.png            # rendered LangGraph agent graph
tests/                          # unit tests, fake Ollama server, notebook runner
.github/workflows/tests.yml     # unit tests + full-notebook smoke test in CI
```

## Roadmap

These items come from the notebook's limitations section:

- Grow the 36-question gold set so that close systems can be told apart.
- Move to an IVF/HNSW index or a vector DB such as Qdrant beyond about 100k chunks.
- Handle very complex tables (merged or rotated cells) and handwriting, which are out of scope today.

## License

MIT. Model licenses: Qwen (Apache-2.0), BGE models (MIT / Apache-2.0), Gemma (Gemma Terms of Use; evaluation judge only), Llama 3.1 (Llama 3.1 Community License; fallback only).
