# Zotero RAG Navigator

A question-answering system for your uploaded PDFs or Zotero library featuring a multi-stage RAG pipeline with GROBID parsing, Qdrant hybrid search, reranking, and extractive QA. Generate precise answers from your research papers with automatic highlighting.

## Features

**3-Stage RAG Pipeline**: Qdrant Retrieval → CrossEncoder reranking → Extractive QA

- **Flexible PDF sources**: PDF upload or Zotero library selection
- GROBID sentence-level parsing with coordinates for precise PDF highlighting
- Dense + Sparse retrieval with Qdrant hybrid search
- Fixed pipeline settings, measured on benchmarks rather than tuned per question
- Sliding window QA for answers spanning chunk boundaries
- Multi-color highlighting for multiple queries
- Web interface (FastAPI + a single HTML page) with real-time progress tracking

## Requirements

- Docker, which runs GROBID
- uv, to run the app natively (it installs Python 3.11+ if missing)
- Zotero (with local PDF storage) **OR** PDF files on your device
- For the benchmarks only, Qdrant and Ollama: `docker compose --profile benchmark up -d qdrant ollama`
- PyTorch with MPS/CUDA support (optional, CPU works too)

## Project Structure

```
.
├── zotero_rag/                 # Main package, one subpackage per pipeline stage
│   ├── pipeline.py             # Main orchestration class
│   ├── settings.py             # Fixed, measured pipeline settings
│   ├── models.py               # Data classes
│   ├── device.py               # Compute-device selection
│   ├── ingest/                 # From Zotero or a folder to parsed chunks
│   │   ├── zotero_db.py        # Zotero SQLite database interface
│   │   ├── pdf_cache_manager.py # Local PDF cache management
│   │   ├── pdf_processor.py    # GROBID client and TEI parsing
│   │   └── pdf_utils.py        # PDF utilities
│   ├── retrieval/              # From a question to the chunks worth reading
│   │   ├── embedding_manager.py # Dense and sparse embeddings
│   │   ├── qdrant_manager.py   # Qdrant hybrid indexing and search
│   │   ├── reranker.py         # CrossEncoder reranking
│   │   └── selection.py        # Rerank gate and margin, shared with the benchmarks
│   ├── answering/              # From chunks to an answer and its highlights
│   │   ├── qa_engine.py        # Extractive QA, the delivered reader
│   │   ├── generative_reader.py # Benchmark reader: answer + cited passages (Ollama)
│   │   ├── hybrid_reader.py    # Benchmark reader: generative choice, extractive span
│   │   └── highlighter.py      # PDF annotation using coordinates
│   └── app/                    # The ways in
│       ├── server.py           # Web API, serves web/index.html
│       ├── chat_store.py       # Chats and answers in SQLite
│       ├── run_from_config.py  # Programmatic YAML config runner
│       └── web/                # Chat-style page (HTML, CSS, JS; no build step), favicon, brand/ logos
│
├── benchmark/               # The evaluation (see benchmark/README.md)
│   ├── datasets/            # Golden sets, evidence alignment, chunk extraction, indexing
│   ├── metrics/             # Metrics, paired bootstrap, strata, report formats
│   ├── campaigns/           # The ablation and the citation-policy campaign
│   └── studies/             # Offline studies from stored scores, one stage at a time
│
├── tests/                   # Mirrors zotero_rag/ and benchmark/; cross-module guards in guards/
│
├── example_configs/         # Example YAML configurations
│   ├── basic.yaml           # Zotero source, every option documented
│   ├── advanced.yaml        # Zotero collection, device, a colour per question
│   ├── folder.yaml          # Folder source, for PDF upload workflows
│   └── highlight_colors.html # Swatch reference for the highlight_color key
│
├── zotero-rag.command       # Launcher: GROBID in Docker, the app natively
├── docker-compose.yml       # The app and GROBID; the benchmarks' services in a profile
├── pyproject.toml           # Poetry dependencies
├── README.md                # This file
└── LICENSE                  # GPL v3.0 license

<data folder>/              # the user's data folder, see Configuration (benchmarks: data/ and runs/)
├── highlighted_results/    # highlighted PDFs
├── pdf_cache/              # {hash}.pdf, the indexed PDFs
├── tei_cache/              # {hash}.tei.xml, GROBID's output
├── qdrant/                 # the index (embedded Qdrant)
├── logs/                   # app.log, rotated at 10 MB, one previous generation kept
└── zotero_rag.db           # chats and the answers they highlight from (SQLite)
```

## Installation

```bash
git clone https://github.com/PrismaKisar/Zotero-RAG.git
cd Zotero-RAG
```

Then start it in one of two ways. The first start downloads a few GB
(dependencies, GROBID, models); the page shows what is ready and what is not.

### Mac: double-click

With [Docker Desktop](https://www.docker.com/products/docker-desktop/) and
[uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
double-click `zotero-rag.command`. It starts Docker, GROBID and the app, and opens
the page. The app runs natively, so it uses the Apple GPU, which Docker cannot.

`./zotero-rag.command stop` stops the app and GROBID. The script also works on
Linux from a terminal, with Docker already running.

### Any system: Docker

```bash
docker compose up
```

Then open `http://localhost:8501`. To index a Zotero library, first uncomment the
two Zotero lines in `docker-compose.yml`; uploading PDFs needs no change.

## Usage

### Configuration

The page has no settings: the pipeline's values are fixed, measured on the
benchmarks (`zotero_rag/settings.py`), and so are the models they are calibrated
on. GROBID is found at `GROBID_URL`. The index is embedded Qdrant storage in
the data folder, so there is no Qdrant to run; `QDRANT_URL` points the app at a
Qdrant server instead, as the benchmarks do. The device is picked
automatically (CUDA, then MPS, then CPU).

The app keeps its data in the user's data folder: `~/Library/Application
Support/Zotero RAG` on macOS, `~/.local/share/Zotero RAG` on Linux,
`%LOCALAPPDATA%\Zotero RAG` on Windows. That holds the PDF and TEI caches, the
highlighted PDFs, the index (`qdrant/`) and `zotero_rag.db`, a SQLite file with
the chats. `OUTPUT_DIR`
moves it elsewhere (the Docker image sets it to a mounted volume).

### Library

- With no PDFs yet, the page offers **Connect Zotero** and **Upload PDFs** once GROBID is ready
- **Upload**: drop PDFs anywhere on the page, or use the clip next to the question box
- **Zotero**: open Library in the sidebar, pick a collection (or the whole library) and index it
- Library also filters the indexed PDFs, removes the selected ones, or clears the index
- **Ask selected** limits the next questions to the PDFs ticked in Library, which is
  where retrieval stops losing answers to similar papers; the chip above the question
  box shows the limit, and its × goes back to the whole library

### Ask

1. Type a question, e.g. "What methods are used for circuit interpretability?"
2. Every answer cites its paper, page and section, and the link opens the PDF at
   that page; "Passage" shows the chunk with the answer marked and the retrieval,
   rerank and QA scores
3. Select answers, pick a colour and click "Highlight in PDF": the annotated PDFs
   appear in the chat for download. Highlights accumulate in the same file across
   questions, so different colours can mark different aspects of a paper
4. Chats are listed in the sidebar and saved in `zotero_rag.db`, with the answers
   they highlight from, so they survive a restart

## Architecture

### Data Flow

```
PDF Selection (PDF upload OR Zotero Library)
    ↓
GROBID Processing (sentence segmentation + coordinates)
    ↓
TEI Cache (mtime-keyed, persistent)
    ↓
Paragraph Extraction (section classification)
    ↓
Dense + Sparse Encoding (auto batch-size)
    ↓
Qdrant Hybrid Index
```

### Query Pipeline

```
User Question
    ↓
Qdrant Hybrid Retrieval (dense + sparse, fused client-side)
    ↓
CrossEncoder Reranking (gate on the best candidate, margin below it)
    ↓
Extractive QA (overlapping 512-token windows, joint span search)
    ↓
Answer Deduplication & Scoring
    ↓
PDF Highlighting (TEI coordinate mapping)
```

## Configuration

### Environment Variables (Optional)

```bash
# Default Zotero directory (auto-detected from ~/Zotero, ~/Documents/Zotero, ~/.zotero)
export ZOTERO_DATA_DIR=/path/to/zotero

# GROBID timeout (seconds)
export GROBID_TIMEOUT=180

# Disable progress bars (useful in headless environments)
export TQDM_DISABLE=1

# Tokenizer parallelism
export TOKENIZERS_PARALLELISM=false
```

### Pipeline Settings

There are no question types and no parameters to adjust. The retrieval, reranking
and answering thresholds are fixed values measured on the benchmarks, including on
questions the library cannot answer, for which the right output is nothing. They
are documented with their measurements in `zotero_rag/settings.py`.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{zoterorag2026,
  author = {Elisabetta Rocchetti},
  title = {Zotero RAG Navigator: Multi-Stage Question Answering for Research Libraries},
  year = {2026},
  url = {https://github.com/eliroc98/zoteroRAG}
}
```

## License

This project is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for details.
