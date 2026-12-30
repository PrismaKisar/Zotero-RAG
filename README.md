# Zotero RAG Navigator

A question-answering system for your uploaded PDFs, Zotero library, arXiv or Europe PMC papers featuring a multi-stage RAG pipeline with GROBID parsing, Qdrant hybrid search, reranking, and extractive QA. Generate precise answers from your research papers with automatic highlighting.

## Features

**3-Stage RAG Pipeline**: Qdrant Retrieval → CrossEncoder reranking → Extractive QA

- **Flexible PDF sources**: PDF upload, Zotero library selection, an arXiv link, or a search on arXiv or Europe PMC
- GROBID sentence-level parsing with coordinates for precise PDF highlighting
- Dense + Sparse retrieval with Qdrant hybrid search
- Fixed pipeline settings, measured on benchmarks rather than tuned per question
- Sliding window QA for answers spanning chunk boundaries
- Multi-color highlighting for multiple queries
- Web interface (FastAPI + a single HTML page) with real-time progress tracking

## Installation

You need:

- macOS 15 or later, or Linux with `fontconfig` (most desktops have it); on Windows, use [Docker](#with-docker)
- About 6 GB of free disk
- Your papers: a Zotero library with local PDFs, PDF files, or papers found on arXiv or Europe PMC

**1. Install git and [uv](https://docs.astral.sh/uv/)**, which brings the right Python. Skip what you already have.

On macOS (wait for the window that opens to finish):

```bash
xcode-select --install
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Debian or Ubuntu:

```bash
sudo apt install git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Open a new terminal and install Glisk.**

```bash
uv tool install git+https://github.com/PrismaKisar/Zotero-RAG.git
```

**3. Start it.**

```bash
glisk
```

If the terminal does not find `glisk`, run `uv tool update-shell` and open a new one.

`glisk` starts GROBID and the app and opens the page; Ctrl+C stops both. No
Docker and no Java to install. The first start downloads GROBID and the models, with
no account needed; the page shows what is ready.

| Command | |
|---|---|
| `glisk` | start the app |
| `glisk models` | list the downloaded models and the disk they take |
| `glisk models remove` | delete them, after asking (also in the page, under Library) |

From a clone of the repository, `uv run glisk` does the same, as does
double-clicking `glisk.command` on a Mac.

### Updating

When a new version is out, `glisk` says so in the terminal as it starts. Stop Glisk with Ctrl+C, then:

```bash
uv tool upgrade glisk
glisk
```

Your papers, index and chats stay. What changed is in the
[releases](https://github.com/PrismaKisar/Zotero-RAG/releases). From a clone, run `git pull`
instead; with Docker, `git pull` and then `docker compose up --build`.

To know, Glisk asks GitHub for the latest release at each start, sending nothing about you or your
papers. To turn this off, set `GLISK_NO_UPDATE_CHECK=1`. In Docker there is no such check.

### Uninstalling

```bash
glisk models remove
uv tool uninstall glisk
```

In this order: uninstalling leaves the models on disk. GROBID stays in
`~/Library/Caches/glisk` on macOS and `~/.cache/glisk` on Linux, which can be deleted.
Your papers, the index and the chats stay in the data folder (`glisk --help` prints
where it is). Delete that too to remove everything; the chats and the index cannot be
recovered.

### With Docker

GROBID does not run natively on Windows. There, or to keep everything in
containers, clone the repository and run:

```bash
docker compose up
```

Then open `http://localhost:8501`. To index a Zotero library, first
uncomment the two Zotero lines in `docker-compose.yml`; PDFs, arXiv and Europe PMC need no change.

## Project Structure

```
.
├── zotero_rag/                 # Main package, one subpackage per pipeline stage
│   ├── pipeline.py             # Main orchestration class
│   ├── settings.py             # Fixed, measured pipeline settings
│   ├── models.py               # Data classes
│   ├── device.py               # Compute-device selection
│   ├── ingest/                 # From Zotero, arXiv, Europe PMC or a folder to parsed chunks
│   │   ├── arxiv.py            # Search on arXiv; a paper's metadata and PDF from its id
│   │   ├── europepmc.py        # Search on Europe PMC; an open paper's metadata and PDF
│   │   ├── online.py           # Requests to them: one at a time, spaced, within limits
│   │   ├── zotero_db.py        # A Zotero library's papers, read from a copy of its database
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
│   │   ├── highlighter.py      # PDF annotation using coordinates
│   │   └── passage_image.py    # The cited passage as an image of the PDF
│   └── app/                    # The ways in
│       ├── launcher.py         # The glisk command: starts GROBID and the app
│       ├── server.py           # Web API, serves web/index.html
│       ├── model_cache.py      # Size and removal of the downloaded models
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
├── packaging/               # How the GROBID archive the command downloads is built
├── glisk.command            # Double-click launcher for a clone, on a Mac
├── docker-compose.yml       # The app and GROBID; the benchmarks' services in a profile
├── pyproject.toml           # Dependencies and the glisk command
├── README.md                # This file
└── LICENSE                  # GPL v3.0 license

<data folder>/              # the user's data folder, see Configuration (benchmarks: data/ and runs/)
├── highlighted_results/    # highlighted PDFs
├── pdf_cache/              # {hash}.pdf, the indexed PDFs
├── tei_cache/              # {hash}.tei.xml, GROBID's output
├── qdrant/                 # the index (embedded Qdrant)
├── logs/                   # app.log, rotated at 10 MB, one previous generation kept; grobid.log
└── zotero_rag.db           # chats and the answers they highlight from (SQLite)
```

## Usage

### Configuration

The page has no settings: the pipeline's values are fixed, measured on the
benchmarks (`zotero_rag/settings.py`), and so are the models they are calibrated
on. GROBID is found at `GROBID_URL`; `glisk` starts its own if none answers there. The index is embedded Qdrant storage in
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

- With no PDFs yet, the page offers **Add from Zotero**, **Upload PDFs** and **Search arXiv**;
  adding papers needs GROBID, which takes a minute to start
- **Upload**: drop PDFs anywhere on the page, or use the clip next to the question box
- **An arXiv link**: paste the link or id of one paper in the question box and press Enter: Glisk
  downloads its PDF and takes title, authors and year from arXiv. A question that mentions
  a link stays a question
- **Connectors**, in the sidebar under Library, is where papers come from: open a source, search,
  tick and add. **Library** holds the papers you have
- **Zotero** lists its papers that are not in your library yet, newest first: add them all, or
  only those you tick, by collection if you like. Zotero can stay open, and Glisk never
  changes it: it reads a temporary copy of its database. Papers in the trash or without a local PDF
  are left out, and one that could not be added says why. Once some papers come from Zotero, the
  sidebar and the empty page tell you of the ones added since; one removed from Glisk but kept in
  Zotero is listed again
- **arXiv**: search a topic and tick the papers you want, or paste a link. Topics and paper ids are
  sent to arXiv only when you search or add. Thank you to arXiv for use of its open access
  interoperability. This product was not reviewed or approved by, nor does it necessarily express or
  reflect the policies or opinions of, arXiv.
- **Europe PMC**: search medicine and biology papers by topic, tick and add. It lists only
  open-access papers whose PDF Glisk can download. The topic is sent to Europe PMC only when you
  search; the PDFs, and the check that they exist, are asked of PubMed Central's public archive
- **Google Scholar, PubMed, publishers' sites**: install [Zotero](https://www.zotero.org/download/), a separate free
  program, and its browser extension, Zotero Connector.
  [Save the paper](https://www.zotero.org/support/adding_items_to_zotero) with the extension, and it
  appears under Zotero in Glisk. Zotero must have its PDF, not only its details: on many sites it
  saves the PDF too, if the page gives access to it or an open copy exists; otherwise attach the
  file yourself
- **Mendeley**: import your library
  [into Zotero](https://www.zotero.org/support/kb/mendeley_import), with *File → Import →
  Mendeley Reference Manager (online import)*. It brings only what is synced to Mendeley's servers,
  files included; here too, papers need their PDF
- **Models on this computer**, at the bottom of Library, shows the disk they take and removes them
- Library also filters your PDFs, removes the selected ones, or clears them all
- **Ask selected** limits the next questions to the PDFs ticked in Library, which is
  where retrieval stops losing answers to similar papers; the chip above the question
  box shows the limit, and its × goes back to the whole library

### Ask

1. Type a question, e.g. "What methods are used for circuit interpretability?"
2. Every answer cites its paper, page and section, and the link opens the PDF at
   that page; "Passage" shows that piece of the page, formulas included, with the
   answer marked, its extracted text and the retrieval, rerank and QA scores
3. "Copy" under an answer copies it with its citation: authors, year and page for papers
   from a connector, title and page for the others, whose authors and year are only
   read off the PDF. The page is the PDF's, not the journal's printed number
4. Select answers, pick a colour and click "Highlight in PDF": the annotated PDFs
   appear in the chat for download, and the answers' links open them. Highlights
   accumulate in the same file across questions, so different colours can mark
   different aspects of a paper
5. Chats are listed in the sidebar and saved in `zotero_rag.db`, with the answers
   they highlight from, so they survive a restart

## Architecture

### Data Flow

```
PDF Selection (PDF upload, Zotero library, arXiv or Europe PMC)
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

The search model, EmbeddingGemma, is not part of this repository: it is provided under
and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
