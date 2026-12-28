# LoupeAI

![LoupeAI cover with the breakdown charts](docs/images/cover.png)

**Coursework** for Resolução de Problemas III (Problem Solving III, AL0337) at Unipampa, Campus Alegrete, first semester of 2026. Built by a team of five students.

LoupeAI finds contribution patterns in public GitHub pull requests. A functional pipeline cleans and aggregates the data, and a Large Language Model (LLM) classifies each record.

## Screenshots

The report in these screenshots uses fictional data.

| Results and filters                                     | Breakdowns                                                         | Ask AI                                                |
| ------------------------------------------------------- | ------------------------------------------------------------------ | ----------------------------------------------------- |
| ![Summary numbers and filters](docs/images/results.png) | ![Description clarity by project type](docs/images/breakdowns.png) | ![Questions about the report](docs/images/ask-ai.png) |

## What it does

LoupeAI ingests public datasets of GitHub pull request comments, applies a
configurable functional pipeline of cleaning, filtering, and aggregation, and
uses Large Language Models to enrich each record with semantic classifications
(project type, contribution nature, description clarity, and comment type). On
top of the aggregated numbers, an LLM agent writes a short "review culture"
narrative that interprets the distributions, and an "Ask AI" chatbot answers
free-form questions about the report in natural language. Results are persisted
and explored through an interactive Streamlit interface, with export to CSV,
JSON, Markdown, and PDF.

The tool is designed for analysts who need to understand contribution patterns
across large PR datasets without manual inspection of millions of records.

## Why it exists

GitHub pull requests are the primary unit of contribution in open-source
software. Public datasets such as GHTorrent and the dataset used here
([pelmers/github-public-pull-request-comments][kaggle]) contain millions of
records that are too volumetric and too heterogeneous for manual analysis.
LoupeAI applies functional programming principles (pure functions, lazy
evaluation, higher-order pipelines, memoization) to make this analysis
tractable, and uses LLMs strictly as a semantic enrichment layer on top of
deterministic preprocessing.

[kaggle]: https://www.kaggle.com/datasets/pelmers/github-public-pull-request-comments

---

## Team

| Name              | GitHub                                                                     |
| ----------------- | -------------------------------------------------------------------------- |
| Amanda Dias       | [@amandadiasdev](https://github.com/amandadiasdev)                         |
| Rafaela Pacheco   | [@rafaelapnunes](https://github.com/rafaelapnunes)                         |
| Milena Castro     | [@MilenaCastroo](https://github.com/MilenaCastroo)                         |
| Tauani Sauceda    | [@tauanisaucedaaluno-jp](https://github.com/tauanisaucedaaluno-jp)         |
| Izabel Boaventura | [@izabelboaventura-unipampa](https://github.com/izabelboaventura-unipampa) |

**Faculty collaborators on the repository**

- Prof. Dr. Paulo Silas Severo de Souza (`paulosevero`)
- Prof. Dr. Silvio Ereno Quincozes (`sequincozes`)

---

## User stories

| ID  | Story                                                                                                   | Status |
| --- | ------------------------------------------------------------------------------------------------------- | ------ |
| 01  | Upload pull request datasets for later analysis                                                         | ✅     |
| 02  | Categorize each repository by project type (library, application, tool, framework, data, devops, other) | ✅     |
| 03  | Categorize each PR by contribution nature (bug fix, feature, refactoring, documentation, test, other)   | ✅     |
| 04  | Evaluate the clarity of each PR description (insufficient, basic, good, excellent)                      | ✅     |
| 05  | Visualize PR counts stratified by language, project type, and contribution nature                       | ✅     |
| 06  | Visualize description size distribution stratified by language, project type, and nature                | ✅     |
| 07  | Visualize the relationship between description clarity, project type, nature, and language              | ✅     |
| 08  | Filter all visualizations by the analyzed criteria to focus on dataset segments                         | ✅     |
| 09  | Export analysis results in CSV and JSON formats                                                         | ✅     |

---

## Stack

| Layer                      | Choice                                                                                 |
| -------------------------- | -------------------------------------------------------------------------------------- |
| Language                   | Python 3.12+                                                                           |
| Environment & dependencies | [`uv`](https://docs.astral.sh/uv/)                                                     |
| Code formatter             | `black` (line length 120)                                                              |
| Programming paradigm       | Functional (pure functions, immutability, lazy streams)                                |
| LLM framework              | [Agno](https://docs.agno.com/)                                                         |
| LLM providers              | [Groq](https://console.groq.com/) (default) or [Google Gemini](https://ai.google.dev/) |
| Graphical interface        | Streamlit + [Plotly](https://plotly.com/python/) charts                                |
| Command-line interface     | [Rich](https://rich.readthedocs.io/) + prompt_toolkit                                  |
| Dataset download           | [Kaggle API](https://github.com/Kaggle/kaggle-api)                                     |
| Streaming JSON parser      | [ijson](https://pypi.org/project/ijson/)                                               |
| Report export              | CSV, JSON, Markdown, PDF ([ReportLab](https://www.reportlab.com/))                     |
| Commit convention          | [Conventional Commits](https://www.conventionalcommits.org/)                           |
| Branching model            | Feature branches per integrant, kebab-case, prefixed                                   |

---

## How to run

### Prerequisites

- Python 3.12 or higher
- `uv` installed ([installation guide](https://docs.astral.sh/uv/getting-started/installation/))
- A free Groq account with an API key ([sign up](https://console.groq.com/))
- (Optional) A Google AI Studio API key to use Gemini instead of Groq
  ([get a key](https://aistudio.google.com/app/apikey))
- A free Kaggle account with an API token ([sign up](https://www.kaggle.com/))

### Setup

```bash
# Clone the repository
git clone https://github.com/amandadiasdev/loupe-ai.git
cd loupe-ai

# Install dependencies with uv
uv sync

# Configure environment variables
cp .env.example .env
# Edit .env and set at least GROQ_API_KEY=<your-key>.
# GOOGLE_API_KEY is optional, only needed to run Gemini instead of Groq.
# TMPDIR is optional. Point it at a disk-backed folder when uploading
# multi-GB datasets through the GUI, since /tmp is RAM-backed by default.
```

**Configure Kaggle credentials** (choose one):

```bash
# Option 1: OAuth (easiest, opens the browser)
uv run kaggle auth login

# Option 2: API token (manual)
# Go to kaggle.com → Settings → API → Create New Token
# Then move the downloaded file and restrict permissions:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

```bash
# Download the dataset (skips automatically if already present)
uv run python -B -m src.cli download
```

By default, only the JavaScript file (2.1 GB) is downloaded. To change the target
file, edit `DATASET_FILE` in `src/effects/ingestion.py`:

| File                                           | Size    |
| ---------------------------------------------- | ------- |
| `mined-comments-25stars-25prs-JavaScript.json` | 2.1 GB  |
| `mined-comments-25stars-25prs-TypeScript.json` | 3.2 GB  |
| `mined-comments-25stars-25prs-Go.json`         | 6.5 GB  |
| `mined-comments-25stars-25prs-Java.json`       | 6.7 GB  |
| `mined-comments-25stars-25prs-Python.json`     | 10.7 GB |

Set `DATASET_FILE = ""` to download all five files (29 GB).

### Run the GUI

```bash
uv run streamlit run app.py
```

The interface opens in the browser. Upload a dataset file, pick a model, run the
analysis, and explore the classification distributions, the comment-type chart,
and the generated review-culture narrative. The "Ask AI" section lets you ask
free-form questions about the report and get answers grounded in the aggregated
numbers, without reading every chart by hand.

### Run the CLI

Running the CLI with no subcommand opens an interactive menu:

```bash
uv run python -B -m src.cli
```

Or call a subcommand directly:

```bash
# Download the dataset (skips if already present)
uv run python -B -m src.cli download

# Run the full pipeline on a dataset (prompts for the path if omitted)
uv run python -B -m src.cli analyze data/raw/ --limit 100

# Same, narrowing the input before and after the LLM stage
uv run python -B -m src.cli analyze data/raw/ \
    --limit 100 \
    --filter-language Python \
    --min-body-length 30 \
    --filter-type library \
    --filter-nature "bug fix" \
    --filter-clarity good

# Classify a single repository by project type
uv run python -B -m src.cli classify-project "owner/repo"

# Classify a single PR comment by contribution nature
uv run python -B -m src.cli classify-nature "PR title" "PR body text"

# Evaluate the clarity of a single PR comment
uv run python -B -m src.cli classify-clarity "PR body text"

# Export a previously cached report (csv | json | markdown)
uv run python -B -m src.cli export --file data/raw/dataset.json --limit 100 \
    --format markdown --output report.md
```

Add `--verbose` (or `-v`) to any command to log LLM calls, cache hits, and
retries.

### Run the tests

```bash
# Run the full test suite
uv run pytest -p no:cacheprovider

# Run a single test file
uv run pytest -p no:cacheprovider tests/core/test_filters.py
```

---

## Project structure

```
loupeai/
├── app.py                     # Streamlit entrypoint (loads .env, runs src.gui.app)
├── data/                      # Raw datasets from Kaggle (gitignored)
├── cache/                     # Persisted results (gitignored)
│   ├── llm/                   # Individual LLM responses, keyed by input hash
│   ├── analyzes/              # Aggregated reports per dataset + filter combination
│   └── tmp/                   # Streamlit upload scratch space (via TMPDIR)
│
├── src/
│   ├── cli/                   # Command-line interface (argparse + Rich)
│   │   └── __main__.py        # Subcommands and interactive menu
│   │
│   ├── core/                  # Pure core, no I/O, no network
│   │   ├── types.py           # Frozen dataclasses and type aliases
│   │   ├── constants.py       # Canonical label sets and display names
│   │   ├── cleaning.py        # String/date/None normalization + clean_stage
│   │   ├── metrics.py         # Deterministic metrics + compute_report
│   │   ├── filters.py         # Pure predicate factories
│   │   └── aggregation.py     # Reduce-based counts, distributions, cross-tabs
│   │
│   ├── effects/               # Side-effect layer, disk, network, LLM
│   │   ├── ingestion.py       # Lazy ijson generator + Kaggle download
│   │   ├── persistence.py     # LLM-response and report caches
│   │   ├── export.py          # CSV / JSON / Markdown / PDF generation
│   │   ├── hashing.py         # Deterministic hashing for cache keys
│   │   └── agent/             # LLM integration
│   │       ├── client.py        # Multi-provider (Groq / Gemini) agent builder
│   │       ├── classifiers.py   # Per-record classification (unified JSON call)
│   │       ├── health.py        # Review-culture narrative agent
│   │       ├── health_tools.py  # Pure tools the health agent queries
│   │       ├── qa.py            # Report Q&A chatbot via context-stuffing
│   │       └── qa_context.py    # Serializes the report into prompt context
│   │
│   ├── pipeline/
│   │   ├── stages.py          # clean / filter / enrich / enrich_filter stages
│   │   └── runner.py          # Higher-order runner composing stages via reduce
│   │
│   └── gui/
│       ├── app.py             # Streamlit orchestration
│       ├── upload.py          # Chunked dataset upload
│       ├── filters.py         # Sidebar filter widgets
│       ├── charts.py          # Plotly chart builders
│       ├── results.py         # Summary, health narrative, export buttons
│       └── qa.py              # Ask AI chat section (report Q&A)
│
├── tests/                     # Mirrors src/ (core, effects, pipeline, gui, cli)
│
├── docs/images/               # Cover and screenshots
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

### Architecture philosophy

The structure mirrors the central distinction of the functional paradigm:

- **`core/`** contains only pure functions. No `open()`, no network calls, no
  global state, no mutation of arguments. Every function is deterministic and
  trivially testable in isolation.
- **`effects/`** contains everything that touches the outside world: file
  reads, LLM calls, cache persistence, output generation, GUI rendering.
- **`pipeline/`** is the only place where pure code and side effects meet,
  through a higher-order function that composes configurable stages.

Imports flow in one direction: `core/` is imported by everything, `effects/`
imports `core/`, `pipeline/` imports both, and `gui/` imports the pipeline.
`core/` never imports from `effects/` or `pipeline/`.

---

## Functional principles applied

The project follows the rules defined in the assignment statement. The
mapping below shows where each rule is implemented.

| Rule                                              | Where it lives                                  |
| ------------------------------------------------- | ----------------------------------------------- |
| Generators for lazy ingestion                     | `effects/ingestion.py`                          |
| LLM for semantic classifications only             | `effects/agent/classifiers.py`                  |
| Persistence of analysis results                   | `effects/persistence.py` + `cache/`             |
| Configurable pipeline via higher-order function   | `pipeline/runner.py` + `pipeline/stages.py`     |
| LLM calls isolated as side effects                | `effects/agent/` separated from `core/`         |
| Pure functions, immutable structures              | All of `core/`                                  |
| Graphical interface                               | `src/gui/`                                      |
| No `for`/`while` as main transformation mechanism | Enforced in `core/`                             |
| Pure functions, isolated effects                  | `core/` vs `effects/` separation                |
| Immutability via frozen dataclass                 | `core/types.py`                                 |
| Lazy evaluation across the pipeline               | `Iterator` in every stage signature             |
| Memoization for repeated computations             | `lru_cache` in `effects/agent/` + on-disk cache |
| Composition of small functions                    | `pipeline/runner.py`                            |

---

## Design decisions

**Why Groq as the LLM provider.** Groq offers a generous free tier with no
credit card required (30 RPM, 6,000 TPM, up to 14,400 requests/day on smaller
models), runs open-source models that are sufficient for structured
classification, and integrates natively with Agno. It is also explicitly
recommended in the assignment statement.

**Why Agno as the LLM framework.** Agno provides a clean abstraction over
multiple model providers (including Groq), supports structured output via
Pydantic models, and offers a skill organization pattern compatible with the
project's modular design.

**Why the pipeline runs in two phases.** A heavy phase (ingestion → cleaning →
metrics → LLM → aggregation) runs once per dataset and persists the result.
A light phase (filtering → visualization → export) operates on the cached
result interactively. This separation ensures that LLM calls, the slowest and
most expensive operation, happen at most once per unique input, while the
analyst can explore filters and visualizations without latency.

**Why the per-record classifications are unified into one LLM call.** Project
type is classified once per repository (cached by repo name), while contribution
nature, description clarity, and comment type are returned together by a single
JSON call per comment (`_classify_record_labels` in
`src/effects/agent/classifiers.py`). This cuts the number of API calls from
roughly three per record to about one, which matters under Groq's free-tier rate
limits. Separate single-label classifiers are kept for the CLI's one-off
`classify-*` commands.

**Why the LLM layer is provider-agnostic.** The same code runs on Groq
(default, `llama-3.3-70b-versatile`) or Google Gemini. Each provider is one
`ProviderConfig` entry in `src/effects/agent/client.py`; switching models in the
GUI rebuilds the shared agent. Rate-limit handling is normalized across
providers so the retry logic stays uniform.

**Why a health-narrative agent on top of the numbers.** Raw distributions do not
tell a story. A 40% change-request rate means something different in a library
than in a devops tool. `src/effects/agent/health.py` gives an Agno agent
read-only tools over the aggregated report so it can observe, query, and then
write a short review-culture narrative. It reasons about the numbers; it never
processes the data.

**Why deterministic metrics are computed by `core/` and not by the LLM.** The
assignment is explicit (rule 6 of General Rules) that LLMs should enrich with
semantic classifications, not perform processing the student is responsible
for implementing. Metrics like body length, presence of code blocks, or issue
references are deterministic and belong in pure functions. They are also
passed as additional context to the clarity classifier, improving its
accuracy.

**Why `dataclass(frozen=True)` instead of `NamedTuple` or `dict`.** Frozen
dataclasses are immutable and support type hints natively, satisfying the
assignment's requirement for immutable structures. They were chosen over
`NamedTuple` because `EnrichedRecord` inherits from `PullRequestRecord`, and
`NamedTuple` does not support inheritance cleanly. Using `dict` would
sacrifice immutability and type safety entirely.

**Why the GUI is split into modules.** The Streamlit app grew past a single
file, so it is now organized by responsibility: `upload.py` (chunked file
upload), `filters.py` (sidebar controls), `charts.py` (Plotly figures),
`results.py` (summary, health narrative, and export buttons), and `app.py`
(orchestration only). No data processing lives in the GUI, and it only calls into
the pipeline.

---

## Development workflow

### Branching model

Each member works on dedicated feature branches. Branch names follow the
pattern `<type>/<kebab-case-description>`:

- `feat/lazy-csv-loader`
- `fix/llm-cache-key`
- `docs/architecture-overview`
- `refactor/extract-aggregation`

### Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` new feature
- `fix:` bug fix
- `refactor:` refactoring without behavior change
- `docs:` documentation changes
- `test:` test additions or changes
- `chore:` tooling, dependencies, configuration

Example: `feat(ingestion): add lazy generator for Kaggle JSON files`

### Code review

Every pull request had a review from at least one other team member before the merge.

---

## AI usage policy

This project uses Claude (Anthropic) as a development assistant for code
generation, design discussions, and documentation. The discipline requires
explicit declaration of AI usage.

**Principles followed**

- All AI usage is declared in the corresponding deliverables.
- Final responsibility for the code rests with the human author.
- Each member must understand and be able to explain any code they submit,
  regardless of whether it was generated with AI assistance.
- AI-generated code is treated as a starting point, not as a finished
  artifact. Every contribution is reviewed, tested, and adapted by the team.

---

## License

[MIT](LICENSE).

## About this repository

This is the public copy of the team's private repository. It holds the final code, without the commit history and the internal notes.
