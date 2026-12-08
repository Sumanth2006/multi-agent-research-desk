# ResearchMind — Multi-Agent Research Desk

ResearchMind is a Streamlit application that turns a research question into a structured, source-backed report. It uses specialized LLM stages to plan the investigation, gather evidence from the web and arXiv, organize research notes, write a report, and critique the draft.

The workflow is coordinated by a Python pipeline. Search and evidence-gathering tasks can run in parallel, while the final report's numbered Sources section is assembled from the pipeline's source records.

> **Project status:** ResearchMind is an actively developed research assistant. Its citation checks are heuristic quality checks—not a guarantee that every statement is factually correct. Always inspect important claims and their original sources.

## Contents

- [What it does](#what-it-does)
- [How the workflow works](#how-the-workflow-works)
- [Key capabilities](#key-capabilities)
- [Technology](#technology)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configure API keys](#configure-api-keys)
- [Run the application](#run-the-application)
- [Run from the terminal](#run-from-the-terminal)
- [Run tests](#run-tests)
- [Live service checks](#live-service-checks)
- [Configuration reference](#configuration-reference)
- [How Reviewer’s Notes work](#how-reviewers-notes-work)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)

## What it does

Give ResearchMind a topic or question. The application creates a research plan, searches for relevant material, extracts notes, drafts a report, and reviews the draft. Completed reports are saved locally and can be reopened from the application sidebar.

## How the workflow works

```mermaid
flowchart TD
    A[Research question] --> B[Intake stage]
    B --> C[Planner]
    C --> D[Subquestions and research plan]
    D --> E[Parallel web searches]
    D --> F[arXiv searches, when enabled]
    E --> G[Source collection and page reading]
    F --> G
    G --> H[Note taker]
    H --> I[Writer]
    I --> J[Critic and citation checks]
    J --> K{Revision needed?}
    K -- Yes --> I
    K -- No --> L[Final report and numbered sources]
    L --> M[Saved report]
```

The pipeline is coordinated in Python; the stages are specialized LLM calls and tool operations, not independent services running as separate processes.

## Key capabilities

- **Research planning:** turns the initial topic into a set of research subquestions.
- **Parallel web research:** runs search work concurrently, subject to the configured worker limit and provider rate limits.
- **Academic-paper discovery:** optionally searches arXiv for each subquestion. The arXiv material is based on paper abstracts and is labelled accordingly in the Sources list.
- **Page reading and extraction:** attempts to obtain page text using available search content, the local HTML/PDF scraper, and Tavily extraction. If full extraction fails, the source may be retained as an excerpt.
- **Evidence notes and report writing:** organizes retrieved material before drafting the report.
- **Critique and revision:** reviews the draft and can request a revision when the configured score threshold is not met.
- **Reviewer’s Notes:** displays review feedback, citation-check findings, and recorded partial-stage failures.
- **Source reuse across subquestions:** one source record can be associated with more than one research subquestion.
- **Report archive:** saves completed reports under `reports/` and makes them available from the Streamlit sidebar.
- **PDF export:** provides PDF export for generated reports.
- **Live topic suggestions:** can show current suggestions from Tavily news, arXiv, and Hacker News; suggestions are cached for 15 minutes and can be refreshed in the UI.

## Technology

- **Python** — application and orchestration
- **Streamlit** — user interface
- **Groq + LangChain** — LLM calls and prompt chains
- **Tavily** — web search and extraction
- **arXiv** — academic-paper search
- **Requests, BeautifulSoup, lxml, Trafilatura, pypdf** — page and document extraction
- **pytest** — automated tests

## Project structure

```text
multi-agent-research-desk/
├── app.py                 # Streamlit user interface
├── agents.py              # Intake, planner, note-taker, writer, and critic chains
├── pipeline.py            # Research workflow and orchestration
├── tools.py               # Search, extraction, sources, report storage, and PDF export
├── check_live.py          # Live checks for configured external services
├── requirements.txt       # Python dependencies
├── .env.example           # Environment-variable template
├── .gitignore
├── .streamlit/
│   └── config.toml        # Streamlit theme configuration
└── tests/
    ├── test_core.py       # Core pipeline and utility tests
    └── test_app.py        # Application-related tests
```

## Requirements

- Python 3.10 or newer is recommended.
- A Groq API key.
- A Tavily API key.
- Internet access for live search and model calls.

## Installation

### Windows (PowerShell)

```powershell
# Move into the project directory
cd path\to\multi-agent-research-desk

# Create a virtual environment
py -m venv .venv

# Activate it
.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation for the current terminal session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
cd path/to/multi-agent-research-desk
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configure API keys

Create a `.env` file in the project root. You can copy `.env.example` and fill in the values:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional model settings (defaults shown)
MAIN_MODEL=openai/gpt-oss-120b
FAST_MODEL=openai/gpt-oss-20b

# Optional behaviour settings
SCORE_THRESHOLD=7.5
ASK_CLARIFYING=true
MAX_WORKERS=3
REPORTS_DIR=reports
```

Get keys from:

- Groq: <https://console.groq.com/keys>
- Tavily: <https://app.tavily.com/>

Keep `.env` private. Do not commit API keys, `.streamlit/secrets.toml`, or other credentials to Git. The repository's `.gitignore` excludes `.env` and local runtime artifacts; check `git status` before pushing.

## Run the application

With the virtual environment activated and dependencies installed:

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal (usually <http://localhost:8501>).

Using `python -m streamlit` is recommended because it invokes Streamlit through the currently active Python environment and avoids some stale-launcher issues that can occur after moving a project folder.

Stop the server with `Ctrl+C` in the terminal.

## Run from the terminal

The pipeline can also be started without the Streamlit interface:

```bash
python pipeline.py
```

The terminal entry point uses the pipeline's built-in execution flow. For interactive research, use the Streamlit application.

## Run tests

Run the offline test suite from the project root:

```bash
python -m pytest -q tests
```

The tests are designed to exercise application and core behaviour without requiring live model/search calls where test doubles are used. A passing offline suite does not replace a live integration test with valid API keys.

## Live service checks

After configuring `.env`, run:

```bash
python check_live.py
```

This script checks the configured live integrations used by the project, including Tavily, arXiv, Hacker News, and page scraping. It is optional, but useful when diagnosing API credentials, network access, or extraction problems.

## Configuration reference

| Variable | Required | Purpose | Default / example |
|---|---:|---|---|
| `GROQ_API_KEY` | Yes | Authenticates Groq model requests | — |
| `TAVILY_API_KEY` | Yes | Authenticates Tavily search/extraction | — |
| `MAIN_MODEL` | No | Model used for planner, writer, and critic | `openai/gpt-oss-120b` |
| `FAST_MODEL` | No | Model used for intake and note-taking | `openai/gpt-oss-20b` |
| `SCORE_THRESHOLD` | No | Critic score below which a revision is triggered | `7.5` |
| `ASK_CLARIFYING` | No | Enables the clarification stage | `true` |
| `MAX_WORKERS` | No | Maximum parallel worker setting | `3` |
| `REPORTS_DIR` | No | Directory used to save reports | `reports` |

If Groq rate limits are reached, lower `MAX_WORKERS` to `1` or `2` and try again.

## How Reviewer’s Notes work

Reviewer’s Notes combine the critic's review with pipeline reliability and citation-check feedback.

- **Claim/citation check:** the application compares cited sentences with the raw text available for the cited source. It checks for signals such as number overlap and wording overlap. Findings are reported and can be fed back into a revision.
- **Partial-result reporting:** failures in search or note-taking tasks are recorded so that incomplete research is more visible.
- **Shared-source handling:** a source discovered for multiple subquestions can be used by each relevant subquestion while retaining one source identifier.

**Important:** the claim check is a fast heuristic, not semantic proof. It can flag a valid paraphrase, and it cannot guarantee that a cited source truly establishes a claim. Review important statements against the original source yourself.

## Known limitations

- arXiv results use abstracts as the source text; they are not a substitute for reading the complete paper.
- Some websites block automated access or expose only partial content. Such sources may be labelled as excerpt-only.
- Citation checking uses text-overlap and number checks; it is not a full independent fact-verification system.
- LLM-generated plans, notes, critiques, and reports can contain errors or omissions.
- Live service availability, model access, rate limits, and search results depend on the external providers.
- Reports are stored locally by default. They are not automatically synchronized to a remote database.

## Troubleshooting

### `No module named streamlit`

Make sure the project's virtual environment is active, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Streamlit points to a different or old Python path

Run Streamlit through the active interpreter:

```bash
python -m streamlit run app.py
```

If the environment was copied from another folder, recreate it in the current project directory and reinstall requirements. Python virtual environments should not be copied between project paths.

### API authentication errors

- Check that `.env` is in the same directory as `app.py`.
- Check that the variable names are spelled exactly as shown.
- Ensure the API keys are active and have the required provider access.
- Restart the Streamlit process after changing `.env`.

### Rate limits or intermittent search failures

Lower `MAX_WORKERS`, retry after the provider's rate-limit window, and inspect Reviewer’s Notes for recorded partial failures.

### Model returns malformed JSON

The application attempts local JSON repair before retrying the model response. If failures continue, inspect the error details and consider using a model configuration that reliably follows the requested structured-output format.

---

## Responsible use

ResearchMind accelerates information discovery and report drafting; it does not replace primary-source reading, expert judgment, or independent verification. Cite and verify original sources before relying on generated research in academic, professional, or high-impact settings.
