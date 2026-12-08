# ResearchMind 🗂️

Multi-agent research desk: planner → parallel web + arXiv search → note taker → writer → critic.
Every claim in the report is tied to a numbered source, and the Sources list is built by code, not by the model.

## Files
- `tools.py` – web search, scraping, arXiv search, live topics, citations, saving/loading reports, pdf export
- `agents.py` – the llm chains (intake, planner, note taker, writer, critic)
- `pipeline.py` – the steps and the depth presets (also runnable from the terminal)
- `app.py` – Streamlit app
- `check_live.py` – checks that Tavily, arXiv, Hacker News and the page scraper work on your machine
- `.streamlit/config.toml` – light theme, so text is dark and readable even when your browser is in dark mode
- `tests/` – offline tests (fake llm, fake search): `python -m pytest -q tests`

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GROQ_API_KEY and TAVILY_API_KEY
python check_live.py                                   # optional
```

## Run
```bash
streamlit run app.py          # web app
python pipeline.py            # terminal
```

## Sidebar / archive
Every finished report is saved in `reports/` (next to the code) and listed in the sidebar:
click one to open it, ✕ to delete it, "New inquiry" to start fresh.

## arXiv
Tick "Also search arXiv for research papers" (on by default). For every sub-question the top papers are added as sources
(their abstract is the text; they are labelled "arXiv paper (abstract)" in the Sources list).
arXiv allows one request every 3 seconds, so the app spaces its calls automatically.

## Live topics
The suggestions under the form are fetched live (cached 15 min, ↻ refreshes): Tavily news (AI & Tech / Science / Health / Business),
newest arXiv papers, or Hacker News. If a source fails you see the error – nothing is hardcoded as a fallback.

## How a page is read (scraping)
For the top pages of every search, in this order: 1) the text Tavily already read, 2) our own scraper (html **and pdf**, browser headers),
3) Tavily extract (handles 403 / bot protection), 4) the search snippet. A site that fails never stops the run; it is just labelled "excerpt only".

## "model gave broken json"
Model answers are repaired locally (unescaped quotes, cut-off answers, trailing commas, text around the json) before the model is asked again.
If a real failure still happens, the message shows the first characters of what the model sent. Use a bigger `FAST_MODEL` in `.env` if it keeps happening.

## Reliability checks (what the Reviewer's Notes now tell you)
- **Claim check** – every cited sentence is compared with the raw text of the source it cites: numbers must appear in that source,
  and the wording must overlap with it. Claims that fail are listed as "Citation check: ..." and fed back to the writer on a revision.
  It is a fast heuristic (no extra LLM call): it can flag a correct paraphrase, but it will not delete anything from your report.
- **Partial results** – if a search or note-taking job fails, the failure is listed instead of silently shrinking the evidence.
- **Shared sources** – a page found by several sub-questions keeps one id but is now used as evidence for all of them.
