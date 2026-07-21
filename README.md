# ResearchMind 🗂️

**A four-agent research desk that searches, reads, writes, and critiques — so you get a sourced report instead of a raw search dump.**

---

## Overview

ResearchMind is a multi-agent research pipeline built on LangChain and Mistral. Give it a topic, and four specialist agents work the case in sequence:

1. **Search Agent** — finds recent, reliable sources on the web (via Tavily).
2. **Reader Agent** — picks the most relevant result and scrapes it for deeper content.
3. **Writer Chain** — drafts a structured report (Introduction, Key Findings, Conclusion, Sources).
4. **Critic Chain** — reviews the report and returns a score, strengths, and areas to improve.

The project ships two ways to run it: a plain CLI (`pipeline.py`) and a styled Streamlit web app (`app.py`) with live progress tracking, an "evidence log" of raw agent output, and LaTeX-safe markdown rendering.

### Key Features
- 🔎 **Live web search** via the Tavily API, returning titles, URLs, and snippets
- 📄 **Deep-dive scraping** of the top result using BeautifulSoup
- ✍️ **Structured report generation** with a fixed, easy-to-scan format
- 🧐 **Automated critique** with a numeric score and concrete feedback
- 🖥️ **Streamlit UI** with a step-by-step "case log," hot topics pulled live from arXiv, and a downloadable `.md` report
- 🧮 LaTeX normalization so model-generated math renders correctly in Streamlit/KaTeX

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Mistral (`mistral-small-2603`) via `langchain-mistralai` |
| Agent framework | LangChain (`create_agent`) |
| Web search | Tavily API |
| Scraping | Requests + BeautifulSoup4 |
| UI | Streamlit |
| Config | python-dotenv |

---

## Project Architecture

```
MULTI-AGENT-RESEARCH/
├── agents.py          # Agent + chain definitions (search, reader, writer, critic)
├── tools.py           # web_search and scrape_url tool implementations
├── pipeline.py        # CLI entry point — runs the full pipeline for a given topic
├── app.py             # Streamlit UI wrapping the same pipeline
├── requirements.txt   # Python dependencies
├── .env               # API keys (keep this out of version control)
└── README.md
```

---

## Prerequisites

- Python 3.10+
- A [Tavily API key](https://tavily.com) (for web search)
- A [Mistral API key](https://mistral.ai) (for the LLM)

---

## Environment Setup

Create a `.env` file in the project root:

```env
TAVILY_API_KEY=your_tavily_key_here
MISTRAL_API_KEY=your_mistral_key_here
```

> ⚠️ Never commit `.env` — make sure it stays out of version control.

---

## Installation & Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the CLI pipeline
python pipeline.py

# 5. Or launch the Streamlit app
streamlit run app.py
```

---

## Usage

**CLI:**
```bash
python pipeline.py
# → prompts: "Enter a research topic:"
```

**Web UI:**
Open the Streamlit app, type a topic (or click one of the live "hot topics" pulled from arXiv), and click **Open the Case**. The case log shows each agent's progress in real time; the final report and reviewer's notes appear below, with a one-click markdown download.

---

## Roadmap / Future Enhancements

- [ ] Multi-source scraping instead of a single top URL
- [ ] Configurable LLM provider (OpenAI/Anthropic/local models)
- [ ] Persistent report history / export to PDF
- [ ] Parallelized search + scrape for faster runs
- [ ] Automated retries/backoff on flaky scrapes (via `tenacity`)

---

## Contributing

Contributions are welcome! Please open an issue to discuss significant changes before submitting a PR. For small fixes, feel free to open a PR directly.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.
