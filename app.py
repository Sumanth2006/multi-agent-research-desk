import streamlit as st
import time
import re
import urllib.request
import xml.etree.ElementTree as ET
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · Field Notes",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Live "hot topics" — pulled for free from arXiv's public API, no key needed ─
FALLBACK_TOPICS = ["LLM agents 2025", "CRISPR gene editing", "Fusion energy progress"]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_hot_topics(n: int = 3):
    """Pull the most recently submitted arXiv paper titles as live 'hot topics'.
    Free, public, no API key. Cached for an hour so reruns don't re-hit the API.
    Falls back to a static list if the request fails for any reason (offline, etc).
    """
    url = (
        "http://export.arxiv.org/api/query?"
        "search_query=cat:cs.AI+OR+cat:cs.CL+OR+cat:cs.LG+OR+cat:q-bio.GN&"
        "sortBy=submittedDate&sortOrder=descending&max_results=25"
    )
    try:
        with urllib.request.urlopen(url, timeout=6) as resp:
            data = resp.read()
        root = ET.fromstring(data)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        titles = []
        for entry in root.findall("atom:entry", ns):
            title_el = entry.find("atom:title", ns)
            if title_el is not None and title_el.text:
                title = " ".join(title_el.text.split())  # collapse newlines/whitespace
                if title and title not in titles:
                    titles.append(title)
        return titles[:n] if titles else FALLBACK_TOPICS
    except Exception:
        return FALLBACK_TOPICS

def normalize_latex(text: str) -> str:
    """Fix LLM-generated LaTeX so Streamlit's markdown/KaTeX renders it correctly.

    Two problems this solves:
    1. \\[ ... \\] and \\( ... \\) aren't recognized as math delimiters by Streamlit's
       markdown — only $$ ... $$ and $ ... $ are. Left as-is, Markdown treats the
       backslashes as escape characters and silently strips them (\\[ -> [, \\\\ -> \\),
       which is exactly the mangled output this fixes.
    2. KaTeX doesn't support the `align`/`align*` LaTeX environment, only `aligned`.
    """
    if not text:
        return text
    text = re.sub(r'\\\[(.*?)\\\]', lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n", text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', lambda m: f"${m.group(1).strip()}$", text, flags=re.DOTALL)
    for env in ("align*", "align"):
        text = text.replace(f"\\begin{{{env}}}", "\\begin{aligned}")
        text = text.replace(f"\\end{{{env}}}", "\\end{aligned}")
    return text


# ── Pipeline definition ────────────────────────────────────────────────────────
STEPS = [
    {"key": "search", "num": "01", "title": "Search Agent", "desc": "Gathers recent web information", "tag": "SRC"},
    {"key": "reader", "num": "02", "title": "Reader Agent", "desc": "Scrapes & extracts deep content", "tag": "DIG"},
    {"key": "writer", "num": "03", "title": "Writer Chain", "desc": "Drafts the full research report", "tag": "DFT"},
    {"key": "critic", "num": "04", "title": "Critic Chain", "desc": "Reviews & scores the report", "tag": "REV"},
]
STEP_KEYS = [s["key"] for s in STEPS]

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700;9..144,900&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --paper: #F5F6F1;
    --paper-deep: #EBEDE5;
    --ink: #1B211D;
    --ink-soft: #4E564C;
    --navy: #1F6F63;
    --navy-soft: #268573;
    --amber: #D68A2B;
    --forest: #3E7D4C;
    --crimson: #C1473F;
    --rule: #D7DAD0;
}

html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--ink); }

.stApp {
    background-color: var(--paper);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2.2rem 3rem 4rem; max-width: 1180px; }

/* ── Masthead ── */
.masthead {
    border-top: 3px solid var(--navy);
    border-bottom: 1px solid var(--navy);
    padding: 0.9rem 0 1.1rem;
    margin-bottom: 0.4rem;
}
.masthead-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.masthead-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    color: var(--navy);
}
.masthead-vol {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    color: var(--ink-soft);
}
.masthead h1 {
    font-family: 'Fraunces', serif;
    font-optical-sizing: auto;
    font-size: clamp(2.6rem, 5.2vw, 4.2rem);
    font-weight: 900;
    font-style: normal;
    line-height: 0.98;
    letter-spacing: -0.02em;
    color: var(--ink);
    margin: 0.25rem 0 0.5rem;
}
.masthead h1 em {
    font-style: italic;
    font-weight: 400;
    color: var(--navy);
}
.masthead-sub {
    font-size: 0.98rem;
    font-weight: 400;
    color: var(--ink-soft);
    max-width: 560px;
    line-height: 1.6;
    border-left: 2px solid var(--amber);
    padding-left: 0.9rem;
}

.section-heading {
    font-family: 'Fraunces', serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--ink);
    margin: 1.6rem 0 0.9rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.section-heading::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--rule);
}

/* ── Input card (styles Streamlit's actual form container) ── */
[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 1.7rem 2rem 1.3rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 0 var(--rule), 0 10px 24px rgba(30,35,31,0.05);
}

.stTextInput > div > div > input {
    background: #FDFEFC !important;
    border: 1px solid var(--rule) !important;
    border-radius: 4px !important;
    color: var(--ink) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 0.9rem !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}
.stTextInput > div > div > input:focus {
    border-color: var(--navy) !important;
    box-shadow: 0 0 0 3px rgba(40,56,79,0.1) !important;
}
.stTextInput > label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.15em !important;
    text-transform: uppercase !important;
    color: var(--navy) !important;
    font-weight: 700 !important;
}

/* ── Buttons ── */
.stButton > button, .stFormSubmitButton > button {
    background: var(--navy) !important;
    color: var(--paper) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.7rem 2rem !important;
    cursor: pointer !important;
    transition: background 0.15s, transform 0.1s !important;
    width: 100%;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: var(--navy-soft) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active, .stFormSubmitButton > button:active { transform: translateY(0) !important; }
.stButton > button:disabled, .stFormSubmitButton > button:disabled {
    background: var(--rule) !important; color: #8A8672 !important;
}

button[kind="secondary"] {
    background: transparent !important;
    border: 1px dashed var(--rule) !important;
    color: var(--ink-soft) !important;
    box-shadow: none !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 500 !important;
    font-size: 0.74rem !important;
    padding: 0.32rem 0.85rem !important;
    text-transform: none;
}
button[kind="secondary"]:hover {
    border-color: var(--navy) !important;
    color: var(--navy) !important;
    background: rgba(40,56,79,0.05) !important;
}

/* ── Pipeline step cards (index cards) ── */
.step-card {
    background: #FFFFFF;
    border: 1px solid var(--rule);
    border-left: 3px solid var(--rule);
    border-radius: 3px;
    padding: 0.85rem 1.1rem 0.85rem 1rem;
    margin-bottom: 0.7rem;
    position: relative;
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.8rem;
    transition: border-color 0.25s, background 0.25s;
}
.step-card.active { border-left-color: var(--amber); background: #FBF0DC; }
.step-card.done    { border-left-color: var(--forest); }
.step-card.error   { border-left-color: var(--crimson); background: #FBEAE8; }

.step-left { display: flex; gap: 0.75rem; align-items: flex-start; }
.step-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    color: var(--ink-soft);
    background: var(--paper-deep);
    border: 1px solid var(--rule);
    border-radius: 3px;
    padding: 0.15rem 0.4rem;
    margin-top: 0.1rem;
    white-space: nowrap;
}
.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--ink-soft);
    opacity: 0.8;
    margin-right: 0.3rem;
}
.step-title { font-family: 'Fraunces', serif; font-size: 1rem; font-weight: 700; color: var(--ink); }
.step-desc { font-size: 0.78rem; color: var(--ink-soft); margin-top: 0.15rem; }

/* rubber stamp badge — the signature element */
.stamp {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.28rem 0.55rem;
    border: 2px solid currentColor;
    border-radius: 4px;
    white-space: nowrap;
    transform: rotate(-3deg);
    flex-shrink: 0;
}
.stamp.waiting { color: #A19C86; border-style: dashed; border-color: #C4BFAC; opacity: 0.8; }
.stamp.running { color: var(--amber); animation: stampPulse 1.4s ease-in-out infinite; }
.stamp.done    { color: var(--forest); transform: rotate(-4deg); }
.stamp.error   { color: var(--crimson); transform: rotate(2deg); }
@keyframes stampPulse {
    0%, 100% { opacity: 0.75; transform: rotate(-3deg) scale(1); }
    50%      { opacity: 1;    transform: rotate(-3deg) scale(1.05); }
}

/* ── Result panels ── */
.result-panel { background: #FFFFFF; border: 1px solid var(--rule); border-radius: 4px; padding: 1.4rem 1.6rem; }
.result-content {
    font-size: 0.85rem;
    line-height: 1.75;
    color: var(--ink-soft);
    white-space: pre-wrap;
    font-family: 'JetBrains Mono', monospace;
    max-height: 420px;
    overflow-y: auto;
}

.st-key-report_container {
    background: #FFFFFF;
    border: 1px solid var(--rule) !important;
    border-left: 3px solid var(--navy) !important;
    border-radius: 8px !important;
    padding: 1.6rem 1.9rem !important;
    margin-top: 1rem;
}
.st-key-feedback_container {
    background: #FFFFFF;
    border: 1px solid var(--rule) !important;
    border-left: 3px solid var(--forest) !important;
    border-radius: 8px !important;
    padding: 1.6rem 1.9rem !important;
    margin-top: 1rem;
}
.error-panel {
    background: #FBEAE8;
    border: 1px solid var(--crimson);
    border-radius: 3px;
    padding: 1.5rem 1.9rem;
    margin-top: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #7A2E27;
}
.panel-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 1.1rem;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--rule);
}
.panel-label.navy   { color: var(--navy); }
.panel-label.forest { color: var(--forest); }
.panel-label.red    { color: var(--crimson); border-color: var(--crimson); }

.stSpinner > div { color: var(--navy) !important; }

/* ── Force readable text color on rendered markdown (report / reviewer notes) ── */
[data-testid="stMarkdownContainer"] {
    color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] em,
[data-testid="stMarkdownContainer"] blockquote {
    color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
    font-family: 'Fraunces', serif !important;
    font-weight: 700 !important;
}
[data-testid="stMarkdownContainer"] a {
    color: var(--navy) !important;
    text-decoration: underline;
}
[data-testid="stMarkdownContainer"] code {
    color: var(--crimson) !important;
    background: var(--paper-deep) !important;
}
.st-key-report_container [data-testid="stMarkdownContainer"],
.st-key-feedback_container [data-testid="stMarkdownContainer"] {
    line-height: 1.75;
}

details summary {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.74rem !important;
    color: var(--ink-soft) !important;
    letter-spacing: 0.08em !important;
    cursor: pointer;
}

.chip-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    color: var(--ink-soft);
    letter-spacing: 0.1em;
    margin-right: 0.4rem;
}

.notice {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--ink-soft);
    text-align: center;
    margin-top: 3rem;
    letter-spacing: 0.06em;
    opacity: 0.7;
}

.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    letter-spacing: 0.06em;
    color: var(--ink-soft);
}

.elapsed-tag {
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--ink-soft);
    margin-top: 1.6rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helper: render a step card ────────────────────────────────────────────────
def step_card(step, state):
    stamp_label = {"waiting": "PENDING", "running": "IN PROGRESS", "done": "COMPLETE", "error": "FAILED"}[state]
    card_cls = {"waiting": "", "running": "active", "done": "done", "error": "error"}[state]
    st.markdown(f"""
    <div class="step-card {card_cls}">
        <div class="step-left">
            <span class="step-tag">{step['tag']}</span>
            <div>
                <div><span class="step-num">{step['num']}</span><span class="step-title">{step['title']}</span></div>
                <div class="step-desc">{step['desc']}</div>
            </div>
        </div>
        <div class="stamp {state}">{stamp_label}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
defaults = {
    "results": {}, "running": False, "done": False, "error": None,
    "topic": "", "start_time": None, "elapsed": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_pipeline():
    st.session_state.results = {}
    st.session_state.running = False
    st.session_state.done = False
    st.session_state.error = None
    st.session_state.start_time = None
    st.session_state.elapsed = None


def start_pipeline(topic_value: str):
    st.session_state.topic = topic_value
    st.session_state.results = {}
    st.session_state.running = True
    st.session_state.done = False
    st.session_state.error = None
    st.session_state.start_time = time.time()


def pick_example(topic_value: str):
    # Runs before the page redraws, so it's safe to set the text box's value here.
    st.session_state.topic_input = topic_value
    start_pipeline(topic_value)


# ── Masthead ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="masthead">
    <div class="masthead-row">
        <span class="masthead-eyebrow">Multi-Agent Research Desk</span>
        <span class="masthead-vol">VOL. 01 — FIELD NOTES</span>
    </div>
    <h1>Research<em>Mind</em></h1>
    <p class="masthead-sub">
        Four specialist agents work the same case file — searching, digging through
        sources, drafting findings, and reviewing the final report before it's filed.
    </p>
</div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    with st.form("research_form", clear_on_submit=False):
        topic = st.text_input(
            "Subject of inquiry",
            placeholder="e.g. Quantum computing breakthroughs in 2025",
            key="topic_input",
        )
        submitted = st.form_submit_button(
            "Open the Case",
            use_container_width=True,
            disabled=st.session_state.running,
        )

    hot_topics = fetch_hot_topics(3)
    st.markdown('<span class="chip-label">HOT TOPICS — LIVE FROM ARXIV →</span>', unsafe_allow_html=True)
    chip_cols = st.columns(len(hot_topics))
    for i, topic_full in enumerate(hot_topics):
        label = topic_full if len(topic_full) <= 46 else topic_full[:44].rstrip() + "…"
        with chip_cols[i]:
            st.button(
                label, key=f"chip_{i}", type="secondary",
                disabled=st.session_state.running,
                on_click=pick_example, args=(topic_full,),
                help=topic_full if label != topic_full else None,
            )

    if st.session_state.done and not st.session_state.running:
        st.write("")
        if st.button("↺  Close file & start a new inquiry", type="secondary"):
            reset_pipeline()
            st.rerun()

with col_pipeline:
    st.markdown('<div class="section-heading">Case Log</div>', unsafe_allow_html=True)

    if st.session_state.running:
        n_done = len([k for k in STEP_KEYS if k in st.session_state.results])
        st.progress(n_done / len(STEP_KEYS))

    first_missing = next((s for s in STEP_KEYS if s not in st.session_state.results), None)
    for step in STEPS:
        key = step["key"]
        if key in st.session_state.results:
            state = "done"
        elif st.session_state.error:
            state = "error" if key == first_missing else "waiting"
        elif st.session_state.running and key == first_missing:
            state = "running"
        else:
            state = "waiting"
        step_card(step, state)


# ── Kick off pipeline ──────────────────────────────────────────────────────────
if submitted:
    if not topic.strip():
        st.warning("Enter a subject before opening the case.")
    else:
        start_pipeline(topic.strip())
        st.rerun()

# ── Execute exactly ONE pending step per rerun, then rerun again ───────────────
if st.session_state.running and not st.session_state.error:
    results = st.session_state.results
    topic_val = st.session_state.topic
    next_step = next((s for s in STEP_KEYS if s not in results), None)

    try:
        if next_step == "search":
            with st.spinner("Search Agent is working the leads…"):
                search_agent = build_search_agent()
                sr = search_agent.invoke({
                    "messages": [("user", f"Find recent, reliable and detailed information about: {topic_val}")]
                })
                results["search"] = sr["messages"][-1].content

        elif next_step == "reader":
            with st.spinner("Reader Agent is digging through sources…"):
                reader_agent = build_reader_agent()
                rr = reader_agent.invoke({
                    "messages": [("user",
                        f"Based on the following search results about '{topic_val}', "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{results['search'][:800]}"
                    )]
                })
                results["reader"] = rr["messages"][-1].content

        elif next_step == "writer":
            with st.spinner("Writer Chain is drafting the report…"):
                research_combined = (
                    f"SEARCH RESULTS:\n{results['search']}\n\n"
                    f"DETAILED SCRAPED CONTENT:\n{results['reader']}"
                )
                results["writer"] = writer_chain.invoke({
                    "topic": topic_val,
                    "research": research_combined
                })

        elif next_step == "critic":
            with st.spinner("Critic Chain is reviewing the file…"):
                results["critic"] = critic_chain.invoke({"report": results["writer"]})

        st.session_state.results = results

        if next_step == "critic":
            st.session_state.running = False
            st.session_state.done = True
            st.session_state.elapsed = round(time.time() - st.session_state.start_time, 1)

        st.rerun()

    except Exception as e:
        st.session_state.error = f"{next_step} step failed: {e}"
        st.session_state.running = False
        st.rerun()


# ── Error display ────────────────────────────────────────────────────────────
if st.session_state.error:
    st.markdown(f"""
    <div class="error-panel">
        <div class="panel-label red">Case Interrupted</div>
        {st.session_state.error}
    </div>
    """, unsafe_allow_html=True)
    if st.button("↺  Reopen the case", type="secondary"):
        reset_pipeline()
        st.rerun()


# ── Results display ───────────────────────────────────────────────────────────
r = st.session_state.results

if r and not st.session_state.error:
    header_col, meta_col = st.columns([3, 1])
    with header_col:
        st.markdown('<div class="section-heading">Findings</div>', unsafe_allow_html=True)
    with meta_col:
        if st.session_state.elapsed:
            st.markdown(f'<div class="elapsed-tag">Closed in {st.session_state.elapsed}s</div>', unsafe_allow_html=True)

    raw_tabs = [k for k in ("search", "reader") if k in r]
    if raw_tabs:
        with st.expander("Evidence log — raw agent outputs", expanded=False):
            tabs = st.tabs([t.capitalize() + " Agent" for t in raw_tabs])
            for tab, key in zip(tabs, raw_tabs):
                with tab:
                    st.markdown(
                        f'<div class="result-panel"><div class="result-content">{r[key]}</div></div>',
                        unsafe_allow_html=True,
                    )

    if "writer" in r:
        with st.container(border=True, key="report_container"):
            st.markdown('<div class="panel-label navy">Final Report</div>', unsafe_allow_html=True)
            st.markdown(normalize_latex(r["writer"]))

        st.download_button(
            label="Download report (.md)",
            data=r["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
        )

    if "critic" in r:
        with st.container(border=True, key="feedback_container"):
            st.markdown('<div class="panel-label forest">Reviewer\'s Notes</div>', unsafe_allow_html=True)
            st.markdown(normalize_latex(r["critic"]))


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind — a case-file for every question. LangChain multi-agent pipeline · Streamlit
</div>
""", unsafe_allow_html=True)