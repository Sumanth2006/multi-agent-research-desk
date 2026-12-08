import streamlit as st
import time
import re
from agents import check_scope
from pipeline import DEPTHS, new_state, run_step
from tools import save_run, list_runs, run_time, delete_run, markdown_to_pdf, live_topics, TOPIC_SOURCES

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · Field Notes",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Live topics - fetched from the internet, nothing is hardcoded ────────────
# an error is never cached, so a failed fetch is retried on the next rerun after the button is used
@st.cache_data(ttl=900, show_spinner=False)
def get_live_topics(source: str, n: int = 5):
    return live_topics(source, n)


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
    {"key": "plan",   "num": "01", "title": "Planner",        "desc": "Breaks the topic into focused sub-questions", "tag": "PLN"},
    {"key": "search", "num": "02", "title": "Search & Read",  "desc": "Parallel search, then scrapes the best pages", "tag": "SRC"},
    {"key": "notes",  "num": "03", "title": "Note-Taker",     "desc": "Extracts cited facts from every source", "tag": "NTS"},
    {"key": "writer", "num": "04", "title": "Writer",         "desc": "Drafts the report from the cited evidence only", "tag": "DFT"},
    {"key": "critic", "num": "05", "title": "Critic",         "desc": "Scores the draft, fills gaps, revises if needed", "tag": "REV"},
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

#MainMenu, footer { visibility: hidden; }
/* Only hide the deploy button and the menu. The header / toolbar must stay, the sidebar open-close arrow lives there. */
header, [data-testid="stHeader"] { background: transparent !important; }
[data-testid="stDecoration"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"],
.stAppDeployButton, [data-testid="stToolbarActions"] { display: none !important; }
/* sidebar arrows: always visible (Streamlit only shows the collapse arrow while the mouse is over the sidebar) and dark */
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {
    visibility: visible !important; opacity: 1 !important;
}
[data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] * { color: var(--ink) !important; fill: var(--ink) !important; opacity: 1 !important; }

/* ── Sidebar / case archive ── every text in it is dark, also when the browser is in dark mode ── */
[data-testid="stSidebar"] { background: var(--paper-deep) !important; border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: var(--ink) !important; opacity: 1 !important; }
[data-testid="stSidebar"] h3 { font-family: 'Fraunces', serif; margin-bottom: 0.2rem; }
[data-testid="stSidebar"] .stButton > button { text-align: left; justify-content: flex-start; font-size: 0.82rem; }
.archive-meta { font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: var(--ink-soft) !important; margin: -0.4rem 0 0.7rem 0.2rem; }

/* button text takes the color of the button (Streamlit paints it with the page text color, dark on dark teal in dark mode) */
.stButton > button p, .stFormSubmitButton > button p, [data-testid="stSidebar"] button p, [data-testid="stSidebar"] button span { color: inherit !important; }
/* captions in the main page */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--ink-soft) !important; opacity: 1 !important; }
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
    "state": None, "meta": {}, "clarify_q": None, "clarified": False,
    "topics_seen": {},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_pipeline():
    st.session_state.results = {}
    st.session_state.state = None
    st.session_state.meta = {}
    st.session_state.running = False
    st.session_state.done = False
    st.session_state.error = None
    st.session_state.start_time = None
    st.session_state.elapsed = None
    st.session_state.clarify_q = None
    st.session_state.clarified = False


def start_pipeline(topic_value: str):
    reset_pipeline()
    st.session_state.topic = topic_value
    depth = st.session_state.get("depth_input", "standard")
    use_arxiv = st.session_state.get("arxiv_input", True)
    st.session_state.state = new_state(topic_value, depth, "", use_arxiv)
    st.session_state.results = st.session_state.state["ui"]
    st.session_state.running = True
    st.session_state.start_time = time.time()


def pick_example(topic_value: str):
    # Runs before the page redraws, so it's safe to set the text box's value here.
    st.session_state.topic_input = topic_value
    start_pipeline(topic_value)


def new_inquiry():
    reset_pipeline()
    st.session_state.topic_input = ""


def open_saved(run: dict):
    # show a finished report from the archive
    reset_pipeline()
    st.session_state.topic = run["topic"]
    st.session_state.topic_input = run["topic"]
    st.session_state.results = run.get("ui") or {"writer": run.get("report", "")}
    st.session_state.meta = {"usage": run.get("usage"), "model": run.get("model", "")}
    st.session_state.elapsed = run.get("elapsed")
    st.session_state.done = True


def delete_saved(path):
    delete_run(path)


# ── Sidebar: case archive (always drawn first) ────────────────────────────────
with st.sidebar:
    st.markdown("### Case archive")
    st.button("＋  New inquiry", key="new_inquiry", use_container_width=True, type="primary",
              on_click=new_inquiry, disabled=st.session_state.running)

    runs = list_runs(30)
    if not runs:
        st.caption("No saved reports yet. Every finished report is saved and listed here.")
    for path, run in runs:
        score = run.get("critique", {}).get("score")
        score_txt = f"{score:.1f}/10" if isinstance(score, (int, float)) else "–"
        label = run["topic"] if len(run["topic"]) <= 34 else run["topic"][:32].rstrip() + "…"
        c_open, c_del = st.columns([5, 1])
        c_open.button(label, key=f"open_{path.stem}", use_container_width=True,
                      disabled=st.session_state.running, on_click=open_saved, args=(run,), help=run["topic"])
        c_del.button("✕", key=f"del_{path.stem}", help="Delete this report",
                     disabled=st.session_state.running, on_click=delete_saved, args=(path,))
        st.markdown(f'<div class="archive-meta">{run_time(path)} · {run.get("depth", "")} · score {score_txt}</div>',
                    unsafe_allow_html=True)


# ── Masthead ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="masthead">
    <div class="masthead-row">
        <span class="masthead-eyebrow">Multi-Agent Research Desk</span>
        <span class="masthead-vol">VOL. 01 — FIELD NOTES</span>
    </div>
    <h1>Research<em>Mind</em></h1>
    <p class="masthead-sub">
        A planner, parallel researchers, a note-taker, a writer and a critic work the same
        case file — every claim in the final report is tied to a numbered source.
    </p>
</div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    with st.form("research_form", clear_on_submit=False):
        topic = st.text_input(
            "Subject of inquiry",
            placeholder="Type any subject you want researched",
            key="topic_input",
        )
        st.radio(
            "Research depth",
            list(DEPTHS),
            index=1,
            horizontal=True,
            key="depth_input",
            format_func=lambda d: {"quick": "Quick · ~1 min", "standard": "Standard · ~2 min", "deep": "Deep · ~4 min"}[d],
        )
        st.checkbox("Also search arXiv for research papers", value=True, key="arxiv_input")
        submitted = st.form_submit_button(
            "Open the Case",
            use_container_width=True,
            disabled=st.session_state.running,
        )

    # live topics: fresh from the internet every 15 minutes, or on demand with the refresh button
    st.markdown('<span class="chip-label">TRENDING RIGHT NOW — LIVE →</span>', unsafe_allow_html=True)
    c_src, c_ref = st.columns([6, 1])
    source = c_src.radio("Topic source", TOPIC_SOURCES, horizontal=True, key="topic_source", label_visibility="collapsed")
    if c_ref.button("↻", key="refresh_topics", help="Fetch fresh topics", disabled=st.session_state.running):
        get_live_topics.clear()

    live, why = [], ""
    if st.session_state.running:
        live = st.session_state.topics_seen.get(source, [])        # do not hit the network in the middle of a run
    else:
        try:
            with st.spinner("Loading live topics…"):
                live = get_live_topics(source, 5)
            st.session_state.topics_seen[source] = live
        except Exception as e:
            why = f"{type(e).__name__}: {str(e)[:90]}"
    if why:
        st.caption(f"Could not load live topics from {source} ({why}). Press ↻ to retry or pick another source.")

    for i, topic_full in enumerate(live):
        label = topic_full if len(topic_full) <= 78 else topic_full[:76].rstrip() + "…"
        st.button(label, key=f"chip_{i}", type="secondary", use_container_width=True,
                  disabled=st.session_state.running, on_click=pick_example, args=(topic_full,),
                  help=topic_full if label != topic_full else None)

    if st.session_state.done and not st.session_state.running:
        st.write("")
        if st.button("↺  Close file & start a new inquiry", type="secondary"):
            new_inquiry()
            st.rerun()


SPINNERS = {
    "plan": "Planner is splitting the case into questions…",
    "search": "Search agents are working the leads in parallel…",
    "notes": "Note-Taker is pulling cited facts from the sources…",
    "writer": "Writer is drafting the report…",
    "critic": "Critic is reviewing the file (may send it back for a rewrite)…",
}


def render_case_log(slot):
    with slot.container():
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


with col_pipeline:
    log_slot = st.empty()
render_case_log(log_slot)


# ── Kick off pipeline ──────────────────────────────────────────────────────────
if submitted:
    if not topic.strip():
        st.warning("Enter a subject before opening the case.")
    else:
        start_pipeline(topic.strip())
        st.rerun()

# ── Clarifying question (only when the intake check says the topic is ambiguous) ─
if st.session_state.clarify_q and not st.session_state.running and not st.session_state.error:
    with st.container(border=True):
        st.markdown('<div class="panel-label navy">One quick question before we start</div>', unsafe_allow_html=True)
        st.markdown(st.session_state.clarify_q)
        answer = st.text_input("Your answer (optional)", key="clarify_answer")
        c1, c2 = st.columns(2)
        go = c1.button("Continue with my answer", type="primary", use_container_width=True)
        skip = c2.button("Skip & research as-is", use_container_width=True)
        if go or skip:
            st.session_state.state["context"] = answer.strip() if go else ""
            st.session_state.clarify_q = None
            st.session_state.running = True
            st.rerun()

# ── Run ONE pending step per rerun, then rerun again (the case log updates after every step) ──
if st.session_state.running and not st.session_state.error:
    results = st.session_state.results
    topic_val = st.session_state.topic
    next_step = next((s for s in STEP_KEYS if s not in results), None)

    try:
        if not st.session_state.clarified:
            st.session_state.clarified = True
            with st.spinner("Checking the scope of your question…"):
                question = check_scope(topic_val)
            if question:
                st.session_state.clarify_q = question
                st.session_state.running = False
                st.rerun()

        if next_step:
            with st.spinner(SPINNERS[next_step]):
                run_step(next_step, st.session_state.state)

        if next_step == "critic" or next_step is None:
            final = st.session_state.state
            st.session_state.meta = {"usage": final["usage"], "model": final["model"]}
            st.session_state.elapsed = final["elapsed"]
            save_run(final)
            st.session_state.running = False
            st.session_state.done = True

        st.rerun()

    except Exception as e:
        st.session_state.error = f"{next_step or 'pipeline'} step failed: {type(e).__name__}: {e}"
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
@st.cache_data(show_spinner=False)
def make_pdf(md_text: str):
    try:
        return markdown_to_pdf(md_text)
    except Exception:
        return None


r = st.session_state.results

if r and not st.session_state.error:
    header_col, meta_col = st.columns([3, 1])
    with header_col:
        st.markdown('<div class="section-heading">Findings</div>', unsafe_allow_html=True)
    with meta_col:
        if st.session_state.elapsed:
            st.markdown(f'<div class="elapsed-tag">Closed in {st.session_state.elapsed}s</div>', unsafe_allow_html=True)

    raw_tabs = [(k, label) for k, label in (("plan", "Plan"), ("search", "Sources"), ("notes", "Evidence notes")) if k in r]
    if raw_tabs:
        with st.expander("Evidence log — plan, sources and extracted facts", expanded=False):
            tabs = st.tabs([label for _, label in raw_tabs])
            for tab, (key, _) in zip(tabs, raw_tabs):
                with tab:
                    st.markdown(r[key])

    if "writer" in r:
        with st.container(border=True, key="report_container"):
            st.markdown('<div class="panel-label navy">Final Report</div>', unsafe_allow_html=True)
            st.markdown(normalize_latex(r["writer"]))

        # the draft is shown first, downloads appear once the critic has finished
        if "critic" in r:
            d1, d2, _ = st.columns([1, 1, 3])
            stamp = int(time.time())
            d1.download_button("Download (.md)", data=r["writer"], file_name=f"research_report_{stamp}.md",
                               mime="text/markdown", use_container_width=True)
            pdf = make_pdf(r["writer"])
            if pdf:
                d2.download_button("Download (.pdf)", data=pdf, file_name=f"research_report_{stamp}.pdf",
                                   mime="application/pdf", use_container_width=True)

    if "critic" in r:
        with st.container(border=True, key="feedback_container"):
            st.markdown('<div class="panel-label forest">Reviewer\'s Notes</div>', unsafe_allow_html=True)
            st.markdown(normalize_latex(r["critic"]))

    u = st.session_state.meta.get("usage")
    if u:
        st.caption(f"{u['llm_calls']} LLM calls · {u['total_tokens']:,} tokens · model {st.session_state.meta.get('model', '')}")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind — a case-file for every question. Multi-agent research pipeline · Groq · Streamlit
</div>
""", unsafe_allow_html=True)