import os
import sys
from pathlib import Path

os.environ.setdefault("GROQ_API_KEY", "test")
os.environ.setdefault("TAVILY_API_KEY", "test")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest
import tools
from tests.test_core import fake, FakeChain          #the same fake llm + fake search
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TOPICS = ["Chip makers race to build bigger AI clusters", "New battery chemistry doubles EV range"]


@pytest.fixture
def env(tmp_path, monkeypatch, fake):
    monkeypatch.setattr(tools, "REPORTS_DIR", str(tmp_path))
    monkeypatch.setattr(tools, "live_topics", lambda source, n=5: list(TOPICS))
    import streamlit as st
    st.cache_data.clear()                        #the app caches live topics for 15 minutes
    return tmp_path


def labels(at):
    return [b.label for b in at.button]


def open_case(at, topic="Test topic"):
    at.text_input(key="topic_input").set_value(topic)
    [b for b in at.button if "Open the Case" in b.label][0].click()
    return at.run()


def test_sidebar_is_there_from_the_start_and_during_a_run(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert [m.value for m in at.sidebar.markdown][0] == "### Case archive"
    assert "No saved reports yet" in at.sidebar.caption[0].value

    open_case(at)
    assert not at.exception and at.session_state.done
    assert any(b.label == "Test topic" for b in at.sidebar.button)       #archive shows the new report


def test_live_topics_are_shown_and_start_a_run(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    chips = [b for b in at.button if b.label in TOPICS]
    assert len(chips) == 2                                                #comes from live_topics, not a hardcoded list
    chips[0].click(); at.run()
    assert at.session_state.done and at.session_state.topic == TOPICS[0]


def test_live_topics_failure_is_shown_not_faked(env, monkeypatch):
    def boom(source, n=5):
        raise RuntimeError("no network")
    monkeypatch.setattr(tools, "live_topics", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Could not load live topics" in c.value for c in at.caption)
    assert not [b for b in at.button if b.key and b.key.startswith("chip_")]


def test_arxiv_checkbox_reaches_the_pipeline(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.checkbox(key="arxiv_input").set_value(False)
    open_case(at)
    state = at.session_state.state
    assert state["use_arxiv"] is False and all(s["kind"] == "web" for s in state["sources"])

    at2 = AppTest.from_file(APP, default_timeout=60).run()
    open_case(at2)
    assert any(s["kind"] == "arxiv" for s in at2.session_state.state["sources"])


def test_open_and_delete_from_archive(env):
    at = AppTest.from_file(APP, default_timeout=60).run()
    open_case(at, "First topic")
    [b for b in at.sidebar.button if "New inquiry" in b.label][0].click(); at.run()
    assert not at.session_state.results

    [b for b in at.sidebar.button if b.label == "First topic"][0].click(); at.run()
    assert at.session_state.done and at.session_state.topic == "First topic"
    assert "## Sources" in " ".join(m.value for m in at.markdown)         #saved report is shown again

    [b for b in at.sidebar.button if b.label == "✕"][0].click(); at.run()
    assert tools.list_runs() == [] and not any(b.label == "First topic" for b in at.sidebar.button)


def test_clarifying_question_flow(env, monkeypatch):
    import agents
    monkeypatch.setattr(agents, "scope_chain",
                        FakeChain(lambda i: '{"needs_clarification": true, "clarifying_question": "Which region?"}'))
    at = AppTest.from_file(APP, default_timeout=60).run()
    open_case(at)
    assert at.session_state.clarify_q == "Which region?"
    [b for b in at.button if "Skip" in b.label][0].click(); at.run()
    assert not at.exception and at.session_state.done
