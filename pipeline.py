import os
import time
from concurrent.futures import ThreadPoolExecutor
from agents import (UsageCounter, check_scope, plan_research, take_notes, write_report,
                    critique_report, format_evidence, MAIN_MODEL)
from tools import gather, normalize_url, domain, clean_citations, finalize_report, save_run, verify_citations

#critic score below this -> research the gaps and rewrite
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "7.5"))
#parallel jobs - lower to 1 or 2 if groq gives rate limit errors
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))

#arxiv = how many arxiv papers per sub-question (only used when arxiv is switched on)
DEPTHS = {
    "quick":    {"sub_questions": 2, "results": 4, "pages": 2, "arxiv": 2, "revisions": 0, "followups": 0, "words": 600},
    "standard": {"sub_questions": 4, "results": 5, "pages": 2, "arxiv": 3, "revisions": 1, "followups": 2, "words": 1100},
    "deep":     {"sub_questions": 6, "results": 6, "pages": 3, "arxiv": 4, "revisions": 2, "followups": 3, "words": 1600},
}

STEPS = ["plan", "search", "notes", "writer", "critic"]
STEP_TITLES = {
    "plan": "planner is breaking the topic into sub-questions",
    "search": "search agents are searching and reading pages in parallel",
    "notes": "note taker is extracting cited facts",
    "writer": "writer is drafting the report",
    "critic": "critic is reviewing the report",
}


def new_state(topic : str, depth : str = "standard", context : str = "", use_arxiv : bool = True) -> dict:
    return {
        "topic": topic, "depth": depth, "context": context, "use_arxiv": use_arxiv,
        "plan": {}, "sources": [], "seen": [], "findings": [], "errors": [],
        "draft": "", "removed": 0, "report": "", "critique": {},
        "score_history": [], "revision_rounds": 0, "stats": {},
        "ui": {},                     #text shown in the app for every step
        "usage_counter": UsageCounter(), "usage": {},
        "start": time.time(), "elapsed": 0, "model": "groq:" + MAIN_MODEL,
    }


def run_parallel(fn, items : list, errors : list = None, stage : str = "", describe=str) -> list:
    #runs fn on every item at the same time, an item that fails gives None (same as before)
    #but the failure is no longer lost: it is appended to `errors` so the app can show a partial result honestly
    def safe(item):
        try:
            return fn(item)
        except Exception as e:
            print("job failed :", e)
            if errors is not None:
                try:
                    label = describe(item)
                except Exception:
                    label = "?"
                errors.append({"stage": stage, "item": label, "error": f"{type(e).__name__}: {str(e)[:160]}"})
            return None

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        return list(pool.map(safe, items))


def add_source(state : dict, raw : dict, q_index : int):
    key = normalize_url(raw["url"])
    if key in state["seen"]:
        #same page already found by another sub-question: keep one source id, but remember that this
        #question can use it too (before, the second question simply lost the evidence)
        existing = state["sources"][state["seen"].index(key)]
        if q_index not in existing["qs"]:
            existing["qs"].append(q_index)
        return
    state["seen"].append(key)
    state["sources"].append({"id": len(state["sources"]) + 1, "q": q_index, "qs": [q_index], **raw})


def sources_for(state : dict, q_index : int) -> list:
    return [s for s in state["sources"] if q_index in s.get("qs", [s["q"]])]


def search_all(state : dict, queries : list, offset : int = 0):
    #one parallel search thread per query, results go into the state as numbered sources
    d = DEPTHS[state["depth"]]
    results = run_parallel(lambda q: gather(q["search_query"], d["results"], d["pages"],
                                            state["use_arxiv"], d["arxiv"]), queries,
                           state.setdefault("errors", []), "search", lambda q: q["search_query"])
    for i, raws in enumerate(results):
        for raw in raws or []:
            add_source(state, raw, offset + i)


#---------------- text shown in the app ----------------

def render_plan(plan : dict) -> str:
    lines = [f"**Brief:** {plan['brief']}", ""]
    for i, q in enumerate(plan["sub_questions"], 1):
        lines.append(f"{i}. **{q['question']}**  \n   _search:_ `{q['search_query']}`")
    return "\n".join(lines)


def source_kind(s : dict) -> str:
    if s.get("kind") == "arxiv":
        return "arXiv abstract"
    return "full page" if s["fetched"] else "excerpt"


def render_sources(sources : list) -> str:
    papers = sum(1 for s in sources if s.get("kind") == "arxiv")
    full = sum(1 for s in sources if s["fetched"] and s.get("kind") != "arxiv")
    excerpts = len(sources) - papers - full
    domains = {domain(s["url"]) for s in sources}
    lines = [f"**{len(sources)} unique sources** from {len(domains)} domains — {full} pages read in full, "
             f"{excerpts} excerpt only, {papers} arXiv papers.", ""]
    for s in sources:
        lines.append(f"- **[{s['id']}]** [{s['title']}]({s['url']}) — {domain(s['url'])} · _{source_kind(s)}_")
    return "\n".join(lines)


def render_critique(c : dict, history : list, stats : dict, errors : list = None) -> str:
    trail = ""
    if len(history) > 1:
        trail = " (revised: " + " → ".join(f"{h:.1f}" for h in history) + ")"
    out = [f"**Score: {c['score']:.1f}/10**{trail}", ""]
    if c["strengths"]:
        out += ["**Strengths**"] + [f"- {s}" for s in c["strengths"]] + [""]
    todo = c["improvements"] + [f"Unsupported: {u}" for u in c["unsupported_claims"]]
    if todo:
        out += ["**Areas to improve**"] + [f"- {t}" for t in todo] + [""]
    if c["verdict"]:
        out += [f"**Verdict:** {c['verdict']}", ""]
    if errors:
        out += ["**⚠ Partial results** — some research jobs failed, so parts of the evidence may be missing:"]
        out += [f"- {e['stage']}: {e['item']} — {e['error']}" for e in errors[:8]]
        out += [""]
    out.append(f"_Automatic checks: {stats['cited_sources']} sources cited · "
               f"{stats['invalid_citations_removed']} invalid citations removed · "
               f"{stats.get('unverified_claims', 0)} claims not confirmed by their cited source · "
               f"{stats['uncited_paragraphs']} of {stats['substantive_paragraphs']} paragraphs without a citation._")
    return "\n".join(out)


#---------------- the steps ----------------
#every step takes the state, does its job and writes its result back into the state

def step_plan(state : dict):
    d = DEPTHS[state["depth"]]
    state["plan"] = plan_research(state["topic"], state["context"], d["sub_questions"], state["usage_counter"])
    state["ui"]["plan"] = render_plan(state["plan"])


def step_search(state : dict):
    search_all(state, state["plan"]["sub_questions"])

    if not state["sources"]:
        why = f" Last error: {state['errors'][-1]['error']}" if state.get("errors") else ""
        raise RuntimeError("No usable sources were found. Check TAVILY_API_KEY and your connection, or rephrase the topic." + why)
    state["ui"]["search"] = render_sources(state["sources"])


def step_notes(state : dict):
    subs = state["plan"]["sub_questions"]

    notes = run_parallel(lambda i: take_notes(subs[i]["question"], sources_for(state, i), state["usage_counter"]),
                         list(range(len(subs))), state.setdefault("errors", []), "notes", lambda i: subs[i]["question"])
    for i, q in enumerate(subs):
        n = notes[i] or {"findings": [], "gaps": "note taking failed"}
        state["findings"].append({"question": q["question"], "findings": n["findings"], "gaps": n["gaps"]})

    if not any(block["findings"] for block in state["findings"]):
        raise RuntimeError("The sources had no usable facts for this topic. Try a more specific topic.")
    state["ui"]["notes"] = format_evidence(state["findings"])


def step_writer(state : dict):
    d = DEPTHS[state["depth"]]
    valid = {s["id"] for s in state["sources"]}
    draft = write_report(state["topic"], state["plan"]["brief"], state["findings"], state["sources"],
                         d["words"], state["usage_counter"])
    state["draft"], state["removed"] = clean_citations(draft, valid)
    state["ui"]["writer"] = state["draft"]


def research_angles(state : dict, angles : list):
    #the critic found gaps - search them, read them and add the new facts to the evidence
    base = len(state["findings"])
    search_all(state, angles, offset=base)

    notes = run_parallel(lambda i: take_notes(angles[i]["question"], sources_for(state, base + i), state["usage_counter"]),
                         list(range(len(angles))), state.setdefault("errors", []), "notes", lambda i: angles[i]["question"])
    for i, a in enumerate(angles):
        n = notes[i] or {"findings": [], "gaps": "note taking failed"}
        state["findings"].append({"question": a["question"], "findings": n["findings"], "gaps": n["gaps"]})

    state["ui"]["search"] = render_sources(state["sources"])
    state["ui"]["notes"] = format_evidence(state["findings"])


def add_claim_checks(state : dict, critique : dict, draft : str) -> int:
    #independent of the note taker and the critic: every cited sentence is compared with the raw source text.
    #unconfirmed claims are added to the critic's unsupported list, so a rewrite gets them as feedback and the app shows them
    issues = verify_citations(draft, state["sources"], state["findings"])
    for i in issues[:8]:
        snippet = i["sentence"] if len(i["sentence"]) <= 140 else i["sentence"][:137].rstrip() + "..."
        critique["unsupported_claims"].append(f"Citation check: \"{snippet}\" - {i['reason']}")
    return len(issues)


def step_critic(state : dict):
    d = DEPTHS[state["depth"]]
    usage = state["usage_counter"]
    topic, brief = state["topic"], state["plan"]["brief"]

    critique = critique_report(topic, brief, state["draft"], state["findings"], d["followups"], usage)
    n_unverified = add_claim_checks(state, critique, state["draft"])
    history = [critique["score"]]
    current, current_removed = state["draft"], state["removed"]
    best = (critique["score"], current, current_removed, critique, n_unverified)   #we keep the best draft, a rewrite can be worse
    rounds = 0

    while critique["score"] < SCORE_THRESHOLD and rounds < d["revisions"]:
        rounds += 1
        print(f"\n score {critique['score']:.1f} is below {SCORE_THRESHOLD:g} - revision round {rounds}")

        angles = critique["missing_angles"][:d["followups"]]
        if angles:
            print(" researching", len(angles), "gap(s) the critic found ...")
            research_angles(state, angles)

        valid = {s["id"] for s in state["sources"]}
        rewritten = write_report(topic, brief, state["findings"], state["sources"], d["words"], usage,
                                 previous_report=current, critique=critique)
        current, current_removed = clean_citations(rewritten, valid)

        critique = critique_report(topic, brief, current, state["findings"], d["followups"], usage)
        n_unverified = add_claim_checks(state, critique, current)
        history.append(critique["score"])
        if critique["score"] >= best[0]:
            best = (critique["score"], current, current_removed, critique, n_unverified)

    score, best_draft, best_removed, best_critique, best_unverified = best
    state["report"], state["stats"] = finalize_report(best_draft, state["sources"], best_removed, best_unverified)
    state["critique"] = best_critique
    state["score_history"] = history
    state["revision_rounds"] = rounds
    state["elapsed"] = round(time.time() - state["start"], 1)
    state["usage"] = usage.summary()

    state["ui"]["writer"] = state["report"]
    state["ui"]["critic"] = render_critique(best_critique, history, state["stats"], state.get("errors"))


STEP_FUNCTIONS = {"plan": step_plan, "search": step_search, "notes": step_notes,
                  "writer": step_writer, "critic": step_critic}


def run_step(name : str, state : dict):
    STEP_FUNCTIONS[name](state)


def run_research_pipeline(topic : str, depth : str = "standard", context : str = "", use_arxiv : bool = True) -> dict:

    state = new_state(topic, depth, context, use_arxiv)

    for number, name in enumerate(STEPS, 1):
        print("\n"+" ="*50)
        print(f"step {number} - {STEP_TITLES[name]} ...")
        print("="*50)

        run_step(name, state)

        print("\n", state["ui"][name])

    print("\n Final Report\n", state["report"])
    print("\n tokens used :", state["usage"]["total_tokens"], "| llm calls :", state["usage"]["llm_calls"])

    return state


if __name__ == "__main__":
    topic = input("\n Enter a research topic : ")
    depth = input(" Depth (quick / standard / deep) [standard] : ").strip().lower() or "standard"
    if depth not in DEPTHS:
        depth = "standard"
    use_arxiv = input(" Also search arXiv papers? (y/n) [y] : ").strip().lower() != "n"

    #ask one question first if the topic is too vague
    context = ""
    question = check_scope(topic)
    if question:
        context = input(f"\n {question}\n (press enter to skip) : ").strip()

    state = run_research_pipeline(topic, depth, context, use_arxiv)
    print("\n saved to", save_run(state))
