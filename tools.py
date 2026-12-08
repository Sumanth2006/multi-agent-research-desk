import os
import io
import re
import json
import time
import socket
import ipaddress
import threading
import requests
import xml.etree.ElementTree as ET
from pathlib import Path
from bs4 import BeautifulSoup
from tavily import TavilyClient
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, urljoin, parse_qsl, urlencode, urlunparse
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from dotenv import load_dotenv
load_dotenv()

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MAX_PAGE_CHARS = 6000      #max characters of one page that goes to the note taker
MIN_FULL_CHARS = 400       #shorter scrape = failed, use the search snippet instead
#reports are saved next to the code, so the archive works no matter where streamlit was started from
REPORTS_DIR = os.getenv("REPORTS_DIR", str(Path(__file__).resolve().parent / "reports"))
#a real browser header - many sites answer 403 to a bare "Mozilla/5.0"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf;q=0.8,*/*;q=0.7",
    "Accept-Language": "en-US,en;q=0.9",
}
MAX_PDF_BYTES = 8_000_000
MAX_PDF_PAGES = 15


#---------------- search + scrape ----------------

def clean_text(text : str) -> str:
    """Tidy whitespace and defuse any <source> tags inside scraped text."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    text = re.sub(r"</?\s*source", lambda m: m.group(0).replace("<", "‹"), text, flags=re.I)
    return text.strip()


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8), reraise=True)
def web_search(query : str, max_results : int = 5) -> list:
    """Search the web for recent and reliable information. Returns a list of dicts with title, url, snippet and raw.
    raw = the page text that tavily already read for us (can be empty)."""
    results = tavily.search(query=query, max_results=max_results, include_raw_content=True)

    out = []
    for r in results['results']:
        out.append({
            "title": r['title'],
            "url": r['url'],
            "snippet": clean_text(r['content'])[:1500],
            "raw": clean_text(r.get('raw_content') or "")[:MAX_PAGE_CHARS],
        })
    return out


def check_public_url(url : str):
    """Only allow http(s) urls that point to the public internet (blocks localhost / private ips). Raises ValueError with the reason."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("not an http(s) url")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        raise ValueError("domain could not be resolved (dead site or blocked by your network)")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("domain points to a private address")


def is_public_url(url : str) -> bool:
    try:
        check_public_url(url)
        return True
    except ValueError:
        return False


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=6),
       retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)), reraise=True)
def download(url : str) -> tuple:
    """Download a page or a pdf. Returns (bytes, is_pdf)."""
    #follow redirects by hand so every hop is checked
    current = url
    for i in range(4):
        check_public_url(current)
        resp = requests.get(current, headers=HEADERS, timeout=10, stream=True, allow_redirects=False)
        try:
            if resp.status_code in (301, 302, 303, 307, 308):
                current = urljoin(current, resp.headers.get("Location", ""))
                continue
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "").lower()
            is_pdf = "pdf" in ctype or urlparse(current).path.lower().endswith(".pdf")
            if ctype and not is_pdf and not any(t in ctype for t in ("html", "text", "xml")):
                raise ValueError("unsupported content type " + ctype)
            limit = MAX_PDF_BYTES if is_pdf else 2_000_000
            raw = b""
            for chunk in resp.iter_content(65536):
                raw += chunk
                if len(raw) > limit:
                    if is_pdf:
                        raise ValueError("pdf is too big")
                    break                       #a long html page is just cut
            return raw, is_pdf or raw[:5] == b"%PDF-"
        finally:
            resp.close()
    raise ValueError("too many redirects")


def pdf_text(raw : bytes) -> str:
    #text of the first pages of a pdf (papers: title, abstract, intro and the main results)
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    parts = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        parts.append(page.extract_text() or "")
        if sum(len(p) for p in parts) > MAX_PAGE_CHARS * 2:
            break
    return clean_text("\n".join(parts))[:MAX_PAGE_CHARS]


def extract_text(raw : bytes) -> str:
    #trafilatura finds the main article, beautifulsoup is the fallback
    text = ""
    try:
        import trafilatura
        text = trafilatura.extract(raw, include_comments=False, include_tables=True) or ""
    except Exception:
        pass
    if len(text) < MIN_FULL_CHARS:
        soup = BeautifulSoup(raw, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "iframe"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
    return clean_text(text)[:MAX_PAGE_CHARS]


def scrape_url(url : str) -> str:
    """Scrape and return clean text content from a given URL (html page or pdf) for deeper reading. Returns empty text if it fails."""
    try:
        raw, is_pdf = download(url)
        return pdf_text(raw) if is_pdf else extract_text(raw)
    except Exception as e:
        print(f"  could not scrape {domain(url)} : {str(e)[:90]}  -> trying another way")
        return ""


def extract_with_tavily(urls : list) -> dict:
    """Last try for pages we could not read ourselves (403, pdf, bot protection): tavily reads them for us. Returns {url: text}."""
    if not urls:
        return {}
    try:
        res = tavily.extract(urls=urls)
        return {r["url"]: clean_text(r.get("raw_content") or "")[:MAX_PAGE_CHARS] for r in res.get("results", [])}
    except Exception as e:
        print("  tavily extract failed :", str(e)[:90])
        return {}


#---------------- arxiv ----------------
#free public api, no key. arxiv asks for max 1 request every 3 seconds, so all calls share one lock + timer

ARXIV_URL = "https://export.arxiv.org/api/query"
ARXIV_GAP = 3.0
ARXIV_HEADERS = {"User-Agent": "research-desk/1.0 (student project; python-requests)"}
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_STOP = {"the", "and", "for", "with", "from", "that", "this", "what", "how", "why", "are", "was", "were",
              "latest", "recent", "new", "current", "overview", "impact", "role", "use", "using", "into", "about"}

_arxiv_lock = threading.Lock()
_arxiv_last = [0.0]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=10),
       retry=retry_if_exception_type(requests.RequestException), reraise=True)
def arxiv_request(params : dict) -> str:
    with _arxiv_lock:
        wait = ARXIV_GAP - (time.time() - _arxiv_last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            resp = requests.get(ARXIV_URL, params=params, headers=ARXIV_HEADERS, timeout=15)
        finally:
            _arxiv_last[0] = time.time()
    resp.raise_for_status()
    return resp.text


def parse_arxiv(xml_text : str) -> list:
    """Atom feed -> list of dicts (title, url, authors, published, abstract)."""
    out = []
    root = ET.fromstring(xml_text)
    for e in root.findall(ATOM + "entry"):
        title = " ".join((e.findtext(ATOM + "title") or "").split())
        abstract = " ".join((e.findtext(ATOM + "summary") or "").split())
        link = (e.findtext(ATOM + "id") or "").strip()
        link = re.sub(r"^http://", "https://", link)
        link = re.sub(r"v\d+$", "", link)                  #always point to the latest version
        authors = [a.findtext(ATOM + "name") or "" for a in e.findall(ATOM + "author")]
        if title and link and title.lower() != "error":
            out.append({"title": title, "url": link, "abstract": abstract,
                        "authors": [a for a in authors if a], "published": (e.findtext(ATOM + "published") or "")[:10]})
    return out


def arxiv_query(query : str, words : int) -> str:
    """Turn a keyword style search query into an arxiv query like all:a AND all:b"""
    terms = []
    for w in re.findall(r"[a-z0-9\-]+", query.lower()):
        if len(w) < 3 or w in ARXIV_STOP or re.fullmatch(r"(19|20)\d\d", w) or w in terms:
            continue
        terms.append(w)
    return " AND ".join("all:" + w for w in terms[:words])


def arxiv_search(query : str, max_results : int = 3) -> list:
    """Search arxiv papers. Returns the same shape as web results, the abstract is the text."""
    papers = []
    for words in (4, 2):                      #strict first, then a looser query if nothing matched
        q = arxiv_query(query, words)
        if not q:
            return []
        papers = parse_arxiv(arxiv_request({"search_query": q, "max_results": max_results, "sortBy": "relevance"}))
        if papers:
            break

    out = []
    for p in papers:
        who = ", ".join(p["authors"][:4]) + (" et al." if len(p["authors"]) > 4 else "")
        text = clean_text(f"{p['title']}\nAuthors: {who}\nPublished: {p['published']}\nAbstract: {p['abstract']}")
        out.append({"title": p["title"], "url": p["url"], "text": text, "fetched": True, "kind": "arxiv"})
    return out


def gather(query : str, max_results : int, fetch_pages : int, use_arxiv : bool = False, arxiv_results : int = 3) -> list:
    """One research thread - search, then read the top pages. A page is read in this order:
    1) the text tavily already got   2) we scrape it (html or pdf)   3) tavily extract   4) the search snippet.
    With use_arxiv the matching arxiv papers (abstracts) are added too."""
    hits = web_search(query, max_results)
    top = hits[:fetch_pages]

    texts = {h["url"]: h.get("raw", "") for h in top}

    #2 - scrape the top pages tavily could not read, in parallel
    todo = [h for h in top if len(texts[h["url"]]) < MIN_FULL_CHARS]
    if todo:
        with ThreadPoolExecutor(max_workers=len(todo)) as pool:
            for hit, text in zip(todo, pool.map(lambda h: scrape_url(h["url"]), todo)):
                texts[hit["url"]] = text

    #3 - still nothing -> ask tavily to read them
    todo = [h["url"] for h in top if len(texts[h["url"]]) < MIN_FULL_CHARS]
    if todo:
        for url, text in extract_with_tavily(todo).items():
            if url in texts and len(text) > len(texts[url]):
                texts[url] = text

    out = []
    for h in hits:
        full = texts.get(h["url"], "")
        if len(full) >= MIN_FULL_CHARS:
            text, fetched = full, True
        else:
            text, fetched = h["snippet"], False       #4 - the snippet is better than nothing
        if text:
            out.append({"title": h["title"], "url": h["url"], "text": text, "fetched": fetched, "kind": "web"})

    if use_arxiv:
        try:
            out += arxiv_search(query, arxiv_results)
        except Exception as e:
            print("arxiv search failed :", e)      #the web results are still fine
    return out


def normalize_url(url : str) -> str:
    """Same page, different tracking params / www / trailing slash -> same key (used to remove duplicates)."""
    p = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(p.query) if not k.lower().startswith(("utm_", "fbclid", "gclid", "mc_", "ref"))]
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme.lower(), p.netloc.lower().removeprefix("www."), path, "", urlencode(q), ""))


def domain(url : str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.")


#---------------- live topics ----------------
#real topics from the internet right now, nothing is hardcoded. every source raises an error if it gets nothing

TOPIC_QUERIES = {
    "AI & Tech": "latest artificial intelligence and technology news",
    "Science": "latest science discoveries and research news",
    "Health": "latest health and medicine news",
    "Business": "latest business and economy news",
}
TOPIC_SOURCES = list(TOPIC_QUERIES) + ["arXiv", "Hacker News"]


def tidy_title(title : str) -> str:
    """'Headline - Reuters' -> 'Headline'"""
    title = clean_text(title)
    return re.sub(r"\s+[\-\|–—]\s+[^\-\|–—]{2,40}$", "", title).strip()


def hacker_news_titles(count : int) -> list:
    base = "https://hacker-news.firebaseio.com/v0/"
    ids = requests.get(base + "topstories.json", headers=HEADERS, timeout=8).json()[:count + 10]

    def item(i):
        try:
            return requests.get(f"{base}item/{i}.json", headers=HEADERS, timeout=8).json() or {}
        except Exception:
            return {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        items = list(pool.map(item, ids))
    return [it["title"] for it in items if it.get("title") and not it["title"].lower().startswith(("show hn", "ask hn", "launch hn"))]


def live_topics(source : str, n : int = 5) -> list:
    """Fresh research topics from a live source. Raises RuntimeError when nothing could be loaded."""
    if source in TOPIC_QUERIES:
        res = tavily.search(query=TOPIC_QUERIES[source], topic="news", days=3, max_results=12)
        titles = [tidy_title(r["title"]) for r in res["results"]]
    elif source == "arXiv":
        xml_text = arxiv_request({"search_query": "cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.CV",
                                  "max_results": n * 3, "sortBy": "submittedDate", "sortOrder": "descending"})
        titles = [p["title"] for p in parse_arxiv(xml_text)]
    elif source == "Hacker News":
        titles = hacker_news_titles(n)
    else:
        raise RuntimeError("unknown topic source " + source)

    out, seen = [], set()
    for t in titles:
        if 15 <= len(t) <= 160 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    if not out:
        raise RuntimeError("no live topics came back from " + source)
    return out[:n]


#---------------- citations ----------------
#the model never writes the Sources list - we build it from the sources it really cited

def clean_citations(text : str, valid_ids : set) -> tuple:
    """Remove citations that point to sources that do not exist. Returns (text, how many removed)."""
    #cut a Sources section if the model wrote one anyway
    m = re.search(r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:sources|references)(?:\*\*)?\s*:?\s*$", text)
    if m:
        text = text[:m.start()].rstrip()

    #[1, 2] -> [1][2]
    text = re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)+)\]",
                  lambda m: "".join("[" + n + "]" for n in re.findall(r"\d+", m.group(1))), text)

    removed = 0
    def check(m):
        nonlocal removed
        if int(m.group(1)) in valid_ids:
            return m.group(0)
        removed += 1
        return ""

    text = re.sub(r"\[(\d+)\]", check, text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([.,;:])", r"\1", text)
    return text, removed


_CLAIM_STOP = {"which", "their", "there", "these", "those", "about", "would", "could", "should", "other", "being",
               "while", "where", "after", "before", "between", "through", "because", "evidence", "report", "sources",
               "source", "findings", "suggests", "shows", "while", "however", "across", "within", "often", "likely"}


def _squash_numbers(text : str) -> str:
    """'1,500' / '820 000' / '2 000 000' / '1.250.000' -> plain digits, so the same number matches however it is written."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    for _ in range(3):                                                   #groups of 3 digits split by a space
        text = re.sub(r"(?<![\d.])(\d{1,3})[ \u00a0\u202f\u2009](?=\d{3}(?!\d))", r"\1", text)
    return text


def _claim_numbers(text : str) -> set:
    nums = set()
    for m in re.findall(r"\d+(?:\.\d+)?", _squash_numbers(text)):
        if int(float(m)) == 0 and "." not in m:                           #"000" is never a claim
            continue
        if len(m) >= 2 or "." in m:                                       #single digits ("3 points") are too noisy to check
            nums.add(m)
    return nums


def _claim_stems(text : str) -> set:
    return {w[:5] for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in _CLAIM_STOP}


def verify_citations(report : str, sources : list, findings_by_q : list = None) -> list:
    """Claim-level check, run on the draft BEFORE citations are renumbered (ids = the ids in `sources`).
    For every sentence that has citations:
      1) each number in it must appear in the raw text of the cited source(s) - not just in the note taker's facts
      2) its content words must overlap with what the cited source(s) say (source text + the facts noted from them)
    Returns a list of {"sentence", "ids", "reason"} for claims that look unsupported. Sources whose text is not
    available (e.g. a run loaded from the archive) are skipped, never flagged."""
    by_id = {s["id"]: s for s in sources}
    facts = {}
    for block in findings_by_q or []:
        for f in block.get("findings", []):
            for n in f.get("source_ids", []):
                facts[n] = facts.get(n, "") + " " + f.get("fact", "")

    #sentences with their citation ids; a lone "[3]" after the full stop belongs to the sentence before it
    items = []
    for line in re.split(r"\n+", report):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\[*])", line):
            ids = [int(n) for n in re.findall(r"\[(\d+)\]", sent)]
            bare = re.sub(r"\[\d+\]|[\s.,;*_]", "", sent) == ""
            if bare and items:
                items[-1][1].extend(ids)
            elif ids:
                items.append([sent, ids])

    issues = []
    for sent, ids in items:
        ids = [i for i in dict.fromkeys(ids) if i in by_id and by_id[i].get("text")]
        if not ids:
            continue
        plain = re.sub(r"\[\d+\]", "", sent).replace("*", "").strip()
        cited_text = _squash_numbers(" ".join(by_id[i]["text"] for i in ids).lower())
        reason = None

        for num in sorted(_claim_numbers(plain)):
            if num not in cited_text:
                elsewhere = [domain(s["url"]) for s in sources if s.get("text") and s["id"] not in ids
                             and num in _squash_numbers(s["text"])]
                reason = f"number {num} is not in the cited source ({', '.join(domain(by_id[i]['url']) for i in ids)})"
                if elsewhere:
                    reason += f"; it appears in {elsewhere[0]} instead"
                break

        if not reason:
            words = _claim_stems(plain)
            if len(words) >= 5:
                support = _claim_stems(cited_text + " " + " ".join(facts.get(i, "") for i in ids))
                if len(words & support) / len(words) < 0.3:
                    reason = "wording has little in common with the cited source"
        if reason:
            issues.append({"sentence": plain, "ids": ids, "reason": reason})
    return issues


def finalize_report(report : str, sources : list, removed : int = 0, unverified : int = 0) -> tuple:
    """Renumber citations in order of first appearance and add the Sources section. Returns (report, stats)."""
    by_id = {s["id"]: s for s in sources}

    order = []
    for n in re.findall(r"\[(\d+)\]", report):
        n = int(n)
        if n in by_id and n not in order:
            order.append(n)
    new_number = {old: i + 1 for i, old in enumerate(order)}

    body = re.sub(r"\[(\d+)\]",
                  lambda m: "[" + str(new_number[int(m.group(1))]) + "]" if int(m.group(1)) in new_number else m.group(0),
                  report)

    lines = ["", "## Sources", ""]
    for old in order:
        s = by_id[old]
        if s.get("kind") == "arxiv":
            note = " · arXiv paper (abstract)"
        elif not s["fetched"]:
            note = " · excerpt only"
        else:
            note = ""
        lines.append(f"- **[{new_number[old]}]** [{s['title']}]({s['url']}) — {domain(s['url'])}{note}")

    #how many long paragraphs have no citation at all
    long_paras = uncited = 0
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if para.startswith("#") or len(para) < 180:
            continue
        long_paras += 1
        if not re.search(r"\[\d+\]", para):
            uncited += 1

    stats = {"cited_sources": len(order), "invalid_citations_removed": removed,
             "substantive_paragraphs": long_paras, "uncited_paragraphs": uncited,
             "unverified_claims": unverified}
    return body.rstrip() + "\n" + "\n".join(lines) + "\n", stats


#---------------- history + pdf ----------------

def save_run(state : dict) -> Path:
    """Save the report (.md) and the whole run (.json) in the reports folder."""
    folder = Path(REPORTS_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", state["topic"].lower()).strip("-")[:50] or "report"
    base = folder / (time.strftime("%Y%m%d-%H%M%S") + "_" + slug)

    saved = {k: v for k, v in state.items() if k not in ("seen", "draft", "usage_counter", "start")}
    saved["sources"] = [{k: v for k, v in s.items() if k != "text"} for s in state["sources"]]

    base.with_suffix(".md").write_text(state["report"], encoding="utf-8")
    base.with_suffix(".json").write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    return base.with_suffix(".json")


def list_runs(limit : int = 15) -> list:
    """Newest saved runs first. Returns a list of (path, run dict)."""
    out = []
    folder = Path(REPORTS_DIR)
    if not folder.exists():
        return out
    for p in sorted(folder.glob("*.json"), reverse=True)[:limit]:
        try:
            run = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(run, dict) and run.get("topic"):
                out.append((p, run))
        except (OSError, ValueError):
            continue
    return out


def run_time(path) -> str:
    """'20261208-143005_topic.json' -> '08 Dec, 14:30'"""
    try:
        return time.strftime("%d %b, %H:%M", time.strptime(Path(path).name[:15], "%Y%m%d-%H%M%S"))
    except ValueError:
        return ""


def delete_run(path) -> None:
    """Remove a saved run (.json and its .md)."""
    p = Path(path)
    for f in (p, p.with_suffix(".md")):
        try:
            f.unlink()
        except OSError:
            pass


def markdown_to_pdf(md_text : str) -> bytes:
    """Simple pdf export. Basic pdf fonts only support latin text, other characters become '?'."""
    import markdown
    from fpdf import FPDF

    swaps = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "...",
             "•": "*", "·": "-", "→": "->", "≥": ">=", "≤": "<=", "×": "x", "≈": "~", "\u00a0": " "}
    for a, b in swaps.items():
        md_text = md_text.replace(a, b)
    md_text = md_text.encode("latin-1", "replace").decode("latin-1")

    html = markdown.markdown(md_text, extensions=["tables"])
    html = re.sub(r"(https?://[^\s<\"]{60})([^\s<\"]+)", r"\1 \2", html)   #let long urls wrap

    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.set_margins(18, 18, 18)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.write_html(html)
    return bytes(pdf.output())
