#quick check that the live internet parts work on your machine:  python check_live.py
from tools import live_topics, arxiv_search, TOPIC_SOURCES

print("\n live topic sources")
for source in TOPIC_SOURCES:
    try:
        topics = live_topics(source, 3)
        print(f"  OK    {source:12} -> {topics[0][:70]}")
    except Exception as e:
        print(f"  FAIL  {source:12} -> {type(e).__name__}: {str(e)[:100]}")

print("\n arxiv paper search")
try:
    papers = arxiv_search("large language model agents", 2)
    for p in papers:
        print("  OK   ", p["title"][:70], "|", p["url"])
    if not papers:
        print("  FAIL  no papers came back")
except Exception as e:
    print(f"  FAIL  {type(e).__name__}: {str(e)[:100]}")

print("\n reading pages (tavily text, our scraper, pdf)")
try:
    from tools import web_search, scrape_url
    hits = web_search("attention is all you need transformer paper", 3)
    got = sum(1 for h in hits if len(h["raw"]) > 400)
    print(f"  OK    tavily already read {got} of {len(hits)} pages for us")
except Exception as e:
    print(f"  FAIL  tavily search -> {type(e).__name__}: {str(e)[:100]}")
for label, url in (("web page", "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)"),
                   ("pdf", "https://arxiv.org/pdf/1706.03762")):
    text = scrape_url(url)
    print(f"  {'OK  ' if len(text) > 400 else 'FAIL'}  our scraper, {label}: {len(text)} characters")
