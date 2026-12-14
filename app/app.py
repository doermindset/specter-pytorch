import hashlib
import html
import itertools
import json
import math
import re
import sys
import warnings
from datetime import UTC, datetime, tzinfo
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Gradio 6.17 still uses a Starlette status name that newer Starlette renamed; harmless, so hidden.
warnings.filterwarnings("ignore", message=".*HTTP_422_UNPROCESSABLE_ENTITY.*")

import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import asdict

from app.explain import Explainer, highlight_html
from app.fetch_metadata import fetch_dates
from app.paths import CHECKPOINT_PATH, EMBEDDINGS_JSONL, HNSW_RECALL_PATH
from app.search import HNSW_EF_SEARCH, MAX_LENGTH, MAX_RESULTS, Filters, SearchEngine
from config.config import MODEL_TOKENIZERS

PAGE_SIZE = 30
ABSTRACT_PREVIEW_CHARS = 350
SEARCH_IDS = itertools.count(1)  # tags each search, so a queued Explain click cannot pick from newer results

ENGINE = SearchEngine()
EXPLAINER = Explainer(ENGINE)
YEAR_MIN, YEAR_MAX = ENGINE.year_range

EXAMPLES = [
    "cognitive behavioural therapy for depression",
    "monetary policy and inflation expectations",
    "deep learning for skin cancer classification from images",
]


def browser_time_zone(name: str | None) -> tzinfo:
    try:
        return ZoneInfo(name) if name else UTC
    except (ValueError, ZoneInfoNotFoundError):
        return UTC


def format_local_time(when: datetime, *, show_seconds: bool = False) -> str:
    timestamp = when.strftime("%Y-%m-%d %H:%M:%S" if show_seconds else "%Y-%m-%d %H:%M")
    zone = when.tzinfo.key if isinstance(when.tzinfo, ZoneInfo) else when.tzname()
    return f"{timestamp} ({zone})"


def file_date(path: Path, timezone: tzinfo) -> str:
    try:
        modified_at = path.stat().st_mtime
    except FileNotFoundError:
        return "unknown"
    return format_local_time(datetime.fromtimestamp(modified_at, timezone))


def checkpoint_version(path: Path) -> str:
    """First 12 hex digits of the checkpoint's SHA-256: changes whenever the weights change."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


MODEL_VERSION = checkpoint_version(CHECKPOINT_PATH)
N_INDEXED = len(ENGINE.paper_ids)
N_READABLE = int(ENGINE.readable.sum())
N_WITH_ABSTRACT = int((ENGINE.readable & ENGINE.has_abstract).sum())   # what the default search covers
N_TITLE_ONLY = N_READABLE - N_WITH_ABSTRACT


def domain_counts(include_title_only: bool) -> list[tuple[str, int]]:
    """Papers per domain in the collection being searched, largest first."""
    searched = ENGINE.filter_mask(Filters(require_abstract=not include_title_only))
    counts = ENGINE.domain_matrix[searched].sum(axis=0)
    return sorted(((d, int(c)) for d, c in zip(ENGINE.domains, counts) if c > 0), key=lambda x: -x[1])


def domain_choices(include_title_only: bool) -> list[tuple[str, str]]:
    return [(f"{d} ({c:,})", d) for d, c in domain_counts(include_title_only)]


def load_recall() -> dict:
    """Recall per HNSW graph from app/evaluate_hnsw.py; empty if it was not measured on this index and setting."""
    try:
        with open(HNSW_RECALL_PATH, encoding="utf-8") as f:
            report = json.load(f)
    except (FileNotFoundError, ValueError):
        return {}
    measured = (report.get("build_id"), report.get("app_ef_search"), report.get("k"))
    if measured != (ENGINE.build_id, HNSW_EF_SEARCH, MAX_RESULTS):
        return {}
    return report["app_recall"]


RECALL = load_recall()
S2_DATES = fetch_dates()  # read once, like the metadata itself: a later refresh is not loaded until a restart


def hnsw_text(graph: str) -> str:
    hnsw = ENGINE.graphs[graph][0].hnsw
    text = (f"approximate search with HNSW (Hierarchical Navigable Small World; M = {hnsw.nb_neighbors(1)}, "
            f"efConstruction = {hnsw.efConstruction}, efSearch = {HNSW_EF_SEARCH})")
    if graph not in RECALL:
        return text + ". Its recall has not been measured for the current index"
    r = RECALL[graph]
    return (text + f". Over {r['n_queries']} test queries it found {r['mean']:.2%} of the {MAX_RESULTS} highest-scoring "
                   f"papers on average ({r['min']:.2%} in the worst case), compared with scoring every paper")


def s2_fetch_text(timezone: tzinfo) -> str:
    if S2_DATES is None:
        return "not fetched"
    oldest, newest = (format_local_time(datetime.fromisoformat(S2_DATES[k]).astimezone(timezone))
                      for k in ("oldest", "newest"))
    if not S2_DATES["recorded"]:
        return f"exact date not recorded (file saved {newest})"
    return newest if oldest == newest else f"between {oldest} and {newest}"


def corpus_markdown(browser_timezone: str = "") -> str:
    timezone = browser_time_zone(browser_timezone)
    known_years = ENGINE.years[ENGINE.years > 0]
    top_domains = ", ".join(f"{d} ({c:,})" for d, c in domain_counts(False)[:10])
    n_no_s2 = int((~ENGINE.has_s2).sum())
    return f"""
**Corpus coverage**
- **{N_INDEXED:,} papers** from the SciDocs MAG/MeSH classification sets (Cohan et al., 2020): a balanced sample across the
  19 top-level fields of study of the Microsoft Academic Graph, plus biomedical papers labelled with 11 MeSH disease
  groups. It is a fixed research benchmark, not a complete index of the literature: most papers on any given topic
  are **not** in it.
- **By default the search covers the {N_WITH_ABSTRACT:,} papers that have an abstract.** Another {N_TITLE_ONLY:,} papers
  only have a title. They tend to score high whatever their topic, so they are searched only when you tick
  “Include title-only papers”.
- Publication years {YEAR_MIN}–{YEAR_MAX} (median {int(np.median(known_years))};
  {np.mean(known_years >= 2000):.0%} published in 2000 or later; year unknown for {np.mean(ENGINE.years <= 0):.1%}).
- Largest domains among papers with an abstract (a paper can have several): {top_domains}.

**Last update**
- Paper embeddings computed: {file_date(EMBEDDINGS_JSONL, timezone)}
- Search index built: {format_local_time(datetime.fromisoformat(ENGINE.build_id).astimezone(timezone))}
- Citations, open-access status, domains and authors fetched from Semantic Scholar: {s2_fetch_text(timezone)}
- SciDocs titles and abstracts: release of 2020, unchanged since

**Missing metadata**
- {n_no_s2:,} papers have no Semantic Scholar data here. Domain, open-access and citation filters leave them out.

**Update frequency**
- Updates are manual and on demand.
"""


def filters_text(f: Filters) -> str:
    parts = []
    if f.year_from is not None or f.year_to is not None:
        parts.append(f"years {f.year_from or YEAR_MIN}–{f.year_to or YEAR_MAX}")
    if f.domains:
        parts.append("domain: " + " or ".join(f.domains))
    if f.open_access_only:
        parts.append("open access only")
    if f.min_citations > 0:
        parts.append(f"at least {f.min_citations:,} citations")
    return "; ".join(parts) or "none"


def escape_markdown(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~])", r"\\\1", text)


def provenance_markdown(query: str, f: Filters, n_matching: int, method: str, when: datetime,
                        spread: tuple[float, float] | None) -> str:
    if method == "hnsw":
        cutoff = f"up to {MAX_RESULTS:,} articles found by approximate search"
        retrieval = hnsw_text(ENGINE.graph_name(f))
    else:
        cutoff = f"up to {MAX_RESULTS:,} articles ranked by similarity"
        retrieval = "exact search: every paper that passes the filters was scored"
    if f.require_abstract:
        searched = f"{N_WITH_ABSTRACT:,} papers with an abstract; {N_TITLE_ONLY:,} title-only papers were left out"
    else:
        searched = f"{N_READABLE:,} papers, including {N_TITLE_ONLY:,} that only have a title"
    scope = "Searched" if filters_text(f) == "none" else "Before filters"
    # Only papers that pass the year filter: the others would be left out anyway.
    without_s2_filters = Filters(year_from=f.year_from, year_to=f.year_to, require_abstract=f.require_abstract)
    n_lost = int((ENGINE.filter_mask(without_s2_filters) & ~ENGINE.has_s2).sum())
    lost = (f" {n_lost:,} papers were left out because they have no Semantic Scholar data to filter on."
            if f.domains or f.open_access_only or f.min_citations > 0 else "")
    scores = (f" Among the {n_matching:,} papers searched for this query, the typical (median) score is "
              f"{spread[0]:.2f} and the lowest is {spread[1]:.2f}." if spread else "")
    return f"""
- **Date of search:** {format_local_time(when, show_seconds=True)}
- **Query:** “{escape_markdown(query)}”
- **Embedding model:** SPECTER, trained from SciBERT (`{MODEL_TOKENIZERS["specter"]}`) on
  citation triplets. Checkpoint `{CHECKPOINT_PATH.relative_to(ROOT)}`, version `{MODEL_VERSION}` (SHA-256 prefix),
  saved {file_date(CHECKPOINT_PATH, when.tzinfo or UTC)}. Each paper is represented by the 768-dimensional [CLS]
  vector of its title and abstract when available (first {MAX_LENGTH} tokens). The query is embedded as a title.
- **Input data:** SciDocs MAG/MeSH papers, with metadata from Semantic Scholar.
- **Indexed articles:** {N_INDEXED:,}. {scope}: {searched}.
- **Filters:** {filters_text(f)} → **{n_matching:,} articles remain** after filtering.{lost}
- **Cosine similarity** is the model’s score for how close a paper is to your query; higher is closer. Even
  unrelated papers score well above 0, so a high score alone does not mean a paper is relevant.{scores}
  Compare scores only within one search.
- **Retrieval:** {retrieval}.
- **Retrieval cutoff:** {cutoff}.
"""


CSS = """
.app-header h1 { margin-bottom: 0.2em; }
.app-header p { color: var(--body-text-color-subdued); margin-top: 0; }
.result { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px 16px 10px;
          margin-bottom: 12px; background: var(--block-background-fill); }
.result .rank { color: var(--body-text-color-subdued); font-weight: 600; margin-right: 4px; }
.result .title { font-size: 1.08em; font-weight: 600; line-height: 1.35; }
.result .title a { color: var(--link-text-color); text-decoration: none; }
.result .title a:hover { text-decoration: underline; }
.result .meta { color: var(--body-text-color-subdued); font-size: 0.9em; margin: 4px 0 6px; }
.result .badges { margin: 6px 0; }
.result .badge { display: inline-block; border-radius: 999px; padding: 1px 10px; font-size: 0.8em;
                 margin-right: 6px; border: 1px solid var(--border-color-primary); }
.result .badge.score { background: #3b6fb6; color: #fff; border-color: #3b6fb6; }
.result .badge.oa { background: #2e9e4f; color: #fff; border-color: #2e9e4f; }
.result .badge.domain { color: var(--body-text-color-subdued); }
.result .abstract { font-size: 0.93em; line-height: 1.5; }
.result details summary { cursor: pointer; color: var(--link-text-color); font-size: 0.9em; }
.result-list { gap: 0 !important; }
.why-button { max-width: 180px; }
.page-caption { text-align: center; padding-top: 6px; }
.explanation-panel { position: sticky; top: 12px; }
"""

WELCOME_HTML = """
<div style="padding:24px;text-align:center;color:var(--body-text-color-subdued)">
  <p style="font-size:1.1em">Describe the topic you are looking for, then press <b>Search</b>.</p>
  <p>Results are ranked by meaning, not by keywords: a query does not need the exact words the papers use.</p>
</div>"""

EXPLANATION_PLACEHOLDER = """
<div style="color:var(--body-text-color-subdued)">
  <p>Press <b>Why this result?</b> on any paper to see which of its words make it similar to your query.</p>
  <p><span style="background:rgba(46,158,79,0.45);border-radius:3px;padding:0 4px">green</span> words raise the
  similarity, <span style="background:rgba(214,69,69,0.45);border-radius:3px;padding:0 4px">red</span> words lower
  it; stronger colour means a larger effect. Computed with Layer Integrated Gradients (a few seconds per paper).</p>
</div>"""


def safe_url(url) -> str | None:
    """Only http(s) links are rendered."""
    if isinstance(url, str) and url.startswith(("https://", "http://")):
        return html.escape(url, quote=True)
    return None


def details_line(paper: dict) -> str:
    authors = paper["authors"]
    author_text = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
    citations = paper["citations"]
    parts = (
        author_text,
        str(paper["year"]) if paper["year"] else "",
        f"{citations:,} citations" if citations is not None else "",
    )
    return " · ".join(p for p in parts if p)


def paper_card(paper: dict) -> str:
    title = html.escape(paper["title"])
    url = safe_url(paper["url"])
    if url:
        title = f'<a href="{url}" target="_blank" rel="noopener">{title}</a>'
    badges = [f'<span class="badge score">similarity {paper["score"]:.3f}</span>']
    if paper["is_open_access"]:
        pdf = safe_url(paper["open_access_url"])
        badges.append(f'<a class="badge oa" href="{pdf}" target="_blank" rel="noopener">open access · PDF</a>' if pdf
                      else '<span class="badge oa">open access</span>')
    badges += [f'<span class="badge domain">{html.escape(d)}</span>' for d in paper["fields_of_study"]]

    abstract = paper["abstract"]
    if not abstract:
        abstract_html = "<i>No abstract available</i>"
    elif len(abstract) <= ABSTRACT_PREVIEW_CHARS:
        abstract_html = html.escape(abstract)
    else:
        cut = abstract.rfind(" ", 0, ABSTRACT_PREVIEW_CHARS)
        cut = cut if cut > 0 else ABSTRACT_PREVIEW_CHARS
        abstract_html = (f"{html.escape(abstract[:cut])}…<details><summary>Show full abstract</summary>"
                         f"{html.escape(abstract)}</details>")
    return (f'<div class="title"><span class="rank">{paper["rank"]}.</span>{title}</div>'
            f'<div class="meta">{html.escape(details_line(paper))}</div>'
            f'<div class="badges">{"".join(badges)}</div>'
            f'<div class="abstract">{abstract_html}</div>')


def page_caption(state, page: int) -> str:
    if state is None:
        return ""
    results = state["results"]
    if not results:
        return "No papers match these filters. Try widening the period, removing a domain or lowering the citations."
    n_pages = max(1, math.ceil(len(results) / PAGE_SIZE))
    first = (page - 1) * PAGE_SIZE + 1
    last = min(page * PAGE_SIZE, len(results))
    return (f"**Page {page} of {n_pages}** · results {first}–{last} of {len(results)} "
            f"· {state['n_matching']:,} papers match the filters")


# ---------------------------------------------------------------- callbacks

def build_filters(year_from, year_to, domains, open_access_only, min_citations, include_title_only) -> Filters:
    year_from = int(year_from) if year_from is not None else YEAR_MIN
    year_to = int(year_to) if year_to is not None else YEAR_MAX
    if year_from > year_to:
        raise gr.Error("'From' year must not be after 'To' year.")
    return Filters(
        # The full range means no year filter, so papers with an unknown year stay in.
        year_from=year_from if year_from > YEAR_MIN else None,
        year_to=year_to if year_to < YEAR_MAX else None,
        domains=list(domains or []),
        open_access_only=bool(open_access_only),
        min_citations=max(0, int(min_citations or 0)),
        require_abstract=not include_title_only,
    )


def run_search(query, year_from, year_to, domains, open_access_only, min_citations, include_title_only,
               browser_timezone="", *, applying_filters=False):
    query = (query or "").strip()
    if not query:
        if applying_filters:
            return gr.skip()
        raise gr.Error("Type a query to search.")
    filters = build_filters(year_from, year_to, domains, open_access_only, min_citations, include_title_only)
    when = datetime.now(browser_time_zone(browser_timezone))
    results, query_vector, n_matching, method = ENGINE.search(query, filters, k=MAX_RESULTS)
    state = {"search_id": next(SEARCH_IDS), "query": query, "query_vector": query_vector, "n_matching": n_matching,
             "results": [asdict(r) for r in results]}
    caption = page_caption(state, 1)
    provenance = provenance_markdown(query, filters, n_matching, method, when,
                                     ENGINE.score_spread(query_vector, filters))
    return state, 1, caption, caption, EXPLANATION_PLACEHOLDER, provenance


def change_page(state, page, step):
    """The explanation is cleared too: it belongs to a result that is no longer on screen."""
    if state is None or not state["results"]:
        return 1, gr.update(), gr.update(), gr.update()
    n_pages = max(1, math.ceil(len(state["results"]) / PAGE_SIZE))
    page = min(max(int(page) + step, 1), n_pages)
    caption = page_caption(state, page)
    return page, caption, caption, EXPLANATION_PLACEHOLDER


def explain_result(search_id, index, state):
    if state is None or state["search_id"] != search_id or index >= len(state["results"]):
        return "<p>The results changed since this paper was shown. Press <b>Why this result?</b> again.</p>"
    paper = state["results"][index]
    if not paper["abstract"] and not paper["title"]:
        return "<p>This paper has no text to explain.</p>"
    exp = EXPLAINER.explain(state["query_vector"], paper["title"], paper["abstract"])
    header = (f"<p style='color:var(--body-text-color-subdued)'>Why paper <b>{paper['rank']}</b> matches "
              f"<b>“{html.escape(state['query'])}”</b><br>{html.escape(details_line(paper))}</p>")
    return header + highlight_html(exp)


def reset_filters():
    return YEAR_MIN, YEAR_MAX, [], False, 0, False


def update_domain_choices(include_title_only):
    return gr.update(choices=domain_choices(include_title_only))


# ---------------------------------------------------------------- layout

# Search and Explain share the model, so they run one at a time, in order. This also means a search
# started while an explanation runs waits for it and then clears it, so no stale explanation remains.
MODEL_QUEUE = {"concurrency_id": "model", "concurrency_limit": 1}

with gr.Blocks(title="SPECTER paper search") as demo:
    state = gr.State(None)
    page_state = gr.State(1)

    with gr.Sidebar(open=True, position="left"):
        gr.Markdown("## Filters")
        gr.Markdown("Applied before ranking: the results are the most similar papers among those that match.")
        with gr.Row():
            year_from_box = gr.Number(value=YEAR_MIN, label="From year", precision=0, minimum=YEAR_MIN,
                                      maximum=YEAR_MAX)
            year_to_box = gr.Number(value=YEAR_MAX, label="To year", precision=0, minimum=YEAR_MIN, maximum=YEAR_MAX)
        domain_box = gr.Dropdown(choices=domain_choices(False), multiselect=True, label="Scientific domain",
                                 info="Semantic Scholar fields of study; a paper matches if it has any selected one")
        citations_box = gr.Number(value=0, label="Minimum citations", precision=0, minimum=0)
        open_access_box = gr.Checkbox(value=False, label="Open access only")
        title_only_box = gr.Checkbox(value=False, label=f"Include title-only papers ({N_TITLE_ONLY:,})",
                                     info="Papers without an abstract. They tend to score high whatever their topic, "
                                          "so results may be less relevant.")
        with gr.Row():
            apply_button = gr.Button("Apply filters", variant="primary", size="sm")
            reset_button = gr.Button("Reset", size="sm")

    with gr.Column(elem_classes="app-header"):
        gr.Markdown(
            "# SPECTER paper search\n"
            f"Find related work among {N_WITH_ABSTRACT:,} scientific papers by meaning, and see why each paper matched."
        )
    with gr.Row(equal_height=True):
        query_box = gr.Textbox(show_label=False, placeholder="Describe a topic, e.g. graph neural networks for drug "
                                                             "discovery", scale=6, autofocus=True)
        search_button = gr.Button("Search", variant="primary", scale=1, min_width=120)
    gr.Examples(EXAMPLES, inputs=query_box, label="Examples")

    with gr.Row():
        with gr.Column(scale=3):
            with gr.Row(equal_height=True):
                prev_top = gr.Button("← Previous", size="sm", scale=1)
                caption_top = gr.Markdown(elem_classes="page-caption")
                next_top = gr.Button("Next →", size="sm", scale=1)

            @gr.render(inputs=[state, page_state])
            def render_results(current, page):
                if current is None:
                    gr.HTML(WELCOME_HTML)
                    return
                chunk = current["results"][(page - 1) * PAGE_SIZE: page * PAGE_SIZE]
                with gr.Column(elem_classes="result-list"):
                    for paper in chunk:
                        with gr.Column(elem_classes="result"):
                            gr.HTML(paper_card(paper))
                            why = gr.Button("Why this result?", size="sm", elem_classes="why-button")
                            why.click(partial(explain_result, current["search_id"], paper["rank"] - 1),
                                      inputs=state, outputs=explanation_html, **MODEL_QUEUE)

            with gr.Row(equal_height=True):
                prev_bottom = gr.Button("← Previous", size="sm", scale=1)
                caption_bottom = gr.Markdown(elem_classes="page-caption")
                next_bottom = gr.Button("Next →", size="sm", scale=1)

        with gr.Column(scale=2, elem_classes="explanation-panel"):
            gr.Markdown("### Why this result?")
            explanation_html = gr.HTML(EXPLANATION_PLACEHOLDER)

    # Below the results (full width): how the results were produced, and the corpus and its updates.
    with gr.Accordion("How these results were produced", open=False):
        provenance_md = gr.Markdown("Run a search to see how its results were produced.")
    with gr.Accordion("About the corpus and data updates", open=False):
        corpus_md = gr.Markdown()

    filter_inputs = [year_from_box, year_to_box, domain_box, open_access_box, citations_box, title_only_box]
    browser_timezone = gr.Textbox(value="", visible=False)
    search_inputs = [query_box, *filter_inputs, browser_timezone]
    search_outputs = [state, page_state, caption_top, caption_bottom, explanation_html, provenance_md]
    read_browser_timezone = """(...inputs) => {
        inputs[inputs.length - 1] = Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
        return inputs;
    }"""
    demo.load(corpus_markdown, browser_timezone, corpus_md, js=read_browser_timezone,
              queue=False, api_visibility="private")
    for trigger in (search_button.click, query_box.submit):
        trigger(run_search, search_inputs, search_outputs, js=read_browser_timezone, **MODEL_QUEUE)
    apply_button.click(partial(run_search, applying_filters=True), search_inputs, search_outputs,
                       js=read_browser_timezone, **MODEL_QUEUE)
    reset_button.click(reset_filters, None, filter_inputs)
    title_only_box.change(update_domain_choices, title_only_box, domain_box, api_visibility="private")

    page_outputs = [page_state, caption_top, caption_bottom, explanation_html]
    for button, step in ((prev_top, -1), (prev_bottom, -1), (next_top, 1), (next_bottom, 1)):
        button.click(partial(change_page, step=step), [state, page_state], page_outputs)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue"), css=CSS)
