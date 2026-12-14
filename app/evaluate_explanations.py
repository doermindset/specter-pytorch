import argparse
import html
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.explain import MAX_DELTA, STEP_SCHEDULE, Explainer, highlight_html
from app.paths import CHECKPOINT_PATH
from app.search import MAX_LENGTH, MAX_RESULTS, Filters, SearchEngine

QUERIES = (
    "cognitive behavioural therapy for depression",
    "monetary policy and inflation expectations",
    "deep learning for skin cancer classification from images",
)
SCORE_TOLERANCE = 1e-4


def select_cases(results, results_with_title_only, tokenizer):
    cases = {}
    for paper in results:
        if paper.title or paper.abstract:
            cases["highest-ranked"] = paper
            break

    for paper in results_with_title_only:
        if paper.title and not paper.abstract:
            cases["title-only"] = paper
            break

    for paper in results:
        if paper is not cases.get("highest-ranked") and paper.abstract:
            full = tokenizer(paper.title, paper.abstract, truncation=False, verbose=False)
            kept = tokenizer(paper.title, paper.abstract, max_length=MAX_LENGTH, truncation=True)
            if full.sequence_ids().count(1) > kept.sequence_ids().count(1):
                cases["truncated-abstract"] = paper
                break
    return cases


def evaluate_case(query, case, paper, explanation):
    texts = {"title": paper.title, "abstract": paper.abstract}
    word_sum = math.fsum(word.score for word in explanation.words)
    score_difference = abs(explanation.score - paper.score)
    completeness_error = abs(explanation.score - explanation.baseline_score - word_sum)
    rendered = highlight_html(explanation)
    display = {}
    for field, text in texts.items():
        end_of_visible_text = explanation.seen_chars[field]
        words = sorted((word for word in explanation.words if word.field == field), key=lambda word: word.start)
        truncated = end_of_visible_text < len(text)
        spans_valid = 0 <= end_of_visible_text <= len(text) and all(
            0 <= word.start < word.end <= end_of_visible_text for word in words
        ) and all(left.end <= right.start for left, right in zip(words, words[1:]))
        if truncated:
            suffix = html.escape(text[end_of_visible_text:])
            grey_suffix = f'title="Beyond the {MAX_LENGTH}-token limit: not seen by the model">{suffix}</span>'
            spans_valid = spans_valid and grey_suffix in rendered
        display[field] = {"truncated": truncated, "spans_valid": spans_valid}

    display_ok = all(field["spans_valid"] for field in display.values())
    if case == "truncated-abstract":
        display_ok = display_ok and display["abstract"]["truncated"]
    if case == "title-only":
        display_ok = display_ok and "<i>No abstract available</i>" in rendered

    words = sorted(explanation.words, key=lambda word: -abs(word.score))
    positive = [word for word in words if word.score > 0][:8]
    negative = [word for word in words if word.score < 0][:8]
    top_words = {
        sign: [{"text": texts[word.field][word.start:word.end], "field": word.field,
                "score": word.score, "partial": word.partial} for word in selected]
        for sign, selected in (("positive", positive), ("negative", negative))
    }
    return {
        "query": query,
        "case": case,
        "paper_id": paper.paper_id,
        "rank": paper.rank,
        "title": paper.title,
        "search_score": paper.score,
        "explanation_score": explanation.score,
        "absolute_score_difference": score_difference,
        "baseline_score": explanation.baseline_score,
        "word_attribution_sum": word_sum,
        "completeness_error": completeness_error,
        "captum_delta": explanation.delta,
        "integration_steps": explanation.n_steps,
        "display": display,
        "display_checks_passed": display_ok,
        "top_words": top_words,
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append", help="Use this query instead of the defaults. May be repeated.")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "explanation_evaluation.json")
    args = parser.parse_args()
    queries = [query.strip() for query in args.query or QUERIES]
    if not all(queries):
        parser.error("Queries must contain text.")

    engine = SearchEngine()
    explainer = Explainer(engine)
    records, missing_cases = [], []
    for query in queries:
        results, query_vector, _, _ = engine.search(query)
        with_title_only, _, _, _ = engine.search(query, Filters(require_abstract=False))
        cases = select_cases(results, with_title_only, engine.tokenizer)
        for case in ("highest-ranked", "title-only", "truncated-abstract"):
            if case not in cases:
                missing_cases.append({"query": query, "case": case})
                continue
            paper = cases[case]
            print(f"Explaining {case} result at rank {paper.rank} for {query!r}", flush=True)
            explanation = explainer.explain(query_vector, paper.title, paper.abstract)
            record = evaluate_case(query, case, paper, explanation)
            records.append(record)
            print(f"  Score difference {record['absolute_score_difference']:.6g}, "
                  f"completeness error {record['completeness_error']:.4f}, "
                  f"{record['integration_steps']} steps", flush=True)

    if not records:
        sys.exit("No search results contained text to explain.")

    errors = [record["completeness_error"] for record in records]
    summary = {
        "cases_evaluated": len(records),
        "max_absolute_score_difference": max(record["absolute_score_difference"] for record in records),
        "score_differences_above_tolerance": sum(record["absolute_score_difference"] > SCORE_TOLERANCE for record in records),
        "median_completeness_error": median(errors),
        "max_completeness_error": max(errors),
        "completeness_errors_above_tolerance": sum(error > MAX_DELTA for error in errors),
        "cases_retried": sum(record["integration_steps"] > STEP_SCHEDULE[0] for record in records),
        "display_checks_passed": sum(record["display_checks_passed"] for record in records),
    }
    report = {"date": datetime.now(UTC).isoformat(timespec="seconds"),
              "checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT)), "device": engine.device,
              "retrieval_cutoff": MAX_RESULTS, "queries": queries,
              "score_tolerance": SCORE_TOLERANCE, "completeness_tolerance": MAX_DELTA,
              "integration_step_schedule": STEP_SCHEDULE, "summary": summary,
              "missing_cases": missing_cases, "cases": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved the evaluation to {args.out}")


if __name__ == "__main__":
    run()
