import argparse
import json
import random
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.paths import HNSW_RECALL_PATH
from app.search import HNSW_EF_SEARCH, MAX_RESULTS, Filters, SearchEngine

K = MAX_RESULTS
EF_VALUES = [500, 750, 1000, 1500, 2000]

# Two or more queries for each of the main MAG fields and the MeSH disease groups in the corpus.
QUERIES = [
    # computer science / engineering / mathematics
    "graph neural networks for molecular property prediction",
    "convolutional neural networks for image classification",
    "software defect prediction with machine learning",
    "wireless sensor network energy-efficient routing",
    "finite element analysis of composite structures",
    "convex optimization algorithms for large-scale problems",
    # physics / chemistry / materials / geology / environment
    "superconductivity in high temperature cuprates",
    "catalytic oxidation of carbon monoxide on platinum",
    "corrosion resistance of aluminium alloys",
    "seismic hazard assessment and earthquake ground motion",
    "climate change impact on crop yields",
    # biology / medicine (MeSH groups)
    "gene expression regulation by microRNAs",
    "cancer immunotherapy with checkpoint inhibitors",
    "treatment of type 2 diabetes with insulin",
    "risk factors for cardiovascular disease",
    "hepatitis C antiviral therapy outcomes",
    "HIV prevention and antiretroviral treatment",
    "chronic kidney disease progression",
    "cognitive behavioural therapy for depression",
    "Alzheimer's disease and neurodegeneration",
    # social sciences / humanities / business
    "monetary policy and inflation expectations",
    "corporate governance and firm performance",
    "voting behaviour and political parties",
    "social inequality and education attainment",
    "child language acquisition",
    "history of medieval Europe",
    "philosophy of mind and consciousness",
    "art history of Renaissance painting",
    "urban geography and city planning",
    "consumer behaviour and marketing strategy",
]

FILTER_SCENARIOS = {
    "years 2010-2020": Filters(year_from=2010, year_to=2020),
    "domain: Computer Science": Filters(domains=["Computer Science"]),
    "domain: Medicine": Filters(domains=["Medicine"]),
    "open access only": Filters(open_access_only=True),
    "min 100 citations": Filters(min_citations=100),
    "combined: 2005-2020, Medicine, OA, >=20 cit.": Filters(year_from=2005, year_to=2020, domains=["Medicine"],
                                                           open_access_only=True, min_citations=20),
}


COLLECTIONS = {  # HNSW graph name -> filters that select it
    "abstract": Filters(require_abstract=True),
    "all": Filters(require_abstract=False),
}


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return 1.0 if len(truth) == 0 else len(np.intersect1d(found, truth)) / len(truth)


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - start) * 1000


def summary(values):
    return {"mean": float(np.mean(values)), "min": float(np.min(values))}


def matches_full_sort(engine, query_unit, mask, found) -> bool:
    """Check exact_search against a plain sort of every score: distinct papers that pass the filters, with the
    best scores in order. Scores are compared rather than ids, so tied papers may swap."""
    if (found < 0).any() or len(np.unique(found)) != len(found) or not mask[found].all():
        return False
    best = np.sort((engine.embeddings @ query_unit)[mask])[::-1][:K]
    return len(found) == len(best) and bool(np.allclose(engine.embeddings[found] @ query_unit, best, rtol=0, atol=1e-6))


def evaluate(engine, query_units, graph, collection):
    mask = engine.filter_mask(collection)
    pairs = [timed(lambda qu=qu: engine.exact_search(qu, mask, K)) for qu in query_units]
    truths = [t for t, _ in pairs]
    out = {"n_papers": int(mask.sum()), "exact_ms": float(np.mean([ms for _, ms in pairs])),
           "exact_matches_full_sort": sum(matches_full_sort(engine, qu, mask, t) for qu, t in zip(query_units, truths)),
           "ef": {}, "filters": {}}
    if out["exact_matches_full_sort"] != len(query_units):
        sys.exit(f"Exact search is wrong for collection '{graph}', so recall cannot be measured. Nothing was saved.")
    for ef in EF_VALUES:
        pairs = [timed(lambda qu=qu: engine.hnsw_search(qu, graph, K, ef_search=ef)) for qu in query_units]
        out["ef"][ef] = {"recall": summary([recall(f, t) for (f, _), t in zip(pairs, truths)]),
                         "ms_mean": float(np.mean([ms for _, ms in pairs]))}

    for name, scenario in FILTER_SCENARIOS.items():
        filters = replace(scenario, require_abstract=collection.require_abstract)
        mask = engine.filter_mask(filters)
        pairs = [timed(lambda qu=qu: engine.retrieve(qu, filters, K)) for qu in query_units]
        truths = [found for (found, _), _ in pairs]
        in_graph = {}
        for ef in EF_VALUES:
            found = [engine.hnsw_search(qu, graph, K, ef_search=ef, mask=mask) for qu in query_units]
            in_graph[ef] = summary([recall(f, t) for f, t in zip(found, truths)])
        out["filters"][name] = {
            "n_passing": int(mask.sum()),
            "app_method": sorted({method for (_, method), _ in pairs}),
            "app_ms_mean": float(np.mean([ms for _, ms in pairs])),
            "app_matches_full_sort": sum(matches_full_sort(engine, qu, mask, t) for qu, t in zip(query_units, truths)),
            "in_graph_recall": in_graph,
        }
    return out


def print_report(name, n_queries, graph, res):
    print(f"\n=== {name} ({n_queries} queries), collection: {graph} ({res['n_papers']:,} papers) ===")
    print(f"\n1. HNSW Recall@{K}, no filters (exact search takes {res['exact_ms']:.0f} ms)")
    for ef, row in res["ef"].items():
        used = "  <- app" if ef == HNSW_EF_SEARCH else ""
        print(f"   ef={ef:<5} mean {row['recall']['mean']:.4f}  min {row['recall']['min']:.4f}  "
              f"{row['ms_mean']:5.2f} ms{used}")
    print(f"\n2. With filters: the app's method, and the recall of filtering inside the HNSW walk (not used)")
    print(f"   {'filters':46} {'passing':>8} {'app':>6} {'time':>7} {'= full sort':>12} "
          + " ".join(f"{'ef=' + str(ef):>15}" for ef in EF_VALUES))
    for s, row in res["filters"].items():
        cells = " ".join(f"{row['in_graph_recall'][ef]['mean']:.3f} ({row['in_graph_recall'][ef]['min']:.3f})"
                         for ef in EF_VALUES)
        print(f"   {s:46} {row['n_passing']:8,} {'/'.join(row['app_method']):>6} {row['app_ms_mean']:5.0f}ms "
              f"{str(row['app_matches_full_sort']) + '/' + str(n_queries):>12} {cells}")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--title-queries", type=int, default=70, help="Random paper titles used as queries")
    parser.add_argument("--out", default=str(HNSW_RECALL_PATH))
    args = parser.parse_args()

    engine = SearchEngine()
    rng = random.Random(0)
    titles = [engine.metadata[pid]["title"] for pid, readable in zip(engine.paper_ids, engine.readable)
              if readable and engine.metadata[pid].get("title")]
    query_sets = {"hand-written": QUERIES, "paper titles": rng.sample(titles, args.title_queries)}

    report = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "k": K,
              "build_id": engine.build_id, "app_ef_search": HNSW_EF_SEARCH, "app_recall": {}, "query_sets": {}}
    for name, queries in query_sets.items():
        units = []
        for q in queries:
            v = engine.embed_query(q)
            units.append((v / np.linalg.norm(v)).astype(np.float32))
        results = {graph: evaluate(engine, units, graph, filters) for graph, filters in COLLECTIONS.items()}
        report["query_sets"][name] = {"queries": queries, "collections": results}
        for graph, res in results.items():
            print_report(name, len(queries), graph, res)

    n_queries = sum(len(queries) for queries in query_sets.values())
    for graph in COLLECTIONS:
        per_set = [(len(q["queries"]), q["collections"][graph]["ef"][HNSW_EF_SEARCH]["recall"])
                   for q in report["query_sets"].values()]
        report["app_recall"][graph] = {"mean": sum(n * r["mean"] for n, r in per_set) / n_queries,
                                       "min": min(r["min"] for _, r in per_set), "n_queries": n_queries}
    print("\nRecall shown in the app:", json.dumps(report["app_recall"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved the full report to {out}")


if __name__ == "__main__":
    run()
