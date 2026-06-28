import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.metrics import homogeneity_score, completeness_score, v_measure_score
from sklearn.neighbors import NearestNeighbors

from eval.tsne import load_embeddings, sample_embeddings, run_tsne_gpu
from config.tsne import MODEL_PATHS, DEFAULT_TSNE_CONFIG
from config.dbscan import DBSCAN_EPS_QUANTILES, DBSCAN_MIN_SAMPLES_VALUES, DBSCAN_OUTPUT_DIR


def score_dbscan(tsne_embeddings, labels, eps, min_samples):
    cluster_labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(tsne_embeddings)
    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
    n_noise = int(np.sum(cluster_labels == -1))
    noise_frac = n_noise / len(cluster_labels)
    scores = {
        "eps": eps,
        "min_samples": min_samples,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_frac": noise_frac,
        "homogeneity": homogeneity_score(labels, cluster_labels),
        "completeness": completeness_score(labels, cluster_labels),
        "v_measure": v_measure_score(labels, cluster_labels),
    }
    return scores, cluster_labels


def suggest_eps_values(tsne_embeddings, min_samples):
    neighbors = NearestNeighbors(n_neighbors=min_samples)
    neighbors.fit(tsne_embeddings)
    distances, _ = neighbors.kneighbors(tsne_embeddings)
    kth_distances = distances[:, -1]
    eps_values = np.quantile(kth_distances, DBSCAN_EPS_QUANTILES)
    return np.unique(np.round(eps_values, 3))


def grid_search_dbscan(tsne_embeddings, labels):
    results = []
    for min_samples in DBSCAN_MIN_SAMPLES_VALUES:
        eps_values = suggest_eps_values(tsne_embeddings=tsne_embeddings,min_samples=min_samples)
        for eps in eps_values:
            scores, _ = score_dbscan(
                tsne_embeddings=tsne_embeddings,
                labels=labels,
                eps=float(eps),
                min_samples=int(min_samples),
            )
            results.append(scores)

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by=["v_measure", "homogeneity", "completeness"],
        ascending=False,
    ).reset_index(drop=True)
    return results_df


def filter_results_around_cluster_count(results_df, target_clusters, cluster_window):
    filtered_df = results_df[
        (results_df["n_clusters"] >= target_clusters - cluster_window) &
        (results_df["n_clusters"] <= target_clusters + cluster_window)
    ].copy()
    filtered_df = filtered_df.sort_values(by=["v_measure", "homogeneity", "completeness"],ascending=False,).reset_index(drop=True)
    return filtered_df


def get_embeddings_path(model_name):
    if model_name not in MODEL_PATHS:
        available_models = ", ".join(MODEL_PATHS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available_models}")
    return MODEL_PATHS[model_name]

def save_filtered_results(filtered_df, model_name, output_dir=DBSCAN_OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}_dbscan_filtered_results.csv"
    filtered_df.to_csv(output_path, index=False)
    print(f"Saved filtered DBSCAN results: {output_path}")

def run():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=list(MODEL_PATHS.keys()), default="scibert")
    parser.add_argument("--sample-size", type=int, default=17000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-clusters", type=int, default=10)
    parser.add_argument("--cluster-window", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    embeddings_path = get_embeddings_path(args.model)

    print(f"Model: {args.model}")
    print(f"Embeddings path: {embeddings_path}")

    sample_size = None if args.sample_size <= 0 else args.sample_size

    paper_ids, embeddings, labels, class_names = load_embeddings(embeddings_path)
    paper_ids, embeddings, labels, class_names = sample_embeddings(paper_ids=paper_ids,embeddings=embeddings,labels=labels, class_names=class_names,sample_size=sample_size, seed=args.seed)

    print("\nUsing default t-SNE config:")
    print(json.dumps(DEFAULT_TSNE_CONFIG, indent=2, default=str))

    print("\nRunning t-SNE")
    tsne_embeddings = run_tsne_gpu(embeddings=embeddings, config=DEFAULT_TSNE_CONFIG, seed=args.seed, verbose=args.verbose)

    print("\nRunning DBSCAN grid search")
    results_df = grid_search_dbscan(tsne_embeddings=tsne_embeddings, labels=labels)
    filtered_df = filter_results_around_cluster_count(results_df=results_df, target_clusters=args.target_clusters, cluster_window=args.cluster_window)

    print(f"\nDBSCAN results with clusters around {args.target_clusters} ± {args.cluster_window}:")
    if len(filtered_df) == 0:
        print("No DBSCAN results found in that cluster range.")
    else:
        print(filtered_df.head(20).to_string(index=False))

    save_filtered_results(filtered_df=filtered_df,model_name=args.model)


if __name__ == "__main__":
    run()
