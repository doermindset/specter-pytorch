import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cupy as cp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cuml.manifold import TSNE
from cuml.metrics.cluster import silhouette_score as gpu_silhouette_score

from config.tsne import MODEL_PATHS, DEFAULT_TSNE_CONFIG, TSNE_PARAM_GRID, CLASS_COLORS


def load_embeddings(path, label_key="class_label", name_key="class_name"):
    paper_ids = []
    embeddings = []
    labels = []
    class_names = []

    with open(path, "r") as f:
        for line in f:
            item = json.loads(line)
            paper_ids.append(item["paper_id"])
            embeddings.append(item["embedding"])
            labels.append(item[label_key])
            class_names.append(item[name_key])

    embeddings = np.array(embeddings, dtype=np.float32)
    labels = np.array(labels)
    class_names = np.array(class_names)

    print(f"Loaded {len(paper_ids)} embeddings")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Unique class labels: {np.unique(labels)}")
    print(f"Unique class names: {np.unique(class_names)}")

    return paper_ids, embeddings, labels, class_names

def sample_embeddings(paper_ids, embeddings, labels, class_names, sample_size=None, seed=42):
    if sample_size is None or sample_size >= len(embeddings):
        return paper_ids, embeddings, labels, class_names

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(embeddings), size=sample_size, replace=False)

    sampled_paper_ids = [paper_ids[i] for i in indices]
    sampled_embeddings = embeddings[indices]
    sampled_labels = labels[indices]
    sampled_class_names = class_names[indices]
    print(f"Sampled {sample_size} embeddings")
    return sampled_paper_ids, sampled_embeddings, sampled_labels, sampled_class_names

def run_tsne_gpu(embeddings, config, seed=42, verbose=False):
    embeddings_gpu = cp.asarray(embeddings, dtype=cp.float32)
    tsne = TSNE(
        n_components=2,
        perplexity=config["perplexity"],
        learning_rate=config["learning_rate"],
        max_iter=config["max_iter"],
        init=config["init"],
        random_state=seed,
        metric=config["metric"],
        late_exaggeration=config["late_exaggeration"],
        output_type="cupy",
        verbose=verbose,
    )

    tsne_embeddings = tsne.fit_transform(embeddings_gpu)

    return cp.asnumpy(tsne_embeddings)

def compute_best_tsne_config(embeddings, labels, param_grid, seed=42, save_path=None):
    results = []
    best = None

    embeddings_gpu = cp.asarray(embeddings, dtype=cp.float32)
    labels_gpu = cp.asarray(labels)

    for distance_metric in param_grid["distance_metric"]:
        for perplexity in param_grid["perplexity"]:
            for learning_rate in param_grid["learning_rate"]:
                for init in param_grid["init"]:
                    for late_exaggeration in param_grid["late_exaggeration"]:
                        for max_iter in param_grid.get("max_iter", [1000]):

                            silhouette_metric = "euclidean" if distance_metric == "l2" else distance_metric

                            config = {
                                "metric": distance_metric,
                                "silhouette_metric": "euclidean" if distance_metric == "l2" else distance_metric,
                                "perplexity": perplexity,
                                "learning_rate": learning_rate,
                                "max_iter": max_iter,
                                "init": init,
                                "late_exaggeration": late_exaggeration,
                            }

                            reducer = TSNE(
                                n_components=2,
                                perplexity=config["perplexity"],
                                learning_rate=config["learning_rate"],
                                max_iter=config["max_iter"],
                                init=config["init"],
                                metric=config["metric"],
                                late_exaggeration=config["late_exaggeration"],
                                random_state=seed,
                                output_type="cupy",
                            )

                            start = time.time()
                            tsne_embedding = reducer.fit_transform(embeddings_gpu)
                            seconds = time.time() - start

                            score = float(gpu_silhouette_score(tsne_embedding,labels_gpu,metric=silhouette_metric))
                            result = { **config, "silhouette": score, "seconds": seconds}
                            results.append(result)
                            print(result)

                            if best is None or score > best["silhouette"]:
                                best = result

    print(f"\nBest t-SNE config: {best}")
    results_df = pd.DataFrame(results)
    if save_path is not None:
        results_df.to_csv(save_path, index=False)
        print(f"Saved grid search results: {save_path}")

    return best, results_df

def plot_tsne(tsne_embeddings, class_names, title, output_path=None):
    unique_class_names = sorted(np.unique(class_names))
    fallback_cmap = plt.get_cmap("tab20")
    plt.figure(figsize=(10, 8))

    for idx, class_name in enumerate(unique_class_names):
        mask = class_names == class_name
        color = CLASS_COLORS.get(class_name, fallback_cmap(idx % 20))
        plt.scatter(tsne_embeddings[mask, 0], tsne_embeddings[mask, 1], s=8, alpha=0.7, color=color,label=class_name)

    plt.title(title)
    plt.xlabel("t-SNE dimension 1")
    plt.ylabel("t-SNE dimension 2")
    plt.legend(title="MAG class", markerscale=2, bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {output_path}")

def save_outputs(output_dir, model_name, tsne_embeddings):
    output_path = output_dir / f"{model_name}_tsne.npy"
    np.save(output_path, tsne_embeddings)
    print(f"Saved t-SNE embeddings: {output_path}")

def get_embeddings_path(model_name):
    if model_name not in MODEL_PATHS:
        available_models = ", ".join(MODEL_PATHS.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available_models}")
    return MODEL_PATHS[model_name]


def run():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=list(MODEL_PATHS.keys()), required=True)
    parser.add_argument("--sample-size", type=int, default=17000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-search", action="store_true")
    parser.add_argument("--output-dir", default="outputs/tsne")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    model_name = args.model
    embeddings_path = get_embeddings_path(model_name=model_name)

    print(f"Model: {model_name}")
    print(f"Embeddings path: {embeddings_path}")

    paper_ids, embeddings, labels, class_names = load_embeddings(embeddings_path)
    sample_size = None if args.sample_size <= 0 else args.sample_size
    paper_ids, embeddings, labels, class_names = sample_embeddings(paper_ids=paper_ids, embeddings=embeddings,
                                                                   labels=labels, class_names=class_names,
                                                                   sample_size=sample_size, seed=args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.grid_search:
        print("\nRunning t-SNE grid search")
        grid_results_path = output_dir / f"{model_name}_tsne_grid_search_results.csv"
        tsne_config, _ = compute_best_tsne_config(embeddings=embeddings, labels=labels, param_grid=TSNE_PARAM_GRID,
                                                  seed=args.seed, save_path=grid_results_path)
    else:
        print("\nUsing default t-SNE config")
        tsne_config = DEFAULT_TSNE_CONFIG

    print("\nFinal t-SNE config:")
    print(json.dumps(tsne_config, indent=2, default=str))

    tsne_embeddings = run_tsne_gpu(embeddings=embeddings, config=tsne_config, seed=args.seed, verbose=args.verbose)

    save_outputs(output_dir=output_dir, model_name=model_name, tsne_embeddings=tsne_embeddings)

    plot_tsne(tsne_embeddings=tsne_embeddings, class_names=class_names, title=f"{model_name.upper()} t-SNE",
              output_path=output_dir / f"{model_name}_tsne.png")


if __name__ == "__main__":
    run()
