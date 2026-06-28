MODEL_PATHS = {
    "scibert": "data/embeddings/labeled/scibert_mag_filtered.jsonl",
    "specter": "data/embeddings/labeled/vanilla_specter_mag_filtered.jsonl",
}

DEFAULT_TSNE_CONFIG = {
    "metric": "l2",
    "perplexity": 50,
    "learning_rate": 200.0,
    "max_iter": 2000,
    "init": "pca",
    "late_exaggeration": 1.5,
}

TSNE_PARAM_GRID = {
    "distance_metric": ["euclidean", "l2", "cosine"],
    "perplexity": [10, 30, 50],
    "learning_rate": [100.0, 200.0, 300.0],
    "init": ["pca", "random"],
    "late_exaggeration": [1.0, 1.5, 2.0],
    "max_iter": [1000, 2000],
}

CLASS_COLORS = {
    "Business": "#1f77b4",
    "Chemistry": "#ff7f0e",
    "Sociology": "#2ca02c",
    "Economics": "#d62728",
    "Computer science": "#9467bd",
    "Physics": "#8c564b",
    "Environmental science": "#e377c2",
    "Mathematics": "#7f7f7f",
    "Engineering": "#bcbd22",
    "Medicine": "#17becf",
}