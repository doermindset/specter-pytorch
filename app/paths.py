from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "data" / "scidocs" / "paper_metadata_mag_mesh.json"
EMBEDDINGS_JSONL = ROOT / "data" / "embeddings" / "specter.jsonl"
CHECKPOINT_PATH = ROOT / "checkpoints" / "vanila_specter" / "results.ckpt"

CACHE_DIR = ROOT / "app" / "cache"
INDEX_NPZ = CACHE_DIR / "specter_index.npz"
HNSW_ALL = CACHE_DIR / "specter_hnsw_all.faiss"
HNSW_ABSTRACT = CACHE_DIR / "specter_hnsw_abstract.faiss"
S2_CACHE_PATH = CACHE_DIR / "semantic_scholar.json"
S2_DATES_PATH = CACHE_DIR / "semantic_scholar_dates.json"
HNSW_RECALL_PATH = ROOT / "results" / "hnsw_recall.json"
