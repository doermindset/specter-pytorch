import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.paths import EMBEDDINGS_JSONL, HNSW_ABSTRACT, HNSW_ALL, INDEX_NPZ, METADATA_PATH
from config.config import MODEL_TOKENIZERS

HNSW_M = 32                # graph degree
HNSW_EF_CONSTRUCTION = 200
MAX_UNKNOWN_SHARE = 0.3    # few papers are near this value: most have almost no [UNK] tokens, or mostly [UNK]
MAX_LENGTH = 512           # same as the embedding export in datasets/semantic_scholar_dataset.py


def unknown_shares(papers, batch_size=500):
    """Share of [UNK] among the title and abstract tokens the model sees, for each paper."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_TOKENIZERS["specter"])
    shares = []
    for start in tqdm(range(0, len(papers), batch_size), desc="checking vocabulary", mininterval=2):
        batch = papers[start:start + batch_size]
        encoded = tokenizer([p.get("title") or "" for p in batch], [p.get("abstract") or "" for p in batch],
                            max_length=MAX_LENGTH, truncation=True, return_special_tokens_mask=True)
        for ids, special in zip(encoded["input_ids"], encoded["special_tokens_mask"]):
            # [UNK] is itself a special token, so it is counted by id and never through the mask.
            text = [i for i, s in zip(ids, special) if not s or i == tokenizer.unk_token_id]
            shares.append(text.count(tokenizer.unk_token_id) / len(text) if text else 1.0)
    return np.array(shares, dtype=np.float32)


def run():
    paper_ids, vectors = [], []
    with open(EMBEDDINGS_JSONL, encoding="utf-8") as f:
        for line in tqdm(f, desc="reading embeddings", mininterval=2):
            if not line.strip():
                continue
            row = json.loads(line)
            paper_ids.append(row["paper_id"])
            vectors.append(np.asarray(row["embedding"], dtype=np.float32))
    if len(set(paper_ids)) != len(paper_ids):
        sys.exit("Duplicate paper ids in the embeddings file")

    matrix = np.stack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        sys.exit("Embeddings contain zero or non-finite vectors")
    matrix = np.ascontiguousarray(matrix / norms, dtype=np.float32)

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)
    papers = [metadata[pid] for pid in paper_ids]
    readable = unknown_shares(papers) <= MAX_UNKNOWN_SHARE
    has_abstract = np.array([bool((p.get("abstract") or "").strip()) for p in papers])
    readable_rows = np.flatnonzero(readable)
    abstract_rows = np.flatnonzero(readable & has_abstract)

    graphs = {HNSW_ALL: build_hnsw(matrix[readable_rows]), HNSW_ABSTRACT: build_hnsw(matrix[abstract_rows])}

    INDEX_NPZ.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = INDEX_NPZ.with_name(INDEX_NPZ.stem + ".tmp.npz")
    np.savez(tmp_npz, embeddings=matrix, paper_ids=np.array(paper_ids), readable_rows=readable_rows,
             abstract_rows=abstract_rows, max_unknown_share=MAX_UNKNOWN_SHARE,
             build_id=datetime.now(UTC).isoformat())
    for path, index in graphs.items():
        faiss.write_index(index, str(path.with_name(path.name + ".tmp")))
    INDEX_NPZ.unlink(missing_ok=True)  # if interrupted below, the app asks for a rebuild instead of mixing builds
    for path in graphs:
        path.with_name(path.name + ".tmp").replace(path)
    tmp_npz.replace(INDEX_NPZ)
    print(f"Saved {matrix.shape[0]} x {matrix.shape[1]} embeddings ({len(readable_rows)} readable, "
          f"{len(abstract_rows)} of them with an abstract) to {INDEX_NPZ} "
          f"and the graphs to {HNSW_ALL.name}, {HNSW_ABSTRACT.name}")


def build_hnsw(vectors):
    start = time.time()
    index = faiss.IndexHNSWFlat(vectors.shape[1], HNSW_M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.add(vectors)
    print(f"Built HNSW over {vectors.shape[0]} papers (M={HNSW_M}, efConstruction={HNSW_EF_CONSTRUCTION}) "
          f"in {time.time() - start:.1f}s")
    return index


if __name__ == "__main__":
    run()
