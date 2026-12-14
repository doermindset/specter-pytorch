import json
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.paths import CHECKPOINT_PATH, HNSW_ABSTRACT, HNSW_ALL, INDEX_NPZ, METADATA_PATH, S2_CACHE_PATH
from config.config import MODEL_TOKENIZERS
from eval.save_embeddings import load_model

MAX_LENGTH = 512  # same as the embedding export in datasets/semantic_scholar_dataset.py
MAX_RESULTS = 500
HNSW_EF_SEARCH = 1000        # candidate list size; must be >= MAX_RESULTS (see app/evaluate_hnsw.py)

# Captum attaches hooks to the embedding layer while it explains, so a search running at the same
# time would be computed through them. Every use of the model takes this lock.
MODEL_LOCK = threading.Lock()


def canonical_domain(name: str) -> str:
    """Semantic Scholar spells some fields two ways, e.g. 'Agricultural And Food Sciences'."""
    return " ".join(w.lower() if w.lower() in ("and", "of") else w for w in name.split())


@dataclass
class Filters:
    """Applied to the whole corpus before ranking, so the top results always satisfy them."""
    year_from: int | None = None      # inclusive; None = no lower bound
    year_to: int | None = None        # inclusive; None = no upper bound
    domains: list[str] = field(default_factory=list)  # match any; empty = all domains
    open_access_only: bool = False
    min_citations: int = 0
    require_abstract: bool = True     # False also searches papers that only have a title


@dataclass
class Result:
    rank: int
    score: float
    paper_id: str
    title: str
    abstract: str
    year: int | None
    authors: list[str]
    citations: int | None
    fields_of_study: list[str]
    is_open_access: bool | None
    open_access_url: str | None
    url: str | None


class SearchEngine:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_TOKENIZERS["specter"])
        self.model = load_model("specter", str(CHECKPOINT_PATH)).to(self.device).eval()

        if not all(p.exists() for p in (INDEX_NPZ, HNSW_ALL, HNSW_ABSTRACT)):
            sys.exit("Search index not found: run `python app/build_index.py` first")
        with np.load(INDEX_NPZ) as data:
            self.embeddings = data["embeddings"]          # already L2-normalised
            self.paper_ids = data["paper_ids"].tolist()
            if "readable_rows" not in data:
                sys.exit("The search index is from an older version: run `python app/build_index.py` again")
            readable_rows, abstract_rows = data["readable_rows"], data["abstract_rows"]
            self.build_id = str(data["build_id"])         # ties saved evaluations to this index
        self.readable = np.zeros(len(self.paper_ids), dtype=bool)
        self.readable[readable_rows] = True
        # graph name -> (FAISS index, corpus row of each graph label)
        self.graphs = {
            "all": (faiss.read_index(str(HNSW_ALL)), readable_rows),
            "abstract": (faiss.read_index(str(HNSW_ABSTRACT)), abstract_rows),
        }
        if any(index.ntotal != len(rows) for index, rows in self.graphs.values()):
            sys.exit("HNSW index and embeddings are out of step: run `python app/build_index.py` again")
        with open(METADATA_PATH, encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.s2 = {}
        if S2_CACHE_PATH.exists():
            with open(S2_CACHE_PATH, encoding="utf-8") as f:
                self.s2 = json.load(f)
        self._check_index_consistency()
        self._build_filter_arrays()

    def _check_index_consistency(self, n_samples: int = 64):
        """Refuse to start if the graphs, the embeddings or the checkpoint come from different builds.

        - Each graph stores its own copy of the vectors: sampled labels must equal the npz rows they map to
          (catches an interrupted or mixed rebuild, where row counts can still agree).
        - Papers re-embedded with the loaded checkpoint must match the stored vectors (catches a checkpoint
          replaced without re-exporting the embeddings).
        """
        rng = np.random.default_rng(0)
        for name, (index, rows) in self.graphs.items():
            if index.ntotal != len(rows):
                sys.exit(f"HNSW graph '{name}' does not match the embeddings: run `python app/build_index.py` again")
            labels = rng.choice(index.ntotal, size=min(n_samples, index.ntotal), replace=False)
            stored = np.stack([index.reconstruct(int(label)) for label in labels])
            if not np.allclose(stored, self.embeddings[rows[labels]], atol=1e-5):
                sys.exit(f"HNSW graph '{name}' and the embeddings come from different builds: "
                         "run `python app/build_index.py` again")
        for row in rng.choice(len(self.paper_ids), size=3, replace=False):
            meta = self.metadata[self.paper_ids[row]]
            enc = self.encode(meta.get("title") or "", meta.get("abstract") or "").to(self.device)
            with torch.no_grad():
                vector = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])[0].cpu().numpy()
            if float(vector @ self.embeddings[row] / np.linalg.norm(vector)) < 0.999:
                sys.exit(f"The paper embeddings were not computed with {CHECKPOINT_PATH.name}: export them again "
                         "with eval/save_embeddings.py, then run `python app/build_index.py`")

    def _build_filter_arrays(self):
        papers = [self.paper(pid) for pid in self.paper_ids]
        self.has_abstract = np.array([bool(p["abstract"]) for p in papers])
        self.has_s2 = np.array([bool(self.s2.get(pid)) for pid in self.paper_ids])
        self.years = np.array([p["year"] if p["year"] else -1 for p in papers])  # -1 = unknown
        self.citations = np.array([p["citations"] if p["citations"] is not None else -1 for p in papers])
        self.open_access = np.array([bool(p["is_open_access"]) for p in papers])
        self.domains = sorted({d for p in papers for d in p["fields_of_study"]})
        index = {d: i for i, d in enumerate(self.domains)}
        self.domain_matrix = np.zeros((len(papers), len(self.domains)), dtype=bool)
        for row, p in enumerate(papers):
            for d in p["fields_of_study"]:
                self.domain_matrix[row, index[d]] = True
        known = self.years[self.years > 0]
        self.year_range = (int(known.min()), int(known.max()))

    def encode(self, title: str, abstract: str = "") -> dict:
        """Tokenize exactly as the stored paper embeddings were: (title, abstract) pair."""
        return self.tokenizer(title, abstract, max_length=MAX_LENGTH, truncation=True, return_tensors="pt")

    @torch.no_grad()
    def embed_query(self, query: str) -> np.ndarray:
        # The query is treated like a paper that only has a title.
        enc = self.encode(query, "").to(self.device)
        with MODEL_LOCK:
            vector = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])[0]
        return vector.cpu().numpy()

    def paper(self, paper_id: str) -> dict:
        meta = self.metadata[paper_id]
        s2 = self.s2.get(paper_id) or {}
        return {
            "paper_id": paper_id,
            "title": meta.get("title") or "",
            "abstract": (meta.get("abstract") or "").strip(),
            "year": meta.get("year") or s2.get("year"),  # SciDocs first, Semantic Scholar fills gaps
            "authors": s2.get("authors") or [],
            "citations": s2.get("citations"),
            "fields_of_study": list(dict.fromkeys(canonical_domain(d) for d in s2.get("fields_of_study") or [])),
            "is_open_access": s2.get("is_open_access"),
            "open_access_url": s2.get("open_access_url"),
            "url": s2.get("url"),
        }

    def filter_mask(self, f: Filters) -> np.ndarray:
        mask = self.readable.copy()
        if f.require_abstract:
            mask &= self.has_abstract
        if f.year_from is not None:
            mask &= (self.years > 0) & (self.years >= f.year_from)   # unknown years (-1) drop out
        if f.year_to is not None:
            mask &= (self.years > 0) & (self.years <= f.year_to)
        if f.domains:
            cols = [self.domains.index(d) for d in f.domains if d in self.domains]
            mask &= self.domain_matrix[:, cols].any(axis=1)
        if f.open_access_only:
            mask &= self.open_access
        if f.min_citations > 0:
            mask &= self.citations >= f.min_citations  # unknown citations (-1) drop out
        return mask

    def exact_search(self, query_unit: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
        """Exact top-k row indices by cosine similarity among rows where mask is True."""
        candidates = np.flatnonzero(mask)
        k = min(k, len(candidates))
        if k == 0:
            return candidates[:0]
        scores = self.embeddings[candidates] @ query_unit
        top = np.argpartition(-scores, k - 1)[:k]
        return candidates[top[np.argsort(-scores[top])]]

    def hnsw_search(self, query_unit: np.ndarray, graph: str, k: int, ef_search: int = HNSW_EF_SEARCH,
                    mask: np.ndarray | None = None) -> np.ndarray:
        """Approximate top-k corpus rows from one HNSW graph.

        mask (corpus rows) filters inside the graph walk. The app does not use it; evaluate_hnsw.py
        does, to show why: recall drops sharply.
        """
        index, rows = self.graphs[graph]
        params = faiss.SearchParametersHNSW()
        params.efSearch = max(ef_search, k)
        if mask is not None:
            local = mask[rows]
            k = min(k, int(local.sum()))
            bits = np.packbits(local, bitorder="little")
            params.sel = faiss.IDSelectorBitmap(len(bits), faiss.swig_ptr(bits))  # n = bytes
        k = min(k, index.ntotal)
        if k == 0:
            return np.array([], dtype=np.int64)
        _, labels = index.search(query_unit[None, :].astype(np.float32), k, params=params)
        labels = labels[0]
        return rows[labels[labels >= 0]]

    @staticmethod
    def needs_exact(f: Filters) -> bool:
        return (f.year_from is not None or f.year_to is not None or bool(f.domains)
                or f.open_access_only or f.min_citations > 0)

    def retrieve(self, query_unit: np.ndarray, filters: Filters, k: int) -> tuple[np.ndarray, str]:
        """Corpus rows of the top-k papers and the method used ("hnsw" or "exact")."""
        if self.needs_exact(filters):
            return self.exact_search(query_unit, self.filter_mask(filters), k), "exact"
        return self.hnsw_search(query_unit, self.graph_name(filters), k), "hnsw"

    @staticmethod
    def graph_name(f: Filters) -> str:
        return "abstract" if f.require_abstract else "all"

    def score_spread(self, query_vector: np.ndarray, filters: Filters) -> tuple[float, float] | None:
        """Median and lowest similarity among the papers that pass the filters, to put the scores in context."""
        mask = self.filter_mask(filters)
        if not mask.any():
            return None
        scores = (self.embeddings @ (query_vector / np.linalg.norm(query_vector)).astype(np.float32))[mask]
        return float(np.median(scores)), float(scores.min())

    def search(self, query: str, filters: Filters | None = None, k: int = MAX_RESULTS):
        """Top-k papers passing the filters, the query embedding (for the explainer), the number of
        papers that pass the filters, and the retrieval method used."""
        filters = filters or Filters()
        query_vector = self.embed_query(query)
        query_unit = (query_vector / np.linalg.norm(query_vector)).astype(np.float32)
        n_matching = int(self.filter_mask(filters).sum())
        rows, method = self.retrieve(query_unit, filters, k)
        scores = self.embeddings[rows] @ query_unit      # exact cosine shown for every result
        order = np.argsort(-scores, kind="stable")
        results = [Result(rank=i + 1, score=float(scores[j]), **self.paper(self.paper_ids[rows[j]]))
                   for i, j in enumerate(order)]
        return results, query_vector, n_matching, method
