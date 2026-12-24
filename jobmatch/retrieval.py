"""Two retrievers with the same interface: search(query, k) -> [(job_id, score)].

BM25Retriever   keyword baseline (classic information retrieval)
DenseRetriever  embeddings + FAISS (semantic search)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9+#.]+")
_STOP = set("""a an and are as at be by for from has have in is it its of on or our that the
to was we will with you your this they their who what which can all any not but if into than
then there these those also such may more most other some very job role work team""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class BM25Retriever:
    def __init__(self, ids: Sequence[str], texts: Sequence[str]):
        from rank_bm25 import BM25Okapi

        self.ids = list(ids)
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


Embedder = Callable[[list[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Embedder:
    """Pretrained transformer: we only run it, we never train it."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def embed(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, show_progress_bar=False,
                            normalize_embeddings=True).astype("float32")

    return embed


class DenseRetriever:
    """Cosine similarity over normalised embeddings, using a FAISS inner-product index."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray, embed: Embedder):
        import faiss

        self.ids = list(ids)
        self.embed = embed
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @classmethod
    def build(cls, ids: Sequence[str], texts: Sequence[str], embed: Embedder) -> "DenseRetriever":
        return cls(ids, embed(list(texts)), embed)

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        import faiss

        q = np.ascontiguousarray(self.embed([query]), dtype="float32")
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, min(k, len(self.ids)))
        return [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]

    def save(self, folder: str | Path) -> None:
        import faiss

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "jobs.faiss"))
        (folder / "job_ids.json").write_text(json.dumps(self.ids))

    @classmethod
    def load(cls, folder: str | Path, embed: Embedder) -> "DenseRetriever":
        import faiss

        folder = Path(folder)
        obj = cls.__new__(cls)
        obj.ids = json.loads((folder / "job_ids.json").read_text())
        obj.embed = embed
        obj.index = faiss.read_index(str(folder / "jobs.faiss"))
        return obj
