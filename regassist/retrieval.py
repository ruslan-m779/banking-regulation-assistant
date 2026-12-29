"""Three ways to find relevant chunks: keywords (BM25), embeddings, and both."""
import hashlib
import re

import numpy as np
from fastembed import TextEmbedding
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from .documents import ROOT

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
INDEX_DIR = ROOT / "data" / "index"
METHODS = ("bm25", "dense", "hybrid")


class LocalEmbeddings(Embeddings):
    """Runs a small open embedding model on the CPU. No API key, no cost."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def unit_rows(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Score each item by the sum of 1 / (k + rank) over the rankings."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class SearchIndex:
    def __init__(self, chunks: list[Document], embeddings: Embeddings, cache: bool = True):
        self.chunks = chunks
        self.embeddings = embeddings
        self.bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
        self.vectors = unit_rows(self._embed_chunks(cache))

    def _embed_chunks(self, cache: bool) -> np.ndarray:
        texts = [c.page_content for c in self.chunks]
        key = hashlib.sha256("\0".join([EMBEDDING_MODEL, *texts]).encode()).hexdigest()[:16]
        path = INDEX_DIR / f"{key}.npy"
        if cache and path.exists():
            return np.load(path)
        vectors = np.array(self.embeddings.embed_documents(texts))
        if cache:
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            np.save(path, vectors)
        return vectors

    def rank_bm25(self, query: str, n: int) -> list[int]:
        return np.argsort(-self.bm25.get_scores(tokenize(query)), kind="stable")[:n].tolist()

    def rank_dense(self, query: str, n: int) -> list[int]:
        q = unit_rows(np.array(self.embeddings.embed_query(query)))
        return np.argsort(-(self.vectors @ q), kind="stable")[:n].tolist()

    def search(self, query: str, method: str = "hybrid", k: int = 6) -> list[Document]:
        if method == "bm25":
            ranking = self.rank_bm25(query, k)
        elif method == "dense":
            ranking = self.rank_dense(query, k)
        elif method == "hybrid":
            pool = max(30, k)
            ranking = reciprocal_rank_fusion([self.rank_bm25(query, pool), self.rank_dense(query, pool)])
        else:
            raise ValueError(f"Unknown method {method!r}, expected one of {METHODS}")
        return [self.chunks[i] for i in ranking[:k]]


class RegulationRetriever(BaseRetriever):
    """LangChain wrapper, so the index can be used in any LangChain chain."""

    index: SearchIndex
    method: str = "hybrid"
    k: int = 6
    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.index.search(query, self.method, self.k)
