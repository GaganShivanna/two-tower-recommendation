from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np


class FaissRetriever:
    """FAISS IVF index for approximate nearest neighbor item retrieval."""

    def __init__(self, embedding_dim: int, nlist: int = 256, nprobe: int = 16):
        self.embedding_dim = embedding_dim
        self.nlist = nlist
        self.nprobe = nprobe
        self.index: faiss.Index | None = None
        self.item_ids: np.ndarray | None = None

    def build(self, embeddings: np.ndarray, item_ids: np.ndarray) -> None:
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        faiss.normalize_L2(embeddings)
        n = embeddings.shape[0]
        self.item_ids = item_ids.astype(np.int64)

        # IVF requires enough points to train; fall back to flat index for small catalogs
        nlist = min(self.nlist, max(n // 40, 1))
        if n < 1000 or n < nlist * 40:
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            self.index.add(embeddings)
            return

        quantizer = faiss.IndexFlatIP(self.embedding_dim)
        self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
        self.index.train(embeddings)
        self.index.add(embeddings)
        self.index.nprobe = min(self.nprobe, nlist)

    def search(self, query_embeddings: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.index is None or self.item_ids is None:
            raise RuntimeError("Index not built. Call build() or load() first.")
        queries = np.ascontiguousarray(query_embeddings.astype(np.float32))
        faiss.normalize_L2(queries)
        scores, indices = self.index.search(queries, top_k)
        # Map FAISS row indices to item IDs
        item_ids = self.item_ids[indices]
        return scores, item_ids

    def save(self, index_path: Path, item_ids_path: Path, embeddings_path: Path | None = None) -> None:
        if self.index is None or self.item_ids is None:
            raise RuntimeError("Nothing to save")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        np.save(item_ids_path, self.item_ids)

    def load(self, index_path: Path, item_ids_path: Path) -> None:
        self.index = faiss.read_index(str(index_path))
        self.index.nprobe = self.nprobe
        self.item_ids = np.load(item_ids_path)
