#!/usr/bin/env python3
"""Build FAISS index in a clean process (avoids PyTorch + FAISS crash on macOS)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from recsys.retrieval.faiss_index import FaissRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", required=True, help="Path to .npy embeddings matrix")
    parser.add_argument("--item-ids", required=True, help="Path to .npy item id array")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    embeddings = np.load(args.embeddings)
    item_ids = np.load(args.item_ids)
    artifacts = Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)

    retriever = FaissRetriever(
        embedding_dim=cfg["embedding_dim"],
        nlist=cfg["retrieval"]["faiss_nlist"],
        nprobe=cfg["retrieval"]["faiss_nprobe"],
    )
    retriever.build(embeddings, item_ids)
    retriever.save(
        artifacts / "faiss.index",
        artifacts / "item_ids.npy",
    )
    np.save(artifacts / "item_embeddings.npy", embeddings)
    print(f"FAISS index built for {len(item_ids)} items -> {artifacts}")


if __name__ == "__main__":
    main()
