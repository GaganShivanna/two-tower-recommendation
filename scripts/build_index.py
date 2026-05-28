#!/usr/bin/env python3
"""Rebuild FAISS index from a trained two-tower checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from recsys.config import load_config
from recsys.models.two_tower import TwoTowerModel
from recsys.retrieval.faiss_index import FaissRetriever
from recsys.training.train import build_item_embeddings, model_config_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index from checkpoint")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--checkpoint", default=None, help="Override two-tower checkpoint path")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    cfg = load_config(args.config, str(root))
    data_dir = root / cfg.paths.data_dir
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else root / cfg.paths.two_tower_checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("config", model_config_dict(cfg))
    model = TwoTowerModel(model_cfg)
    model.load_state_dict(ckpt["model_state"])
    device = torch.device(cfg.training.device)
    model.to(device).eval()

    embeddings, item_ids = build_item_embeddings(model, cfg, data_dir, device)
    retriever = FaissRetriever(
        embedding_dim=cfg.embedding_dim,
        nlist=cfg.retrieval.faiss_nlist,
        nprobe=cfg.retrieval.faiss_nprobe,
    )
    retriever.build(embeddings, item_ids)
    retriever.save(
        artifacts / "faiss.index",
        artifacts / "item_ids.npy",
    )
    np.save(artifacts / "item_embeddings.npy", embeddings)
    print(f"Index built: {len(item_ids)} items -> {artifacts}")


if __name__ == "__main__":
    main()
