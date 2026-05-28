from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from recsys.config import load_config
from recsys.data.dataset import InteractionDataset, collate_batch
from recsys.training.data_stats import sync_config_from_data
from recsys.training.train_fusion import train_session_fusion
from recsys.models.reranker import Reranker, build_rerank_features
from recsys.models.session_fusion import SessionFusion
from recsys.models.two_tower import TwoTowerModel
def model_config_dict(cfg) -> dict:
    return {
        "num_users": cfg.num_users,
        "num_items": cfg.num_items,
        "num_categories": cfg.num_categories,
        "embedding_dim": cfg.embedding_dim,
        "max_history_len": cfg.max_history_len,
        "user_feature_dim": cfg.user_feature_dim,
        "item_feature_dim": cfg.item_feature_dim,
    }


def train_two_tower(
    cfg,
    data_dir: Path,
    device: torch.device,
    model: TwoTowerModel | None = None,
) -> TwoTowerModel:
    dataset = InteractionDataset(
        data_dir / "interactions.parquet",
        data_dir / "items.parquet",
        data_dir / "users.parquet",
        cfg.max_history_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0,
    )
    if model is None:
        model = TwoTowerModel(model_config_dict(cfg)).to(device)
    else:
        model = model.to(device)
    lr = cfg.training.learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.training.epochs, 1), eta_min=lr * 0.05
    )

    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name="two-tower-training"):
        mlflow.log_params({
            "batch_size": cfg.training.batch_size,
            "learning_rate": lr,
            "temperature": cfg.training.temperature,
            "num_hard_negatives": cfg.training.num_hard_negatives,
        })
        for epoch in range(cfg.training.epochs):
            total_loss = 0.0
            steps = 0
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model.training_step(
                    batch,
                    cfg.training.temperature,
                    cfg.training.num_hard_negatives,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            avg_loss = total_loss / max(steps, 1)
            scheduler.step()
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            print(f"Epoch {epoch + 1}/{cfg.training.epochs} loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.6f}")

    return model


def build_item_embeddings(model: TwoTowerModel, cfg, data_dir: Path, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    items = pd.read_parquet(data_dir / "items.parquet")
    item_ids = items["item_id"].values.astype(np.int64)
    category_ids = torch.tensor(items["category_id"].values, dtype=torch.long, device=device)
    features = items["features"].apply(
        lambda x: x if isinstance(x, (list, np.ndarray)) else [0.0] * cfg.item_feature_dim
    )
    item_features = torch.tensor(
        np.stack(features.values), dtype=torch.float32, device=device
    )
    ids_tensor = torch.tensor(item_ids, dtype=torch.long, device=device)

    embeddings = []
    batch_size = 2048
    model.eval()
    with torch.no_grad():
        for start in range(0, len(item_ids), batch_size):
            end = min(start + batch_size, len(item_ids))
            emb = model.encode_item(
                ids_tensor[start:end],
                category_ids[start:end],
                item_features[start:end],
            )
            embeddings.append(emb.cpu().numpy())
    return np.vstack(embeddings), item_ids


def build_faiss_index(
    cfg,
    embeddings: np.ndarray,
    item_ids: np.ndarray,
    artifacts: Path,
    config_path: Path,
) -> None:
    """Build FAISS in a subprocess so PyTorch and FAISS never share a process on macOS."""
    artifacts.mkdir(parents=True, exist_ok=True)
    tmp_emb = artifacts / "_embeddings_tmp.npy"
    tmp_ids = artifacts / "_item_ids_tmp.npy"
    np.save(tmp_emb, embeddings)
    np.save(tmp_ids, item_ids)

    root = artifacts.parent
    script = root / "scripts" / "build_faiss_only.py"
    env = os.environ.copy()
    src = str(root / "src")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{env.get('PYTHONPATH', '')}"

    subprocess.run(
        [
            sys.executable,
            str(script),
            "--embeddings",
            str(tmp_emb),
            "--item-ids",
            str(tmp_ids),
            "--artifacts",
            str(artifacts),
            "--config",
            str(config_path),
        ],
        check=True,
        cwd=str(root),
        env=env,
    )
    tmp_emb.unlink(missing_ok=True)
    tmp_ids.unlink(missing_ok=True)


def train_reranker(cfg, data_dir: Path, device: torch.device) -> Reranker:
    interactions = pd.read_parquet(data_dir / "interactions.parquet")
    items = pd.read_parquet(data_dir / "items.parquet").set_index("item_id")
    users = pd.read_parquet(data_dir / "users.parquet").set_index("user_id")
    all_item_ids = items.index.tolist()
    input_dim = cfg.user_feature_dim + cfg.item_feature_dim + 1
    model = Reranker(input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(42)

    features_list: list[torch.Tensor] = []
    labels: list[float] = []
    sample = interactions.sample(min(12000, len(interactions)), random_state=42)

    for _, row in sample.iterrows():
        uid, pos_iid = int(row["user_id"]), int(row["item_id"])
        uf = users.loc[uid]["features"]
        if not isinstance(uf, (list, np.ndarray)):
            uf = [0.0] * cfg.user_feature_dim

        def _feat(iid: int, label: float) -> None:
            ir = items.loc[iid]
            itf = ir["features"]
            if not isinstance(itf, (list, np.ndarray)):
                itf = [0.0] * cfg.item_feature_dim
            user_feat = torch.tensor([list(uf)], dtype=torch.float32)
            item_feat = torch.tensor([[list(itf)]], dtype=torch.float32)
            ret_score = torch.tensor([[0.8 if label > 0.5 else 0.2]], dtype=torch.float32)
            feat = build_rerank_features(user_feat, item_feat, ret_score).to(device)
            features_list.append(feat.reshape(-1))
            labels.append(label)

        _feat(pos_iid, 1.0)
        for _ in range(2):
            neg = int(rng.choice(all_item_ids))
            if neg != pos_iid:
                _feat(neg, 0.0)

    features = torch.stack(features_list)
    y = torch.tensor(labels, dtype=torch.float32, device=device)

    reranker_epochs = cfg.training.reranker_epochs
    with mlflow.start_run(run_name="reranker-training"):
        for epoch in range(reranker_epochs):
            optimizer.zero_grad()
            logits = model(features).squeeze(-1)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            mlflow.log_metric("reranker_loss", loss.item(), step=epoch)

    return model


def finetune_two_tower(
    cfg,
    data_dir: Path,
    device: torch.device,
    checkpoint: Path,
    epochs: int,
) -> TwoTowerModel:
    """Continue training from an existing checkpoint with a lower learning rate."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = TwoTowerModel(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    saved_lr = cfg.training.learning_rate
    saved_epochs = cfg.training.epochs
    cfg.training.learning_rate = cfg.training.finetune_learning_rate
    cfg.training.epochs = epochs
    print(f"Fine-tuning from {checkpoint} for {epochs} epochs @ lr={cfg.training.learning_rate}")
    model = train_two_tower(cfg, data_dir, device, model=model)
    cfg.training.learning_rate = saved_lr
    cfg.training.epochs = saved_epochs
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train two-stage recsys pipeline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Load artifacts/two_tower.pt and train more epochs at finetune_learning_rate",
    )
    parser.add_argument("--finetune-epochs", type=int, default=6, help="Epochs when using --finetune")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    config_path = root / args.config
    cfg = load_config(args.config, str(root))
    data_dir = root / cfg.paths.data_dir
    cfg = sync_config_from_data(cfg, data_dir)
    artifacts = root / "artifacts"
    artifacts.mkdir(exist_ok=True)
    device = torch.device(cfg.training.device)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)

    ckpt_path = artifacts / "two_tower.pt"
    if args.finetune and ckpt_path.exists():
        print("Fine-tuning two-tower model...")
        model = finetune_two_tower(cfg, data_dir, device, ckpt_path, args.finetune_epochs)
    else:
        print("Training two-tower model...")
        model = train_two_tower(cfg, data_dir, device)
    torch.save({"model_state": model.state_dict(), "config": model_config_dict(cfg)}, artifacts / "two_tower.pt")

    print("Building FAISS index...")
    embeddings, item_ids = build_item_embeddings(model, cfg, data_dir, device)
    build_faiss_index(cfg, embeddings, item_ids, artifacts, config_path)

    print("Training reranker...")
    reranker = train_reranker(cfg, data_dir, device)
    torch.save({"model_state": reranker.state_dict()}, artifacts / "reranker.pt")

    print("Training session fusion layer...")
    fusion = train_session_fusion(
        cfg, model, data_dir, device, epochs=cfg.training.fusion_epochs
    )
    torch.save(
        {"model_state": fusion.state_dict(), "embedding_dim": cfg.embedding_dim},
        artifacts / "session_fusion.pt",
    )
    print("Training complete. Artifacts saved to", artifacts)


if __name__ == "__main__":
    main()
