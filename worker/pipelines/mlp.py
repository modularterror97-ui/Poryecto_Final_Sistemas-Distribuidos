import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

NUMERIC_COLS = ["distance", "width", "length", "height", "visibility"]
CATEGORICAL_COLS = ["category_group"]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_torch(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class TabularMLP(nn.Module):
    def __init__(self, in_features: int, hidden_layers: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_layers:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.ReLU())
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _build_feature_matrices(train_df, val_df, test_df, normalize: bool):
    def prep_df(df_part):
        out = df_part[NUMERIC_COLS].copy()
        for col in NUMERIC_COLS:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(out[col].median())
        cats = pd.get_dummies(df_part[CATEGORICAL_COLS].fillna("unknown"), dtype=np.float32)
        return out.to_numpy(dtype=np.float32), cats

    X_num_tr, cat_tr = prep_df(train_df)
    X_num_va, cat_va = prep_df(val_df)
    X_num_te, cat_te = prep_df(test_df)

    all_cats = sorted(set(cat_tr.columns) | set(cat_va.columns) | set(cat_te.columns))
    cat_tr = cat_tr.reindex(columns=all_cats, fill_value=0.0).to_numpy(dtype=np.float32)
    cat_va = cat_va.reindex(columns=all_cats, fill_value=0.0).to_numpy(dtype=np.float32)
    cat_te = cat_te.reindex(columns=all_cats, fill_value=0.0).to_numpy(dtype=np.float32)

    if normalize:
        scaler = StandardScaler()
        X_num_tr = scaler.fit_transform(X_num_tr).astype(np.float32)
        X_num_va = scaler.transform(X_num_va).astype(np.float32)
        X_num_te = scaler.transform(X_num_te).astype(np.float32)

    X_tr = np.hstack([X_num_tr, cat_tr])
    X_va = np.hstack([X_num_va, cat_va])
    X_te = np.hstack([X_num_te, cat_te])
    return X_tr, X_va, X_te


def run_mlp_pipeline(
    job_id: str,
    data_dir: Path,
    artifacts_dir: Path,
    seed: int,
    config: dict,
    progress_callback=None,
) -> dict:
    t0 = time.perf_counter()
    _set_seed(seed)
    device = torch.device("cpu")

    df = pd.read_csv(data_dir / "objetos.csv")
    target = config.get("target", "num_lidar_pts")
    hidden_layers = config.get("hidden_layers", [64, 32])
    lr = float(config.get("lr", 1e-3))
    epochs = int(config.get("epochs", 20))
    batch_size = int(config.get("batch_size", 64))
    normalize = bool(config.get("normalize", True))

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    X_tr, X_va, X_te = _build_feature_matrices(train_df, val_df, test_df, normalize)
    y_tr = train_df[target].to_numpy(dtype=np.float32)
    y_va = val_df[target].to_numpy(dtype=np.float32)
    y_te = test_df[target].to_numpy(dtype=np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = TabularMLP(in_features=X_tr.shape[1], hidden_layers=hidden_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    job_dir = artifacts_dir / "jobs" / job_id
    ckpt_path = job_dir / "checkpoint.pt"
    start_epoch = 0

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1

    last_loss = 0.0
    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)

        last_loss = running_loss / max(1, len(train_df))
        _atomic_write_torch(
            ckpt_path,
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": last_loss,
            },
        )
        if progress_callback:
            progress_callback(job_id, epoch + 1, epochs, last_loss)

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.from_numpy(X_va).to(device)).cpu().numpy()
        test_pred = model(torch.from_numpy(X_te).to(device)).cpu().numpy()

    metrics = {
        "job_id": job_id,
        "model_type": "mlp",
        "target": target,
        "hidden_layers": hidden_layers,
        "lr": lr,
        "epochs": epochs,
        "seed": seed,
        "final_train_mse": round(last_loss, 6),
        "val_rmse": float(root_mean_squared_error(y_va, val_pred)),
        "val_r2": float(r2_score(y_va, val_pred)),
        "test_rmse": float(root_mean_squared_error(y_te, test_pred)),
        "test_r2": float(r2_score(y_te, test_pred)),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }

    model_path = job_dir / "model.pt"
    metrics_path = job_dir / "metrics.json"
    _atomic_write_torch(model_path, {"model_state": model.state_dict(), "metrics": metrics})
    _atomic_write_json(metrics_path, metrics)

    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
    }