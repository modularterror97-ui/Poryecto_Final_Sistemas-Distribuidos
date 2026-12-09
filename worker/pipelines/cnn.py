import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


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


def _resize_images(imgs: np.ndarray, target_size: int) -> np.ndarray:
    if imgs.shape[0] == 0:
        return np.empty((0, 3, target_size, target_size), dtype=np.float32)

    resized_list = []
    for arr in imgs:
        if arr.shape[0] != target_size or arr.shape[1] != target_size:
            im = Image.fromarray(arr).resize((target_size, target_size), Image.Resampling.BILINEAR)
            arr_resized = np.asarray(im, dtype=np.float32)
        else:
            arr_resized = arr.astype(np.float32)
        arr_chw = np.transpose(arr_resized / 255.0, (2, 0, 1))
        resized_list.append(arr_chw)

    return np.stack(resized_list, axis=0).astype(np.float32)


def _predict_batches(model: nn.Module, x_np: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    if len(x_np) == 0:
        return np.empty((0,), dtype=np.int64)
    preds = []
    for i in range(0, len(x_np), batch_size):
        xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
        logits = model(xb)
        preds.append(torch.argmax(logits, dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


class SimpleCropCNN(nn.Module):
    def __init__(self, filters: int, num_blocks: int, num_classes: int):
        super().__init__()
        blocks: list[nn.Module] = []
        in_ch = 3
        curr_filters = int(filters)
        for _ in range(max(1, int(num_blocks))):
            blocks.append(nn.Conv2d(in_ch, curr_filters, kernel_size=3, padding=1))
            blocks.append(nn.ReLU())
            blocks.append(nn.MaxPool2d(kernel_size=2))
            in_ch = curr_filters
            curr_filters = min(curr_filters * 2, 256)

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * 4, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def run_cnn_pipeline(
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

    crops = np.load(data_dir / "recortes.npy")
    meta = pd.read_csv(data_dir / "recortes_meta.csv")

    filters = int(config.get("filters", 16))
    num_blocks = int(config.get("num_blocks", 2))
    lr = float(config.get("lr", 1e-3))
    epochs = int(config.get("epochs", 15))
    image_size = int(config.get("image_size", 64))
    batch_size = int(config.get("batch_size", 32))

    # Lee dinámicamente todas las clases presentes (ej. las 18 de nuScenes)
    classes = sorted(meta["label"].dropna().astype(str).unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    all_label_indices = list(range(len(classes)))

    valid_mask = meta["label"].isin(label_to_idx.keys())
    crops = crops[valid_mask.to_numpy()]
    meta = meta[valid_mask].reset_index(drop=True)
    y_all = meta["label"].map(label_to_idx).to_numpy(dtype=np.int64)
    splits = meta["split"].to_numpy()

    X_all = _resize_images(crops, image_size)
    del crops

    X_tr, y_tr = X_all[splits == "train"], y_all[splits == "train"]
    X_va, y_va = X_all[splits == "val"], y_all[splits == "val"]
    X_te, y_te = X_all[splits == "test"], y_all[splits == "test"]
    del X_all

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = SimpleCropCNN(filters=filters, num_blocks=num_blocks, num_classes=len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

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
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(bx)

        last_loss = running_loss / max(1, len(X_tr))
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
        eval_bs = max(batch_size, 128)
        val_pred = _predict_batches(model, X_va, eval_bs, device)
        test_pred = _predict_batches(model, X_te, eval_bs, device)

    metrics = {
        "job_id": job_id,
        "model_type": "cnn",
        "num_classes": len(classes),
        "classes": classes,
        "filters": filters,
        "num_blocks": num_blocks,
        "lr": lr,
        "epochs": epochs,
        "image_size": image_size,
        "seed": seed,
        "final_train_loss": round(last_loss, 6),
        "val_accuracy": float(accuracy_score(y_va, val_pred)) if len(y_va) > 0 else 0.0,
        "val_confusion_matrix": confusion_matrix(y_va, val_pred, labels=all_label_indices).tolist() if len(y_va) > 0 else [],
        "test_accuracy": float(accuracy_score(y_te, test_pred)) if len(y_te) > 0 else 0.0,
        "test_confusion_matrix": confusion_matrix(y_te, test_pred, labels=all_label_indices).tolist() if len(y_te) > 0 else [],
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