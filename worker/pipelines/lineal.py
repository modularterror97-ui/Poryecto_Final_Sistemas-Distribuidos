import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = ["distance", "width", "length", "height", "visibility"]
CATEGORICAL_COLS = ["category_group"]


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_pickle(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def run_linear_pipeline(
    job_id: str,
    data_dir: Path,
    artifacts_dir: Path,
    seed: int,
    config: dict,
) -> dict:
    t0 = time.perf_counter()
    df = pd.read_csv(data_dir / "objetos.csv")

    target = config.get("target", "num_lidar_pts")
    model_variant = config.get("model", "ridge").lower()  # "ridge" o "lasso"
    alpha = float(config.get("alpha", 1.0))
    normalize = bool(config.get("normalize", True))

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    features = NUMERIC_COLS + CATEGORICAL_COLS
    X_train, y_train = train_df[features], train_df[target].astype(float)
    X_val, y_val = val_df[features], val_df[target].astype(float)
    X_test, y_test = test_df[features], test_df[target].astype(float)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if normalize:
        num_steps.append(("scaler", StandardScaler()))

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )

    if model_variant == "lasso":
        regressor = Lasso(alpha=alpha, random_state=seed, max_iter=10000)
    else:
        regressor = Ridge(alpha=alpha, random_state=seed)

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", regressor),
    ])
    pipe.fit(X_train, y_train)

    val_pred = pipe.predict(X_val)
    test_pred = pipe.predict(X_test)

    metrics = {
        "job_id": job_id,
        "model_type": "linear_regression",
        "variant": model_variant,
        "target": target,
        "alpha": alpha,
        "normalize": normalize,
        "seed": seed,
        "val_rmse": float(root_mean_squared_error(y_val, val_pred)),
        "val_r2": float(r2_score(y_val, val_pred)),
        "test_rmse": float(root_mean_squared_error(y_test, test_pred)),
        "test_r2": float(r2_score(y_test, test_pred)),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }

    job_dir = artifacts_dir / "jobs" / job_id
    model_path = job_dir / "model.pkl"
    metrics_path = job_dir / "metrics.json"

    _atomic_write_pickle(model_path, pipe)
    _atomic_write_json(metrics_path, metrics)

    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
    }