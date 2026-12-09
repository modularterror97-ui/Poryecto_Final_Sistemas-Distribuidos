import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"


def _shorten_label(name: str) -> str:
    return (
        str(name)
        .replace("human.pedestrian.", "ped.")
        .replace("movable_object.", "mov.")
        .replace("static_object.", "stat.")
        .replace("vehicle.", "veh.")
    )


def plot_sample_crops():
    crops_path = DATA_DIR / "recortes.npy"
    meta_path = DATA_DIR / "recortes_meta.csv"
    if not crops_path.exists() or not meta_path.exists():
        print("[PLOTS] Saltando muestras de recortes: no existen en data/.")
        return

    crops = np.load(crops_path)
    meta = pd.read_csv(meta_path)
    classes = meta["label"].value_counts().head(6).index.tolist()

    fig, axes = plt.subplots(len(classes), 5, figsize=(11, max(5, len(classes) * 1.9)))
    if len(classes) == 1:
        axes = np.array([axes])
    for row, cls in enumerate(classes):
        idxs = meta.index[meta["label"] == cls].to_numpy()
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idxs):
                ax.imshow(crops[idxs[col]])
            if col == 0:
                ax.set_title(f"Clase: {_shorten_label(cls)}", loc="left", fontsize=10, fontweight="bold")

    total_cls = meta["label"].nunique()
    plt.suptitle(f"Muestras de recortes de nuScenes (64x64) — Top {len(classes)} de {total_cls} clases", fontsize=13)
    plt.tight_layout()
    out = PLOTS_DIR / "muestras_nuscenes.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOTS] Guardado: {out}")


def load_all_job_metrics() -> list[dict]:
    by_id: dict[str, dict] = {}
    jobs_dir = ARTIFACTS_DIR / "jobs"
    if jobs_dir.exists():
        for f in sorted(jobs_dir.glob("*/metrics.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
                if "job_id" in m:
                    by_id[m["job_id"]] = m
            except Exception:
                pass

    state_file = ARTIFACTS_DIR / "state" / "coordinator_state.json"
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            for jid, j in state.get("jobs", {}).items():
                if j.get("status") == "COMPLETED" and j.get("metrics_json"):
                    m = json.loads(j["metrics_json"])
                    by_id.setdefault(jid, m)
        except Exception:
            pass

    bench_dir = ARTIFACTS_DIR / "benchmarks"
    if bench_dir.exists():
        for f in sorted(bench_dir.glob("dist_*.json")):
            try:
                b = json.loads(f.read_text(encoding="utf-8"))
                for jid, m in b.get("jobs", {}).items():
                    if isinstance(m, dict) and m:
                        by_id.setdefault(jid, m)
            except Exception:
                pass

    return list(by_id.values())


def plot_confusion_matrices(jobs: list[dict]):
    cnns = [j for j in jobs if j.get("model_type") == "cnn" and j.get("test_confusion_matrix")]
    if not cnns:
        print("[PLOTS] Saltando matrices de confusión: aún no hay trabajos CNN terminados.")
        return

    best_cnn = max(cnns, key=lambda j: j.get("test_accuracy", 0.0))
    cm_val = np.array(best_cnn.get("val_confusion_matrix") or 0)
    cm_test = np.array(best_cnn["test_confusion_matrix"])
    cm = cm_val + cm_test if cm_val.shape == cm_test.shape else cm_test
    classes = best_cnn.get("classes") or ["vehiculo", "peaton", "otros"]
    short_labels = [_shorten_label(c) for c in classes]
    n = len(short_labels)

    fig, ax = plt.subplots(figsize=(max(6.5, n * 0.58), max(5.5, n * 0.50)))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45 if n > 4 else 0, ha="right" if n > 4 else "center", fontsize=8 if n > 6 else 10)
    ax.set_yticks(range(n))
    ax.set_yticklabels(short_labels, fontsize=8 if n > 6 else 10)

    # Cuadrícula sutil para distinguir cada una de las 18x18 celdas
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Predicción (Categoría del objeto)")
    ax.set_ylabel("Real (Categoría del objeto)")
    ax.set_title(
        f"Matriz de Confusión CNN — {n} clases (Exactitud en Test: {best_cnn.get('test_accuracy', 0)*100:.1f}%)\n"
        f"filtros={best_cnn.get('filters')}, {best_cnn.get('image_size')}px, job_id={best_cnn['job_id']}"
    )

    thresh = cm.max() / 2.0 if cm.size else 0
    font_sz = 7 if n > 10 else 11
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val == 0:
                ax.text(j, i, "0", ha="center", va="center", color="#94a3b8", fontsize=6.5)
            else:
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=font_sz, fontweight="bold")
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > thresh else "black", fontsize=font_sz, fontweight="bold")

    plt.tight_layout()
    out = PLOTS_DIR / "matriz_confusion_cnn.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOTS] Guardado: {out}")


def plot_linear_vs_mlp(jobs: list[dict]):
    lineals = [j for j in jobs if j.get("model_type") == "linear_regression"]
    mlps = [j for j in jobs if j.get("model_type") == "mlp"]
    if not lineals and not mlps:
        print("[PLOTS] Saltando comparación Lineal vs MLP: sin métricas.")
        return

    labels, rmses, r2s, colors = [], [], [], []
    target_var = "num_lidar_pts"
    if lineals:
        best_lin = min(lineals, key=lambda j: j.get("test_rmse", 1e9))
        target_var = best_lin.get("target", target_var)
        labels.append(f"Mejor Lineal\n({best_lin.get('variant')}, α={best_lin.get('alpha')})")
        rmses.append(best_lin["test_rmse"])
        r2s.append(best_lin.get("test_r2", 0.0))
        colors.append("#3b82f6")
    if mlps:
        best_mlp = min(mlps, key=lambda j: j.get("test_rmse", 1e9))
        target_var = best_mlp.get("target", target_var)
        labels.append(f"Mejor MLP\n(capas={best_mlp.get('hidden_layers')}, lr={best_mlp.get('lr')})")
        rmses.append(best_mlp["test_rmse"])
        r2s.append(best_mlp.get("test_r2", 0.0))
        colors.append("#a855f7")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(labels, rmses, color=colors, width=0.45)
    ax.set_ylabel(f"Error RMSE en Prueba sobre '{target_var}' (menor es mejor)")
    ax.set_title(f"Predicción de Puntos LiDAR ({target_var}): Regresión Lineal vs MLP")
    ax.set_ylim(0, max(rmses) * 1.25 if rmses else 100)
    offset = max(rmses) * 0.03 if rmses else 1
    for bar, val, r2 in zip(bars, rmses, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset,
                f"RMSE: {val:.2f}\n(R² = {r2:.3f})", ha="center", fontweight="bold")

    plt.tight_layout()
    out = PLOTS_DIR / "comparacion_lineal_vs_mlp.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOTS] Guardado: {out}")


def plot_speedup():
    base_file = ARTIFACTS_DIR / "baseline" / "baseline_summary.json"
    bench_dir = ARTIFACTS_DIR / "benchmarks"
    dist_files = sorted(bench_dir.glob("dist_*.json")) if bench_dir.exists() else []
    if not base_file.exists() and not dist_files:
        print("[PLOTS] Saltando reducción de tiempo: se generará cuando corras benchmark.py.")
        return

    labels, times, pcts = [], [], []
    t_base = None
    if base_file.exists():
        b = json.loads(base_file.read_text(encoding="utf-8"))
        t_base = b["t_base_sec"]
        labels.append("Sin distribuir\n(T_base)")
        times.append(t_base)
        pcts.append(0.0)

    by_label = {}
    for df in dist_files:
        d = json.loads(df.read_text(encoding="utf-8"))
        by_label.setdefault(d["nodes_label"], []).append(d["t_distribuido_sec"])

    for k in sorted(by_label.keys()):
        avg_t = float(np.mean(by_label[k]))
        labels.append(k)
        times.append(avg_t)
        pcts.append(((t_base - avg_t) / t_base * 100.0) if t_base else 0.0)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(labels, times, color=["#64748b"] + ["#22c55e"] * (len(labels) - 1))
    ax.set_ylabel("Tiempo total (segundos)")
    ax.set_title("Reducción de Tiempo de Entrenamiento (Conjunto de Referencia: 34 trabajos)")
    ax.set_ylim(0, max(times) * 1.18 if times else 100)
    for bar, t, pct in zip(bars, times, pcts):
        txt = f"{t:.1f}s" if pct == 0 else f"{t:.1f}s\n(-{pct:.1f}%)"
        ax.text(bar.get_x() + bar.get_width() / 2, t + max(times) * 0.02, txt, ha="center", fontweight="bold")

    plt.tight_layout()
    out = PLOTS_DIR / "reduccion_tiempo.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOTS] Guardado: {out}")


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_sample_crops()
    jobs = load_all_job_metrics()
    print(f"[PLOTS] Trabajos con métricas encontrados: {len(jobs)}")
    plot_confusion_matrices(jobs)
    plot_linear_vs_mlp(jobs)
    plot_speedup()
    print(f"\n[PLOTS] Todas las gráficas disponibles en: {PLOTS_DIR}")


if __name__ == "__main__":
    main()