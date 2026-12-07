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


def plot_sample_crops():
    crops_path = DATA_DIR / "recortes.npy"
    meta_path = DATA_DIR / "recortes_meta.csv"
    if not crops_path.exists() or not meta_path.exists():
        print("[PLOTS] Saltando muestras de recortes: no existen en data/.")
        return

    crops = np.load(crops_path)
    meta = pd.read_csv(meta_path)
    classes = ["vehiculo", "peaton", "otros"]

    fig, axes = plt.subplots(3, 5, figsize=(11, 7))
    for row, cls in enumerate(classes):
        idxs = meta.index[meta["label"] == cls].to_numpy()
        for col in range(5):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(idxs):
                ax.imshow(crops[idxs[col]])
            if col == 0:
                ax.set_title(f"Clase: {cls}", loc="left", fontsize=11, fontweight="bold")

    plt.suptitle("Muestras de recortes extraídos de nuScenes (64x64)", fontsize=13)
    plt.tight_layout()
    out = PLOTS_DIR / "muestras_nuscenes.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[PLOTS] Guardado: {out}")


def load_all_job_metrics() -> list[dict]:
    by_id: dict[str, dict] = {}

    # 1. Desde artifacts/jobs/*/metrics.json (si corrieron workers locales)
    jobs_dir = ARTIFACTS_DIR / "jobs"
    if jobs_dir.exists():
        for f in sorted(jobs_dir.glob("*/metrics.json")):
            try:
                m = json.loads(f.read_text(encoding="utf-8"))
                if "job_id" in m:
                    by_id[m["job_id"]] = m
            except Exception:
                pass

    # 2. Desde coordinator_state.json (incluye lo que corrieron PCs externas)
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

    # 3. Desde artifacts/benchmarks/dist_*.json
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
    cm = np.array(best_cnn["test_confusion_matrix"])
    classes = ["vehiculo", "peaton", "otros"]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(
        f"Matriz de Confusión CNN (test_acc={best_cnn.get('test_accuracy', 0)*100:.1f}%)\n"
        f"job_id={best_cnn['job_id']}"
    )

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=12, fontweight="bold")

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

    labels, rmses, colors = [], [], []
    if lineals:
        best_lin = min(lineals, key=lambda j: j.get("test_rmse", 1e9))
        labels.append(f"Mejor Lineal\n({best_lin.get('variant')}, α={best_lin.get('alpha')})")
        rmses.append(best_lin["test_rmse"])
        colors.append("#3b82f6")
    if mlps:
        best_mlp = min(mlps, key=lambda j: j.get("test_rmse", 1e9))
        labels.append(f"Mejor MLP\n(capas={best_mlp.get('hidden_layers')}, lr={best_mlp.get('lr')})")
        rmses.append(best_mlp["test_rmse"])
        colors.append("#a855f7")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(labels, rmses, color=colors, width=0.5)
    ax.set_ylabel("Test RMSE (menor es mejor)")
    ax.set_title("Comparación de Error (RMSE en Test): Regresión Lineal vs MLP")
    offset = max(rmses) * 0.02 if rmses else 1
    for bar, val in zip(bars, rmses):
        ax.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:.2f}", ha="center", fontweight="bold")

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
    ax.set_title("Reducción de Tiempo de Entrenamiento (Conjunto de Referencia)")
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