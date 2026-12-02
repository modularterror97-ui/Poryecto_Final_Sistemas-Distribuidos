import argparse
import json
import sys
import time
from pathlib import Path

import grpc

ROOT_DIR = Path(__file__).resolve().parents[1]
for sub in ("coordinator", "worker"):
    p = ROOT_DIR / sub
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import training_pb2
import training_pb2_grpc


def build_reference_suite(cnn_epochs: int = 25) -> list[dict]:
    """
    Construye exactamente los 34 trabajos del conjunto de referencia:
    - 8 de Regresión Lineal (Ridge y Lasso con alpha in [0.01, 0.1, 1, 10])
    - 18 de MLP (3 hidden_layers x 3 lr x 2 epochs)
    - 8 de CNN (2 filters x 2 lr x 2 image_size)
    """
    jobs = []

    # 1. Regresión lineal (8 trabajos)
    for model_variant in ["ridge", "lasso"]:
        for alpha in [0.01, 0.1, 1.0, 10.0]:
            jobs.append({
                "model_type": training_pb2.LINEAR_REGRESSION,
                "model_name": "linear_regression",
                "config": {
                    "model": model_variant,
                    "alpha": alpha,
                    "normalize": True,
                    "target": "num_lidar_pts",
                },
            })

    # 2. MLP (18 trabajos)
    for hidden_layers in [[32], [64, 32], [128, 64]]:
        for lr in [1e-2, 1e-3, 5e-4]:
            for epochs in [15, 30]:
                jobs.append({
                    "model_type": training_pb2.MLP,
                    "model_name": "mlp",
                    "config": {
                        "hidden_layers": hidden_layers,
                        "lr": lr,
                        "epochs": epochs,
                        "batch_size": 64,
                        "normalize": True,
                        "target": "num_lidar_pts",
                    },
                })

    # 3. CNN (8 trabajos) -> ajustar cnn_epochs para que cada CNN dure >= ~60s en CPU
    for filters in [16, 32]:
        for lr in [1e-3, 5e-4]:
            for image_size in [32, 64]:
                jobs.append({
                    "model_type": training_pb2.CNN,
                    "model_name": "cnn",
                    "config": {
                        "filters": filters,
                        "num_blocks": 2,
                        "lr": lr,
                        "epochs": cnn_epochs,
                        "image_size": image_size,
                        "batch_size": 32,
                    },
                })

    return jobs


def run_baseline(data_dir: Path, artifacts_dir: Path, seed: int, cnn_epochs: int) -> dict:
    """Ejecuta los 34 trabajos localmente sin el sistema distribuido para obtener T_base."""
    from pipelines.lineal import run_linear_pipeline
    from pipelines.mlp import run_mlp_pipeline
    from pipelines.cnn import run_cnn_pipeline

    suite = build_reference_suite(cnn_epochs=cnn_epochs)
    base_dir = artifacts_dir / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)

    results = []
    t_start = time.perf_counter()

    for idx, item in enumerate(suite, start=1):
        job_id = f"base_{idx:02d}_{item['model_name']}"
        cfg = item["config"]
        print(f"[BASELINE {idx}/{len(suite)}] Ejecutando {job_id} -> {cfg}", flush=True)

        if item["model_type"] == training_pb2.LINEAR_REGRESSION:
            out = run_linear_pipeline(job_id, data_dir, base_dir, seed, cfg)
        elif item["model_type"] == training_pb2.MLP:
            out = run_mlp_pipeline(job_id, data_dir, base_dir, seed, cfg)
        else:
            out = run_cnn_pipeline(job_id, data_dir, base_dir, seed, cfg)

        results.append(out["metrics"])

    total_sec = round(time.perf_counter() - t_start, 4)
    summary = {
        "mode": "baseline",
        "total_jobs": len(suite),
        "seed": seed,
        "cnn_epochs": cnn_epochs,
        "t_base_sec": total_sec,
        "jobs": results,
    }
    out_file = base_dir / "baseline_summary.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[BASELINE] Completado en T_base = {total_sec:.2f} s -> {out_file}")
    return summary


def run_distributed(
    coordinator_addr: str,
    dataset_version: str,
    seed: int,
    cnn_epochs: int,
    artifacts_dir: Path,
    nodes_label: str,
) -> dict:
    """Envía el conjunto de referencia vía gRPC y mide T_distribuido."""
    channel = grpc.insecure_channel(coordinator_addr)
    stub = training_pb2_grpc.TrainingCoordinatorStub(channel)

    suite = build_reference_suite(cnn_epochs=cnn_epochs)
    submitted_ids = []

    t_start = time.perf_counter()
    for item in suite:
        resp = stub.SubmitTraining(
            training_pb2.TrainRequest(
                model_type=item["model_type"],
                dataset_version=dataset_version,
                seed=seed,
                config_json=json.dumps(item["config"]),
                grid_search=False,
            ),
            timeout=10.0,
        )
        submitted_ids.extend(resp.job_ids)

    print(f"[DISTRIBUTED ({nodes_label})] {len(submitted_ids)} trabajos enviados. Esperando resultados...", flush=True)

    completed_metrics = {}
    failed_jobs = {}

    while len(completed_metrics) + len(failed_jobs) < len(submitted_ids):
        for jid in submitted_ids:
            if jid in completed_metrics or jid in failed_jobs:
                continue
            st = stub.GetJobStatus(training_pb2.JobStatusRequest(job_id=jid), timeout=5.0)
            if st.status == training_pb2.COMPLETED:
                completed_metrics[jid] = json.loads(st.metrics_json) if st.metrics_json else {}
            elif st.status == training_pb2.FAILED:
                failed_jobs[jid] = st.error_message

        done = len(completed_metrics) + len(failed_jobs)
        elapsed = time.perf_counter() - t_start
        print(f"  Progreso: {done}/{len(submitted_ids)} | Transcurrido: {elapsed:.1f}s", flush=True)
        if done < len(submitted_ids):
            time.sleep(2.0)

    total_sec = round(time.perf_counter() - t_start, 4)
    summary = {
        "mode": "distributed",
        "nodes_label": nodes_label,
        "total_jobs": len(submitted_ids),
        "completed": len(completed_metrics),
        "failed": len(failed_jobs),
        "seed": seed,
        "cnn_epochs": cnn_epochs,
        "t_distribuido_sec": total_sec,
        "jobs": completed_metrics,
        "errors": failed_jobs,
    }
    out_dir = artifacts_dir / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"dist_{nodes_label}_{int(time.time())}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DISTRIBUTED ({nodes_label})] Completado en T_distribuido = {total_sec:.2f} s -> {out_file}")
    return summary


def run_idempotency_and_validation_test(coordinator_addr: str, dataset_version: str, seed: int) -> None:
    """Prueba envío repetido (idempotencia) y rechazo de modelo inválido (INVALID_ARGUMENT)."""
    channel = grpc.insecure_channel(coordinator_addr)
    stub = training_pb2_grpc.TrainingCoordinatorStub(channel)

    print("\n--- Prueba 1: Validación de modelo no soportado ---")
    try:
        stub.SubmitTraining(
            training_pb2.TrainRequest(
                model_type=training_pb2.MODEL_TYPE_UNSPECIFIED,
                dataset_version=dataset_version,
                seed=seed,
                config_json="{}",
            ),
            timeout=5.0,
        )
        print("ERROR: El coordinador aceptó un modelo inválido.")
    except grpc.RpcError as exc:
        print(f"OK: Rechazado con código {exc.code().name} -> {exc.details()}")

    print("\n--- Prueba 2: Idempotencia ante envío repetido ---")
    req = training_pb2.TrainRequest(
        model_type=training_pb2.LINEAR_REGRESSION,
        dataset_version=dataset_version,
        seed=seed,
        config_json=json.dumps({"model": "ridge", "alpha": 1.0, "normalize": True}),
        grid_search=False,
    )
    r1 = stub.SubmitTraining(req, timeout=5.0)
    r2 = stub.SubmitTraining(req, timeout=5.0)
    print(f"Envío 1 job_ids: {r1.job_ids}")
    print(f"Envío 2 job_ids: {r2.job_ids}")
    assert r1.job_ids == r2.job_ids, "Los job_id deberían ser idénticos"
    print("OK: Idempotencia verificada (mismo job_id sin duplicar trabajo).")


def main():
    parser = argparse.ArgumentParser(description="Benchmark y pruebas gRPC para el servidor distribuido")
    parser.add_argument("--mode", choices=["baseline", "distributed", "test-idempotency"], required=True)
    parser.add_argument("--coordinator", type=str, default="127.0.0.1:50051")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--artifacts-dir", type=str, default="./artifacts")
    parser.add_argument("--dataset-version", type=str, default="v1.0-mini-seed42-crop64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-epochs", type=int, default=25, help="Ajustar para que cada CNN dure >= ~60s")
    parser.add_argument("--nodes-label", type=str, default="4nodos", help="Etiqueta: 1nodo, 2nodos, 4nodos")
    args = parser.parse_args()

    if args.mode == "baseline":
        run_baseline(Path(args.data_dir), Path(args.artifacts_dir), args.seed, args.cnn_epochs)
    elif args.mode == "distributed":
        run_distributed(
            args.coordinator,
            args.dataset_version,
            args.seed,
            args.cnn_epochs,
            Path(args.artifacts_dir),
            args.nodes_label,
        )
    elif args.mode == "test-idempotency":
        run_idempotency_and_validation_test(args.coordinator, args.dataset_version, args.seed)


if __name__ == "__main__":
    main()