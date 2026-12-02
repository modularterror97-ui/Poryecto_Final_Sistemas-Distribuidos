import json
import os
import random
import resource
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import training_pb2
import training_pb2_grpc
from pipelines.lineal import run_linear_pipeline
from pipelines.mlp import run_mlp_pipeline
from pipelines.cnn import run_cnn_pipeline

WORKER_ID = os.getenv("WORKER_ID", "worker-local-1")
COORDINATOR_ADDR = os.getenv("COORDINATOR_ADDR", "127.0.0.1:50051")
DATA_DIR = Path(os.getenv("DATA_DIR", "/app/data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "/app/artifacts"))
HEARTBEAT_INTERVAL_SEC = float(os.getenv("HEARTBEAT_INTERVAL_SEC", "5.0"))

# Bulkhead: máximo de trabajos simultáneos por tipo de modelo en este nodo
MAX_CONCURRENT = {
    training_pb2.LINEAR_REGRESSION: int(os.getenv("MAX_CONCURRENT_LINEAR", "3")),
    training_pb2.MLP: int(os.getenv("MAX_CONCURRENT_MLP", "1")),
    training_pb2.CNN: int(os.getenv("MAX_CONCURRENT_CNN", "1")),
}
MODEL_NAMES = {
    training_pb2.LINEAR_REGRESSION: "lineal",
    training_pb2.MLP: "mlp",
    training_pb2.CNN: "cnn",
}
# Archivos que deben existir antes de declararse "ready"
REQUIRED_DATA_FILES = ["objetos.csv", "recortes.npy", "recortes_meta.csv"]
READY_POLL_SEC = 2.0

TRANSIENT_PREFIX = "[TRANSIENT]"  # debe coincidir con el coordinador


def call_with_backoff(fn, max_retries: int = 5, base_delay: float = 0.5):
    for attempt in range(max_retries):
        try:
            return fn()
        except grpc.RpcError as exc:
            if attempt == max_retries - 1:
                raise
            sleep_time = base_delay * (2 ** attempt) + random.uniform(0.0, 0.25)
            print(
                f"[WORKER {WORKER_ID}] Error gRPC ({exc.code()}), reintentando en {sleep_time:.2f}s...",
                flush=True,
            )
            time.sleep(sleep_time)


def is_transient_error(exc: BaseException) -> bool:
    """Causas pasajeras que vale la pena reintentar (en este u otro nodo)."""
    if isinstance(exc, (MemoryError, TimeoutError, ConnectionError, BlockingIOError, InterruptedError)):
        return True
    if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError):
        return True
    msg = str(exc).lower()
    return any(t in msg for t in ("out of memory", "temporarily unavailable", "resource", "unavailable"))


def execute_pipeline(job_id: str, model_type: int, seed: int, config_obj: dict) -> dict:
    if model_type == training_pb2.LINEAR_REGRESSION:
        return run_linear_pipeline(job_id, DATA_DIR, ARTIFACTS_DIR, seed, config_obj)
    if model_type == training_pb2.MLP:
        return run_mlp_pipeline(job_id, DATA_DIR, ARTIFACTS_DIR, seed, config_obj)
    if model_type == training_pb2.CNN:
        return run_cnn_pipeline(job_id, DATA_DIR, ARTIFACTS_DIR, seed, config_obj)
    raise ValueError(f"Tipo de modelo no soportado en worker: {model_type}")


def data_is_ready() -> bool:
    return DATA_DIR.is_dir() and all((DATA_DIR / name).is_file() for name in REQUIRED_DATA_FILES)


def readiness_loop(ready_event: threading.Event, stop_event: threading.Event):
    """ready=False mientras arranca o no estén los datos; True cuando todo está listo."""
    while not stop_event.is_set():
        ok = data_is_ready()
        if ok and not ready_event.is_set():
            ready_event.set()
            print(f"[WORKER {WORKER_ID}] Datos verificados en {DATA_DIR}. Nodo READY.", flush=True)
        elif not ok and ready_event.is_set():
            ready_event.clear()
            print(f"[WORKER {WORKER_ID}] Datos no disponibles. Nodo NO READY.", flush=True)
        elif not ok:
            print(f"[WORKER {WORKER_ID}] Esperando datos en {DATA_DIR} ({REQUIRED_DATA_FILES})...", flush=True)
        stop_event.wait(READY_POLL_SEC)


def heartbeat_loop(stub, active_jobs: set, lock: threading.Lock, ready_event: threading.Event,
                   stop_event: threading.Event):
    while not stop_event.is_set():
        with lock:
            active_list = list(active_jobs)
        try:
            load1 = os.getloadavg()[0]
        except OSError:
            load1 = 0.0
        mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB -> MB en Linux
        try:
            stub.SendHeartbeat(
                training_pb2.HeartbeatRequest(
                    worker_id=WORKER_ID,
                    ready=ready_event.is_set(),
                    active_job_ids=active_list,
                    cpu_load=load1,
                    memory_used_mb=mem_mb,
                ),
                timeout=3.0,
            )
        except grpc.RpcError:
            pass
        stop_event.wait(HEARTBEAT_INTERVAL_SEC)


def run_job(stub, sem: threading.Semaphore, resp, active_jobs: set, lock: threading.Lock):
    """Ejecuta un trabajo en un hilo del pool y reporta el resultado. Libera el slot del Bulkhead al final."""
    job_id = resp.job_id
    try:
        print(
            f"[WORKER {WORKER_ID}] Ejecutando job {job_id} "
            f"(modelo={MODEL_NAMES.get(resp.model_type, resp.model_type)}, intento={resp.attempt})...",
            flush=True,
        )
        try:
            cfg_obj = json.loads(resp.config_json) if resp.config_json else {}
            out = execute_pipeline(job_id, resp.model_type, resp.seed, cfg_obj)
            metrics_payload = out.get("metrics", out)
            model_path = out.get("model_path", "")
            request = training_pb2.ReportResultRequest(
                job_id=job_id,
                worker_id=WORKER_ID,
                attempt=resp.attempt,
                success=True,
                metrics_json=json.dumps(metrics_payload),
                model_artifact_path=model_path,
                error_message="",
            )
        except Exception as exc:  # noqa: BLE001
            prefix = f"{TRANSIENT_PREFIX} " if is_transient_error(exc) else ""
            print(f"[WORKER {WORKER_ID}] Error en job {job_id}: {exc}", flush=True)
            request = training_pb2.ReportResultRequest(
                job_id=job_id,
                worker_id=WORKER_ID,
                attempt=resp.attempt,
                success=False,
                metrics_json="",
                model_artifact_path="",
                error_message=f"{prefix}{type(exc).__name__}: {exc}",
            )

        try:
            ack = call_with_backoff(lambda: stub.ReportResult(request, timeout=5.0))
            print(
                f"[WORKER {WORKER_ID}] Job {job_id} reportado: accepted={ack.accepted} ({ack.reason})",
                flush=True,
            )
        except grpc.RpcError as exc:
            # Coordinador inalcanzable: el heartbeat/timeout del coordinador reasignará el trabajo
            print(f"[WORKER {WORKER_ID}] No se pudo reportar job {job_id}: {exc.code()}", flush=True)
    finally:
        with lock:
            active_jobs.discard(job_id)
        sem.release()


def main():
    channel = grpc.insecure_channel(COORDINATOR_ADDR)
    stub = training_pb2_grpc.TrainingCoordinatorStub(channel)

    active_jobs: set = set()
    lock = threading.Lock()
    stop_event = threading.Event()
    ready_event = threading.Event()  # empieza en False: no ready mientras arranca / carga datos

    threading.Thread(target=readiness_loop, args=(ready_event, stop_event), daemon=True).start()
    threading.Thread(
        target=heartbeat_loop, args=(stub, active_jobs, lock, ready_event, stop_event), daemon=True
    ).start()

    # Bulkhead: un semáforo por modelo y un pool dimensionado a la suma de los límites
    semaphores = {m: threading.Semaphore(n) for m, n in MAX_CONCURRENT.items()}
    executor = ThreadPoolExecutor(max_workers=sum(MAX_CONCURRENT.values()), thread_name_prefix="job")

    print(
        f"[WORKER {WORKER_ID}] Conectado a {COORDINATOR_ADDR} | DATA_DIR={DATA_DIR} | "
        f"ARTIFACTS_DIR={ARTIFACTS_DIR} | bulkhead="
        f"{ {MODEL_NAMES[m]: n for m, n in MAX_CONCURRENT.items()} }",
        flush=True,
    )

    try:
        while True:
            if not ready_event.is_set():
                time.sleep(1.0)
                continue

            pulled_any = False
            for model_type, sem in semaphores.items():
                if not sem.acquire(blocking=False):
                    continue  # compartimento lleno para este modelo
                try:
                    resp = call_with_backoff(
                        lambda mt=model_type: stub.PullJob(
                            training_pb2.PullJobRequest(worker_id=WORKER_ID, supported_model=mt),
                            timeout=5.0,
                        )
                    )
                except grpc.RpcError as exc:
                    sem.release()
                    print(f"[WORKER {WORKER_ID}] Coordinador inalcanzable ({exc.code()}). Esperando...", flush=True)
                    time.sleep(3.0)
                    break
                if not resp.has_job:
                    sem.release()
                    continue
                pulled_any = True
                with lock:
                    active_jobs.add(resp.job_id)
                executor.submit(run_job, stub, sem, resp, active_jobs, lock)

            if not pulled_any:
                time.sleep(1.5)
    except KeyboardInterrupt:
        stop_event.set()
        executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
