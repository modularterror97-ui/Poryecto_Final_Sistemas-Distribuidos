import hashlib
import json
import os
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import training_pb2
import training_pb2_grpc

HOST = os.getenv("COORDINATOR_HOST", "0.0.0.0")
PORT = int(os.getenv("COORDINATOR_PORT", "50051"))
STATE_DIR = Path(os.getenv("STATE_DIR", "/app/artifacts/state"))
HEARTBEAT_TIMEOUT_SEC = float(os.getenv("HEARTBEAT_TIMEOUT_SEC", "15.0"))
MONITOR_INTERVAL_SEC = float(os.getenv("MONITOR_INTERVAL_SEC", "3.0"))
MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", "3"))

JOB_TIMEOUT_SEC = {
    "linear_regression": float(os.getenv("JOB_TIMEOUT_LINEAR_SEC", "60")),
    "mlp": float(os.getenv("JOB_TIMEOUT_MLP_SEC", "300")),
    "cnn": float(os.getenv("JOB_TIMEOUT_CNN_SEC", "900")),
}

TRANSIENT_PREFIX = "[TRANSIENT]"
QUEUED_STATES = ("PENDING", "REASSIGNED")

VALID_MODELS = {
    training_pb2.LINEAR_REGRESSION: "linear_regression",
    training_pb2.MLP: "mlp",
    training_pb2.CNN: "cnn",
}

STATUS_MAP = {
    "PENDING": training_pb2.PENDING,
    "RUNNING": training_pb2.RUNNING,
    "COMPLETED": training_pb2.COMPLETED,
    "FAILED": training_pb2.FAILED,
    "REASSIGNED": training_pb2.REASSIGNED,
}


def canonical_job_id(model_type: int, dataset_version: str, seed: int, config_obj: dict) -> str:
    payload = {
        "model_type": VALID_MODELS[model_type],
        "dataset_version": dataset_version,
        "seed": seed,
        "config": config_obj,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def expand_grid_configs(config_obj: dict, grid_search: bool) -> list[dict]:
    if not grid_search:
        return [config_obj]
    grid = config_obj.get("grid", {})
    if not grid:
        return [config_obj]

    keys = list(grid.keys())
    values_lists = [grid[k] for k in keys]
    combinations = [{}]
    for k, vals in zip(keys, values_lists):
        next_combos = []
        for base in combinations:
            for v in vals:
                item = dict(base)
                item[k] = v
                next_combos.append(item)
        combinations = next_combos
    return combinations


class CoordinatorService(training_pb2_grpc.TrainingCoordinatorServicer):
    def __init__(self):
        self.lock = threading.Lock()
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.state_file = STATE_DIR / "coordinator_state.json"

        self.jobs: dict[str, dict] = {}
        self.pending_queue: list[str] = []
        self.workers: dict[str, dict] = {}

        self._load_state()
        self._monitor_thread = threading.Thread(target=self._monitor_workers_loop, daemon=True)
        self._monitor_thread.start()

    def _load_state(self):
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.jobs = data.get("jobs", {})
            self.pending_queue = data.get("pending_queue", [])
            for job_id, job in self.jobs.items():
                job.setdefault("current_epoch", 0)
                job.setdefault("total_epochs", 0)
                job.setdefault("current_loss", 0.0)
                job.setdefault("loss_history", [])
                job.setdefault("reassigned_count", 0)
                job.setdefault("created_at", 0.0)
                job.setdefault("finished_at", 0.0)
                if job.get("status") == "RUNNING":
                    job["status"] = "PENDING"
                    job["worker_id"] = ""
                    job["started_at"] = 0.0
                    if job_id not in self.pending_queue:
                        self.pending_queue.insert(0, job_id)
            self._save_state_unlocked()
        except Exception as exc:
            print(f"[COORDINATOR] Error cargando estado previo: {exc}", flush=True)

    def _save_state_unlocked(self):
        snapshot = {
            "jobs": self.jobs,
            "pending_queue": self.pending_queue,
        }
        tmp_file = self.state_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_file, self.state_file)

    def _requeue_or_fail_unlocked(self, job_id: str, reason: str, front: bool = True) -> None:
        job = self.jobs[job_id]
        job["worker_id"] = ""
        job["started_at"] = 0.0
        if job["attempt"] >= MAX_ATTEMPTS:
            job["status"] = "FAILED"
            job["finished_at"] = time.time()
            job["error_message"] = f"Intentos agotados ({job['attempt']}/{MAX_ATTEMPTS}). Último motivo: {reason}"
            if job_id in self.pending_queue:
                self.pending_queue.remove(job_id)
            print(f"[COORDINATOR] Job {job_id} FAILED definitivo: {reason}", flush=True)
            return
        job["status"] = "REASSIGNED"
        job["reassigned_count"] = job.get("reassigned_count", 0) + 1
        job["error_message"] = reason
        if job_id not in self.pending_queue:
            if front:
                self.pending_queue.insert(0, job_id)
            else:
                self.pending_queue.append(job_id)
        print(
            f"[COORDINATOR] Reencolando job {job_id} (REASSIGNED, intento {job['attempt']}/{MAX_ATTEMPTS}): {reason}",
            flush=True,
        )

    def _monitor_workers_loop(self):
        while True:
            time.sleep(MONITOR_INTERVAL_SEC)
            now = time.time()
            with self.lock:
                changed = False

                for worker_id, info in self.workers.items():
                    if info.get("alive") and (now - info.get("last_seen", now)) > HEARTBEAT_TIMEOUT_SEC:
                        info["alive"] = False
                        print(f"[COORDINATOR] Worker caído detectado: {worker_id}", flush=True)
                        for job_id, job in self.jobs.items():
                            if job.get("status") == "RUNNING" and job.get("worker_id") == worker_id:
                                self._requeue_or_fail_unlocked(job_id, f"caída del nodo {worker_id}")
                                changed = True

                for job_id, job in self.jobs.items():
                    if job.get("status") != "RUNNING":
                        continue
                    started = job.get("started_at", 0.0)
                    limit = JOB_TIMEOUT_SEC.get(VALID_MODELS.get(job["model_type"], ""), 900.0)
                    if started and (now - started) > limit:
                        slow_worker = job.get("worker_id", "")
                        self._requeue_or_fail_unlocked(
                            job_id, f"timeout de {limit:.0f}s excedido en {slow_worker}"
                        )
                        changed = True

                if changed:
                    self._save_state_unlocked()

    def SubmitTraining(self, request, context):
        if request.model_type not in VALID_MODELS:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"Modelo no soportado ({request.model_type}). Solo se aceptan LINEAR_REGRESSION, MLP y CNN.",
            )

        try:
            base_cfg = json.loads(request.config_json) if request.config_json else {}
        except json.JSONDecodeError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"config_json inválido: {exc}")

        configs = expand_grid_configs(base_cfg, request.grid_search)
        dataset_version = request.dataset_version or "nuscenes-mini-v1"
        seed = request.seed if request.seed != 0 else 42

        created_or_existing_ids = []
        now = time.time()
        with self.lock:
            for cfg in configs:
                job_id = canonical_job_id(request.model_type, dataset_version, seed, cfg)
                created_or_existing_ids.append(job_id)

                if job_id in self.jobs:
                    continue

                self.jobs[job_id] = {
                    "job_id": job_id,
                    "model_type": request.model_type,
                    "dataset_version": dataset_version,
                    "seed": seed,
                    "config": cfg,
                    "status": "PENDING",
                    "attempt": 0,
                    "worker_id": "",
                    "metrics_json": "",
                    "model_artifact_path": "",
                    "error_message": "",
                    "started_at": 0.0,
                    "created_at": now,
                    "finished_at": 0.0,
                    "current_epoch": 0,
                    "total_epochs": int(cfg.get("epochs", 0)) if isinstance(cfg, dict) else 0,
                    "current_loss": 0.0,
                    "loss_history": [],
                    "reassigned_count": 0,
                }
                self.pending_queue.append(job_id)

            self._save_state_unlocked()

        return training_pb2.SubmitResponse(
            job_ids=created_or_existing_ids,
            message=f"{len(created_or_existing_ids)} trabajo(s) registrados/verificados.",
        )

    def GetJobStatus(self, request, context):
        with self.lock:
            job = self.jobs.get(request.job_id)
            if not job:
                context.abort(grpc.StatusCode.NOT_FOUND, f"job_id {request.job_id} no encontrado.")

            return training_pb2.JobStatusResponse(
                job_id=job["job_id"],
                model_type=job["model_type"],
                status=STATUS_MAP.get(job["status"], training_pb2.JOB_STATUS_UNSPECIFIED),
                attempt=job["attempt"],
                worker_id=job["worker_id"],
                metrics_json=job["metrics_json"],
                model_artifact_path=job["model_artifact_path"],
                error_message=job["error_message"],
            )

    def SendHeartbeat(self, request, context):
        with self.lock:
            self.workers[request.worker_id] = {
                "worker_id": request.worker_id,
                "ready": request.ready,
                "alive": True,
                "last_seen": time.time(),
                "active_job_ids": list(request.active_job_ids),
                "cpu_load": request.cpu_load,
                "memory_used_mb": request.memory_used_mb,
            }
        return training_pb2.HeartbeatResponse(acknowledged=True)

    def PullJob(self, request, context):
        with self.lock:
            worker = self.workers.get(request.worker_id)
            if not worker or not worker.get("ready", False):
                return training_pb2.PullJobResponse(has_job=False)

            for idx, job_id in enumerate(self.pending_queue):
                job = self.jobs.get(job_id)
                if not job or job["status"] not in QUEUED_STATES:
                    continue
                if request.supported_model != training_pb2.MODEL_TYPE_UNSPECIFIED and job["model_type"] != request.supported_model:
                    continue

                self.pending_queue.pop(idx)
                job["status"] = "RUNNING"
                job["attempt"] += 1
                job["worker_id"] = request.worker_id
                job["started_at"] = time.time()
                job["error_message"] = ""
                self._save_state_unlocked()

                return training_pb2.PullJobResponse(
                    has_job=True,
                    job_id=job["job_id"],
                    model_type=job["model_type"],
                    dataset_version=job["dataset_version"],
                    seed=job["seed"],
                    config_json=json.dumps(job["config"]),
                    attempt=job["attempt"],
                )

        return training_pb2.PullJobResponse(has_job=False)

    def ReportProgress(self, request, context):
        with self.lock:
            job = self.jobs.get(request.job_id)
            if job and job.get("status") == "RUNNING" and job.get("worker_id") == request.worker_id:
                job["current_epoch"] = request.current_epoch
                job["total_epochs"] = request.total_epochs
                job["current_loss"] = request.loss
                hist = job.setdefault("loss_history", [])
                hist.append(round(float(request.loss), 6))
                if len(hist) > 100:
                    del hist[:-100]
        return training_pb2.ProgressResponse(acknowledged=True)

    def ReportResult(self, request, context):
        with self.lock:
            job = self.jobs.get(request.job_id)
            if not job:
                return training_pb2.ReportResultResponse(accepted=False, reason="job_id desconocido")

            if job["status"] == "COMPLETED":
                return training_pb2.ReportResultResponse(accepted=False, reason="trabajo ya completado")
            if job["status"] != "RUNNING" or job["attempt"] != request.attempt or job["worker_id"] != request.worker_id:
                return training_pb2.ReportResultResponse(
                    accepted=False,
                    reason="resultado obsoleto de un intento previo o nodo reemplazado",
                )

            if request.success:
                job["status"] = "COMPLETED"
                job["finished_at"] = time.time()
                job["metrics_json"] = request.metrics_json
                job["model_artifact_path"] = request.model_artifact_path
                job["error_message"] = ""
                if job.get("total_epochs", 0) > 0:
                    job["current_epoch"] = job["total_epochs"]
            else:
                err = request.error_message or "error desconocido"
                is_transient = err.startswith(TRANSIENT_PREFIX)
                if is_transient and job["attempt"] < MAX_ATTEMPTS:
                    self._requeue_or_fail_unlocked(job["job_id"], err, front=False)
                else:
                    job["status"] = "FAILED"
                    job["finished_at"] = time.time()
                    job["error_message"] = err
                    job["started_at"] = 0.0

            self._save_state_unlocked()
            return training_pb2.ReportResultResponse(accepted=True, reason="resultado registrado")

    def _build_snapshot(self) -> training_pb2.SystemSnapshot:
        now = time.time()
        with self.lock:
            counts_dict = {"PENDING": 0, "RUNNING": 0, "COMPLETED": 0, "FAILED": 0, "REASSIGNED": 0}
            total_reassignments = 0
            job_snaps = []

            for job in self.jobs.values():
                st = job.get("status", "PENDING")
                if st in counts_dict:
                    counts_dict[st] += 1
                total_reassignments += int(job.get("reassigned_count", 0))
                job_snaps.append(
                    training_pb2.JobSnapshot(
                        job_id=job["job_id"],
                        model_type=job["model_type"],
                        status=STATUS_MAP.get(st, training_pb2.JOB_STATUS_UNSPECIFIED),
                        attempt=job.get("attempt", 0),
                        worker_id=job.get("worker_id", ""),
                        current_epoch=job.get("current_epoch", 0),
                        total_epochs=job.get("total_epochs", 0),
                        current_loss=float(job.get("current_loss", 0.0)),
                        metrics_json=job.get("metrics_json", ""),
                        error_message=job.get("error_message", ""),
                        config_json=json.dumps(job.get("config", {})),
                        loss_history=list(job.get("loss_history", [])),
                        reassigned_count=int(job.get("reassigned_count", 0)),
                        created_at_ms=int(job.get("created_at", 0.0) * 1000),
                        started_at_ms=int(job.get("started_at", 0.0) * 1000),
                        finished_at_ms=int(job.get("finished_at", 0.0) * 1000),
                    )
                )

            worker_snaps = []
            for w in self.workers.values():
                worker_snaps.append(
                    training_pb2.WorkerSnapshot(
                        worker_id=w["worker_id"],
                        ready=bool(w.get("ready", False)),
                        alive=bool(w.get("alive", False)),
                        active_job_ids=list(w.get("active_job_ids", [])),
                        cpu_load=float(w.get("cpu_load", 0.0)),
                        memory_used_mb=float(w.get("memory_used_mb", 0.0)),
                        seconds_since_seen=round(now - w.get("last_seen", now), 1),
                    )
                )

            counts = training_pb2.QueueCounts(
                pending=counts_dict["PENDING"],
                running=counts_dict["RUNNING"],
                completed=counts_dict["COMPLETED"],
                failed=counts_dict["FAILED"],
                reassigned=counts_dict["REASSIGNED"],
                total=len(self.jobs),
                total_reassignments=total_reassignments,
            )

        return training_pb2.SystemSnapshot(
            timestamp_ms=int(now * 1000),
            counts=counts,
            workers=worker_snaps,
            jobs=job_snaps,
        )

    def StreamSystemEvents(self, request, context):
        interval_sec = max(0.5, min(5.0, (request.interval_ms or 1000) / 1000.0))
        while context.is_active():
            yield self._build_snapshot()
            time.sleep(interval_sec)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=32))
    training_pb2_grpc.add_TrainingCoordinatorServicer_to_server(CoordinatorService(), server)
    server.add_insecure_port(f"{HOST}:{PORT}")
    server.start()
    print(f"[COORDINATOR] Escuchando en {HOST}:{PORT}...", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    serve()