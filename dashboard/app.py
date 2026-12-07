import json
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import grpc

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import training_pb2
import training_pb2_grpc

COORDINATOR_ADDR = os.getenv("COORDINATOR_ADDR", "host.docker.internal:50051")
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8080"))
HTML_FILE = CURRENT_DIR / "index.html"

MODEL_LABELS = {
    training_pb2.LINEAR_REGRESSION: "Regresión Lineal",
    training_pb2.MLP: "MLP",
    training_pb2.CNN: "CNN",
}
STATUS_LABELS = {
    training_pb2.PENDING: "PENDING",
    training_pb2.RUNNING: "RUNNING",
    training_pb2.COMPLETED: "COMPLETED",
    training_pb2.FAILED: "FAILED",
    training_pb2.REASSIGNED: "REASSIGNED",
}


class StateCache:
    def __init__(self):
        self.lock = threading.Lock()
        self.data = {
            "connected": False,
            "error": "Iniciando conexión con el coordinador...",
            "timestamp_ms": int(time.time() * 1000),
            "counts": {
                "pending": 0, "running": 0, "completed": 0,
                "failed": 0, "reassigned": 0, "total": 0, "total_reassignments": 0,
            },
            "workers": [],
            "jobs": [],
        }

    def update_from_snapshot(self, snap: training_pb2.SystemSnapshot):
        workers = [
            {
                "worker_id": w.worker_id,
                "ready": w.ready,
                "alive": w.alive,
                "active_job_ids": list(w.active_job_ids),
                "cpu_load": round(w.cpu_load, 2),
                "memory_used_mb": round(w.memory_used_mb, 1),
                "seconds_since_seen": round(w.seconds_since_seen, 1),
            }
            for w in snap.workers
        ]
        jobs = []
        for j in snap.jobs:
            metrics = {}
            if j.metrics_json:
                try:
                    metrics = json.loads(j.metrics_json)
                except json.JSONDecodeError:
                    metrics = {}
            cfg = {}
            if j.config_json:
                try:
                    cfg = json.loads(j.config_json)
                except json.JSONDecodeError:
                    cfg = {}
            jobs.append({
                "job_id": j.job_id,
                "model_type": MODEL_LABELS.get(j.model_type, "Desconocido"),
                "status": STATUS_LABELS.get(j.status, "UNKNOWN"),
                "attempt": j.attempt,
                "worker_id": j.worker_id,
                "current_epoch": j.current_epoch,
                "total_epochs": j.total_epochs,
                "current_loss": round(j.current_loss, 6),
                "loss_history": list(j.loss_history),
                "reassigned_count": j.reassigned_count,
                "metrics": metrics,
                "config": cfg,
                "error_message": j.error_message,
                "created_at_ms": j.created_at_ms,
                "started_at_ms": j.started_at_ms,
                "finished_at_ms": j.finished_at_ms,
            })

        payload = {
            "connected": True,
            "error": "",
            "timestamp_ms": snap.timestamp_ms,
            "counts": {
                "pending": snap.counts.pending,
                "running": snap.counts.running,
                "completed": snap.counts.completed,
                "failed": snap.counts.failed,
                "reassigned": snap.counts.reassigned,
                "total": snap.counts.total,
                "total_reassignments": snap.counts.total_reassignments,
            },
            "workers": sorted(workers, key=lambda x: x["worker_id"]),
            "jobs": jobs,
        }
        with self.lock:
            self.data = payload

    def mark_disconnected(self, err: str):
        with self.lock:
            self.data["connected"] = False
            self.data["error"] = err

    def get_json(self) -> str:
        with self.lock:
            return json.dumps(self.data, ensure_ascii=False)


CACHE = StateCache()


def grpc_stream_loop():
    while True:
        try:
            channel = grpc.insecure_channel(COORDINATOR_ADDR)
            stub = training_pb2_grpc.TrainingCoordinatorStub(channel)
            stream = stub.StreamSystemEvents(training_pb2.StreamEventsRequest(interval_ms=1000))
            for snapshot in stream:
                CACHE.update_from_snapshot(snapshot)
        except grpc.RpcError as exc:
            CACHE.mark_disconnected(f"Desconectado del coordinador ({exc.code().name}). Reintentando...")
            time.sleep(2.0)
        except Exception as exc:
            CACHE.mark_disconnected(f"Error de stream: {exc}")
            time.sleep(2.0)


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            content = HTML_FILE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if self.path == "/api/snapshot":
            body = CACHE.get_json().encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/events":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    msg = f"data: {CACHE.get_json()}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
                    time.sleep(1.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    threading.Thread(target=grpc_stream_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", DASHBOARD_PORT), DashboardHandler)
    server.daemon_threads = True
    print(f"[DASHBOARD] Sirviendo en http://0.0.0.0:{DASHBOARD_PORT} (stream <- {COORDINATOR_ADDR})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()