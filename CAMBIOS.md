# Cambios aplicados (según el PDF de pendientes)

| # | Pendiente | Qué se hizo |
|---|-----------|-------------|
| 1 | Estructura / mayúsculas | Todo en minúscula: `coordinator/`, `worker/pipelines/`, `proto/`, `scripts/`. `benchmark.py` y `prepare_nuscenes.py` en `scripts/` (`parents[1]` ya apunta a la raíz). |
| 2 | requirements | `requirements-coordinator.txt` (grpc/protobuf) y `requirements-worker.txt` (+numpy, pandas, sklearn, Pillow, torch CPU con `--extra-index-url`). `requirements-prepare.txt` solo para `prepare_nuscenes.py`. |
| 3 | Timeout por trabajo | `started_at` por trabajo; plazos lineal 60 s / MLP 300 s / CNN 900 s (env `JOB_TIMEOUT_*_SEC`). Al vencer → `REASSIGNED` y vuelve al frente de la cola. |
| 4 | Bulkhead | Semáforo por modelo + `ThreadPoolExecutor` en `worker/main.py`, leyendo `MAX_CONCURRENT_*`. |
| 5 | FAILED | `MAX_ATTEMPTS=3`. Error con prefijo `[TRANSIENT]` se reencola; permanente → FAILED. Al agotar intentos → FAILED definitivo. |
| 6 | Heartbeat | `ready=False` hasta que existan `objetos.csv`, `recortes.npy`, `recortes_meta.csv`. Manda carga y memoria reales. mlp.py y cnn.py ya guardaban `checkpoint.pt`. |
| 7 | Compose | `docker-compose.worker.yml` con worker-1..4 y perfiles `n1`/`n2`/`n4`; `WORKER_ID` único; `COORDINATOR_ADDR` desde `.env`. |
| 8 | Datos | `python scripts/prepare_nuscenes.py --dataroot <ruta>` una vez; copiar `data/` a cada nodo. |
