# Servidor distribuido de pipelines de entrenamiento

Proyecto final de Sistemas Distribuidos, grupo 31. Universidad Autónoma de Querétaro, Facultad de Informática. Maestro: Héctor Adrián Martínez Vázquez.

Integrantes: Jesús Michel Ontiveros Ángeles - 333409,
Laura Ameyalli Rodríguez Balderas – 304680,
Victor Arturo López Uribe – 305593,
Alfonso Serrano Martínez - 333416.

Sistema que recibe peticiones de entrenamiento de tres modelos (regresión lineal, MLP y CNN) sobre nuScenes mini, las pone en una cola y las ejecuta en paralelo en varios nodos. Los componentes corren en Docker y se comunican por gRPC.

## Estructura

```
proto/            contrato gRPC (training.proto)
coordinator/      coordinador: cola de trabajos, heartbeat, estado en disco
worker/           nodo: ejecuta los pipelines
  pipelines/      lineal.py, mlp.py, cnn.py
  Client/         benchmark.py (baseline, medición y pruebas)
data/             prepare_nuscenes.py y los archivos ya preparados
docker-compose.coordinator.yml
docker-compose.worker.yml
requirements.txt
```

## Requisitos

- Docker Desktop
- Git
- Python 3.11 (solo para preparar los datos y correr el benchmark)
- nuScenes v1.0-mini (10 escenas) [https://drive.google.com/drive/folders/15NA1at7PRMABGRbQiaDbWK1Cg3bDdImh](https://drive.google.com/drive/folders/15NA1at7PRMABGRbQiaDbWK1Cg3bDdImh) (link para descargar la base de datos)

## 1. Preparar los datos

Se hace una sola vez, en una sola computadora.

```
pip install -r data/requirements.txt
python data/prepare_nuscenes.py --dataroot C:/nuscenes --output-dir ./data
```

`--dataroot` es la carpeta donde está extraído nuScenes (la que contiene `maps`, `samples`, `sweeps` y `v1.0-mini`).

Genera en `data/`:

- `objetos.csv`: una fila por objeto anotado
- `recortes.npy` y `recortes_meta.csv`: recortes de imagen con su etiqueta y partición
- `manifest.json`: versión de los datos y partición por escena

La partición es por escena: 60% entrenamiento, 20% validación y 20% prueba, con semilla 42. Todos los nodos deben usar los mismos archivos, así que la carpeta `data/` se copia completa a cada computadora.

## 2. Levantar el coordinador

En la computadora que hace de coordinador:

```
docker compose -f docker-compose.coordinator.yml up --build -d
```

Escucha en el puerto 50051. Su estado se guarda en `artifacts/state/coordinator_state.json`. Si se reinicia, recupera la cola desde ahí.

Si los nodos están en otras computadoras, hay que permitir el puerto 50051 en el firewall de Windows y anotar la IP del coordinador (`ipconfig`).

## 3. Levantar los nodos

En cada computadora que va a trabajar, editar `docker-compose.worker.yml`:

- `WORKER_ID`: un nombre distinto por nodo (pc1-worker-1, Laura-worker-1, Poncho-worker-1, Víctor-worker-1)
- `COORDINATOR_ADDR`: IP del coordinador y puerto, por ejemplo `192.168.1.10:50051`

Después:

```
docker compose -f docker-compose.worker.yml up --build -d
```

Cada nodo limita su contenedor a 3 CPUs y 4 GB de memoria. Los nodos piden trabajo al coordinador cuando están libres.

## 4. Correr el conjunto de referencia (34 trabajos)

Desde cualquier computadora con Python y acceso al coordinador:

```
python worker/Client/benchmark.py --mode distributed --coordinator IP_COORDINADOR:50051 --nodes-label 4nodos --cnn-epochs 4
```

`--nodes-label` es solo la etiqueta del archivo de resultados (1nodo, 2nodos o 4nodos). Los resultados quedan en `artifacts/benchmarks/`.

Antes de cada medición hay que borrar `artifacts/state` y `artifacts/jobs`. Los `job_id` son deterministas y, si ya existen, el coordinador devuelve el resultado anterior en lugar de volver a entrenar.

## 5. Línea base (sin distribuir)

```
python worker/Client/benchmark.py --mode baseline --data-dir ./data --artifacts-dir ./artifacts --cnn-epochs 4
```

Corre los mismos 34 trabajos uno tras otro y guarda el tiempo total y las métricas en `artifacts/baseline/baseline_summary.json`. Necesita las bibliotecas de los pipelines (scikit-learn, PyTorch CPU) instaladas, o correrlo dentro del contenedor del nodo.

## 6. Pruebas de idempotencia y de validación

```
python worker/Client/benchmark.py --mode test-idempotency --coordinator IP_COORDINADOR:50051
```

Comprueba que un tipo de modelo inválido se rechaza con `INVALID_ARGUMENT` y que enviar dos veces el mismo trabajo devuelve el mismo `job_id` sin duplicarlo.

## 7. Prueba de falla de un nodo

Con trabajos corriendo, detener un nodo:

```
docker stop distml-worker-1
```

El coordinador deja de recibir su heartbeat, lo marca como caído a los 15 segundos y regresa sus trabajos a la cola. Otro nodo los toma y, si hay checkpoint en `artifacts/jobs/<job_id>/`, continúa desde ahí.

## Variables de entorno

Coordinador:

| Variable | Valor por defecto |
| --- | --- |
| COORDINATOR\_HOST | 0.0.0.0 |
| COORDINATOR\_PORT | 50051 |
| STATE\_DIR | /app/artifacts/state |
| HEARTBEAT\_TIMEOUT\_SEC | 15 |

Nodo:

| Variable | Valor por defecto |
| --- | --- |
| WORKER\_ID | worker-local-1 |
| COORDINATOR\_ADDR | 127.0.0.1:50051 |
| DATA\_DIR | /app/data |
| ARTIFACTS\_DIR | /app/artifacts |
| HEARTBEAT\_INTERVAL\_SEC | 5 |

## Dónde queda cada cosa

| Ruta | Contenido |
| --- | --- |
| artifacts/jobs/`<job_id>`/ | modelo, métricas y checkpoint de cada trabajo |
| artifacts/state/ | estado de la cola del coordinador |
| artifacts/baseline/ | resultado de la línea base |
| artifacts/benchmarks/ | resultado de cada medición distribuida |

## Resultados del conjunto de referencia

Semilla 42, nuScenes v1.0-mini.

| Configuración | Tiempo | Reducción |
| --- | --- | --- |
| Sin distribuir | 545.17 s |  |
| 1 nodo | 594.66 s | -9.08% |
| 2 nodos | 191.39 s | 64.89% |
| 4 nodos | 132.79 s | 75.64% |

El detalle de los experimentos propios está en la bitácora.
