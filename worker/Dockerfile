FROM python:3.11.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

COPY requirements-worker.txt .
RUN pip install --no-cache-dir -r requirements-worker.txt

COPY proto/ ./proto/
COPY worker/ ./worker/

RUN python -m grpc_tools.protoc \
    -I./proto \
    --python_out=./worker \
    --grpc_python_out=./worker \
    ./proto/training.proto

# Healthcheck: verifica que las dependencias clave se importan
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import grpc, numpy, pandas, sklearn, torch" || exit 1

CMD ["python", "worker/main.py"]
