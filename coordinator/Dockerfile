FROM python:3.11.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-coordinator.txt .
RUN pip install --no-cache-dir -r requirements-coordinator.txt

COPY proto/ ./proto/
COPY coordinator/ ./coordinator/

# Genera los stubs gRPC al construir la imagen
RUN python -m grpc_tools.protoc \
    -I./proto \
    --python_out=./coordinator \
    --grpc_python_out=./coordinator \
    ./proto/training.proto

EXPOSE 50051

CMD ["python", "coordinator/main.py"]
