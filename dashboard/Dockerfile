FROM python:3.11.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-coordinator.txt .
RUN pip install --no-cache-dir -r requirements-coordinator.txt

COPY proto/ ./proto/
COPY dashboard/ ./dashboard/

RUN python -m grpc_tools.protoc \
    -I./proto \
    --python_out=./dashboard \
    --grpc_python_out=./dashboard \
    ./proto/training.proto

EXPOSE 8080

CMD ["python", "dashboard/app.py"]