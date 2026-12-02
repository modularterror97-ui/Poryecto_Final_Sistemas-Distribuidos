#!/usr/bin/env bash
# Genera los stubs gRPC localmente (para correr benchmark.py fuera de Docker)
set -euo pipefail
cd "$(dirname "$0")/.."
python -m grpc_tools.protoc -I./proto --python_out=./worker --grpc_python_out=./worker ./proto/training.proto
python -m grpc_tools.protoc -I./proto --python_out=./coordinator --grpc_python_out=./coordinator ./proto/training.proto
echo "Stubs generados en worker/ y coordinator/"
