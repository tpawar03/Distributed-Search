#!/usr/bin/env bash
# Generates Python gRPC stubs from proto/search.proto into proto/.
# Run once after cloning, and again after any .proto change.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m grpc_tools.protoc \
  -I proto \
  --python_out=proto \
  --grpc_python_out=proto \
  proto/search.proto

# grpc_tools emits `import search_pb2` which breaks when proto/ is a package.
# Fix the import path so callers can `from proto import search_pb2, search_pb2_grpc`.
# Use -i.bak form for portability: works identically on GNU sed (Linux) and BSD sed (macOS).
sed -i.bak 's/^import search_pb2 as search__pb2/from proto import search_pb2 as search__pb2/' \
  proto/search_pb2_grpc.py
rm -f proto/search_pb2_grpc.py.bak

touch proto/__init__.py

echo "Generated: proto/search_pb2.py, proto/search_pb2_grpc.py"
