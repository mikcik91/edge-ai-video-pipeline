#!/usr/bin/env bash
# Installs build and media dependencies on Ubuntu/WSL2, then fetches the
# gitignored third-party libraries and model assets.
set -euo pipefail

cd "$(dirname "$0")/.."

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build pkg-config curl ca-certificates python3 \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav

mkdir -p third_party models
if [ ! -d third_party/onnxruntime ]; then
    echo "==> Fetching ONNX Runtime 1.17.1"
    curl -sL https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-x64-1.17.1.tgz \
        | tar -xz -C third_party
    mv third_party/onnxruntime-linux-x64-1.17.1 third_party/onnxruntime
fi
if [ ! -f third_party/nlohmann/json.hpp ]; then
    echo "==> Fetching nlohmann/json 3.11.3"
    mkdir -p third_party/nlohmann
    curl -sL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp \
        -o third_party/nlohmann/json.hpp
fi

python3 scripts/download_model.py

echo "==> Done. Build with:"
echo "    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
