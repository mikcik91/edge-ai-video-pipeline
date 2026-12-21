# syntax=docker/dockerfile:1

# Builder: toolchain + gitignored third-party/model assets + Release build.
FROM ubuntu:22.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config curl ca-certificates \
        libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src

# third_party/ and models/ are gitignored; fetch them inside the image so
# the build context stays small and reproducible.
RUN mkdir -p third_party models && \
    curl -sL https://github.com/microsoft/onnxruntime/releases/download/v1.17.1/onnxruntime-linux-x64-1.17.1.tgz \
        | tar -xz -C third_party && \
    mv third_party/onnxruntime-linux-x64-1.17.1 third_party/onnxruntime && \
    mkdir -p third_party/nlohmann && \
    curl -sL https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp \
        -o third_party/nlohmann/json.hpp && \
    curl -sL https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx \
        -o models/yolov8n.onnx

COPY . .
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build -j

# Runtime: lean image with only GStreamer plugins, glib and ONNX Runtime.
FROM ubuntu:22.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
        gstreamer1.0-libav libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/build/edge_vision_runner /usr/local/bin/
COPY --from=builder /src/third_party/onnxruntime/lib/libonnxruntime.so.1.17.1 \
    /usr/local/lib/
COPY --from=builder /src/models/yolov8n.onnx /models/yolov8n.onnx
RUN ldconfig
ENV LD_LIBRARY_PATH=/usr/local/lib

ENTRYPOINT ["/usr/local/bin/edge_vision_runner"]
CMD ["--model", "/models/yolov8n.onnx"]
