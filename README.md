# High-Throughput Edge AI Video Inference & Telemetry Engine (C++20)

Production-grade, multi-threaded edge video pipeline: native GStreamer
ingest → allocation-free CV preprocessing with an AVX2 tensor-packing
kernel → ONNX Runtime inference → async percentile telemetry. Designed
for deterministic low latency with zero steady-state heap allocations
on hot paths and lock-free frame transport.

## Status

| Stage | Component | State |
| :--- | :--- | :--- |
| Primitives | `SPSCRingBuffer` (Block / DropNewest), `TripleBuffer`, 64-slot bitmask `FramePool` + RAII `FrameHandle` | done, ASan/UBSan + TSan clean |
| Stage 1 | `GstStreamIngestor` — GStreamer C-API RAII, stride-safe copy into pool slots, EOS/error handling | done, integration tests |
| Stage 2 | AVX2 BGR→NCHW kernel + scalar fallback (runtime dispatch), Laplacian blur + L1/SAD motion gate, bilinear letterbox | done, unit tests |
| Stage 3 | ONNX Runtime inference (pre-bound tensors), YOLOv8 decode, Fast NMS, greedy IoU tracker | done, end-to-end tests |
| Stage 4 | 4-thread orchestrator, latency histograms (p50–p99.9), batched JSONL telemetry, CLI runner | done, integration tests |
| Config | JSON pipeline config (`--config`) with validated defaults; CLI source flags override the file | done, integration tests |
| DevOps | Dockerfile (multi-stage), two-tier GitHub Actions CI, helper scripts | done |

**MVP complete** — all phases of the specification are implemented and
covered by CI (sanitizers, media/ML integration, end-to-end inference).
Remaining items are post-MVP extensions listed below.

Toolchain note: `std::jthread`/`std::stop_token` require GCC 10+; on
GCC 9 the orchestrator uses `std::thread` with an atomic stop flag. The
thread lifecycle is isolated in `PipelineOrchestrator`.

## Quick start

```bash
# Ubuntu/WSL2: installs GStreamer, CMake, ONNX Runtime, nlohmann_json,
# the YOLOv8n model and the test image
./scripts/setup_wsl_deps.sh

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 90-frame synthetic stream at 30 fps, telemetry to a file
LD_LIBRARY_PATH=third_party/onnxruntime/lib \
  ./build/edge_vision_runner \
  --gst-pipeline "videotestsrc is-live=true pattern=ball num-buffers=90 ! video/x-raw,framerate=30/1" \
  --telemetry telemetry.jsonl

# analyze the telemetry
python3 scripts/benchmark_report.py telemetry.jsonl --plot
```

CLI options: `--gst-pipeline` (gst-launch source fragment), `--model`,
`--telemetry`, `--config`, `--help`. `SIGINT` shuts the pipeline down cleanly.

## Configuration

Every pipeline knob has a default and can be set in a JSON file; the CLI
source flags (`--gst-pipeline`, `--model`, `--telemetry`) override the
file regardless of argument order. Missing keys keep their defaults,
unknown keys are ignored, and invalid values abort with exit code 1:

```bash
LD_LIBRARY_PATH=third_party/onnxruntime/lib \
  ./build/edge_vision_runner --config config/pipeline_config.json
```

See `config/pipeline_config.json` for every key.

## Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: GStreamer ingest"]
        G[videotestsrc / filesrc] --> A[appsink max-buffers=1 drop=true]
        A --> I[GstStreamIngestor<br/>mapped frame, stride-safe copy]
    end
    I --> TB[Lock-Free Triple Buffer<br/>latest-frame handover]
    TB --> S2["Stage 2: CV gate + SIMD<br/>blur / motion gate / letterbox / AVX2"]
    S2 --> R2[SPSC #2 · DropNewest]
    R2 --> S3["Stage 3: ONNX + NMS + IoU tracker"]
    S3 --> R3[SPSC #3 · DropNewest]
    R3 --> S4[Stage 4: histograms + JSONL]
    FP[(FramePool · N slots<br/>atomic bitmask)] -.-> I
    FP -.-> S2
```

Ownership of each pre-allocated slot moves linearly via a move-only RAII
`FrameHandle`; destroying the handle returns the slot bit to the pool,
from any pipeline stage. On EOS every stage drains its input buffer
before exiting; `stop()` additionally drains the transports so no slot
is leaked.

## Key design points

- **Zero steady-state allocations.** Frames move through a
  pre-allocated pool; an `operator new` counter in the test binary
  asserts zero allocations across steady-state kernel, gate, NMS and
  pool loops.
- **Lock-free transport.** SPSC ring buffers with explicit
  `memory_order_acquire`/`release`, cache-line padding to avoid false
  sharing; the triple buffer gives wait-free latest-frame handover.
- **Portable SIMD.** The AVX2 kernel lives in its own translation unit
  compiled with `-mavx2`; `bgr_to_nchw()` dispatches at runtime via
  `__builtin_cpu_supports`.
- **Slot layout.** Each pool slot carries the raw BGR frame, grayscale
  scratch, letterbox target, NCHW tensor, detection array and stage
  timestamps at fixed offsets (`SlotLayout`); oversized frames are
  rejected before copying.
- **Clean sanitizer split.** `pipeline_primitives` is pure C++20 (no
  GLib/ONNX), so ASan/UBSan/TSan unit runs never touch third-party
  libraries; `lsan.supp` suppresses only known, intentional GLib/ORT
  static allocations in the media suite.

## Build & test

Prerequisites: CMake ≥ 3.16, GCC/Clang with C++20, GStreamer dev
packages, ONNX Runtime and nlohmann/json (both gitignored — fetched by
`scripts/setup_wsl_deps.sh` or the CI workflow).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/unit_tests              # pure C++20 primitives: 63 tests
./build/integration_tests       # GStreamer ingest: 9 tests
./build/onnx_integration_tests  # inference + orchestrator: 8 tests
```

The ONNX tests need `libonnxruntime.so` on the loader path and the
model assets:

```bash
LD_LIBRARY_PATH=third_party/onnxruntime/lib ./build/onnx_integration_tests
```

Sanitizer builds:

```bash
cmake -S . -B build-asan -G Ninja -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan -j
G_SLICE=always-malloc LSAN_OPTIONS=suppressions=lsan.supp \
  ./build-asan/unit_tests
G_SLICE=always-malloc LSAN_OPTIONS=suppressions=lsan.supp \
  LD_LIBRARY_PATH=third_party/onnxruntime/lib \
  ./build-asan/onnx_integration_tests

cmake -S . -B build-tsan -G Ninja -DENABLE_TSAN=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-tsan -j
./build-tsan/unit_tests
```

`ENABLE_WARNINGS_AS_ERRORS` is ON by default (`-Wall -Wextra -Wpedantic
-Werror`). TSan on the media suites reports known false positives
inside GLib/GStreamer — run TSan on the pure unit suite only.

## CI

`.github/workflows/ci.yml` runs two jobs on every push and PR:

1. **Pure C++20 sanitizers** — ASan+UBSan and TSan on `unit_tests` only;
   no GStreamer/ONNX/assets needed, zero third-party false positives.
2. **Media/ML integration** — fetches ONNX Runtime, nlohmann/json and
   the model assets, then runs all test binaries under ASan with
   `G_SLICE=always-malloc` and `lsan.supp` suppressions.

## Docker

Multi-stage build: a builder stage installs the toolchain and fetches
the gitignored assets, the runtime stage contains only the runner,
GStreamer plugins and `libonnxruntime.so`.

```bash
docker build -t edge-vision .
docker run --rm edge-vision \
  --gst-pipeline "videotestsrc num-buffers=90" \
  --telemetry /tmp/telemetry.jsonl
```

## Benchmark

Run the CLI on a fixed synthetic stream and analyze the JSONL telemetry:

```bash
LD_LIBRARY_PATH=third_party/onnxruntime/lib ./build/edge_vision_runner \
  --gst-pipeline "videotestsrc is-live=true pattern=ball num-buffers=300 ! video/x-raw,framerate=30/1" \
  --telemetry bench.jsonl
python3 scripts/benchmark_report.py bench.jsonl --plot
```

The report prints nearest-rank p50/p95/p99/p99.9 for end-to-end,
preprocess and inference latencies plus the final health snapshot
(frames, drops, motion-skip rate, FPS); `--plot` saves histograms with
matplotlib (requires `pip install matplotlib`).

Measured on WSL2 x86-64 (single intra-op thread, YOLOv8n @ 640×640,
300-frame live source @ 30 fps):

| stage | p50 | p95 | p99 |
| --- | --- | --- | --- |
| end-to-end | 1063 ms | 1153 ms | 1177 ms |
| preprocess | 5.6 ms | 12.5 ms | 20.9 ms |
| inference | 135 ms | 190 ms | 217 ms |

81 frames processed at 7.40 FPS, 5 motion-skipped. The pipeline is
inference-bound: with the default pool of 8 slots, each frame queues
behind the others, which dominates end-to-end latency at a 30 fps
input. Source frames arriving while all pool slots are in flight are
dropped by the ingest appsink and are not counted in the dropped
counters (known limitation). Histograms: [docs/latency_histograms.png](docs/latency_histograms.png).

## Repository layout

```text
include/pipeline/   public headers (ring buffer, triple buffer, frame pool,
                    frame slot layout, SIMD preprocess, quality/motion gate,
                    NMS/tracker, histogram, GStreamer RAII/ingestor,
                    ONNX engine, orchestrator, telemetry exporter)
src/                implementations + CLI main.cpp
tests/              GoogleTest suites + shared zero-alloc counter
scripts/            setup_wsl_deps.sh, download_model.py, benchmark_report.py
.github/workflows/  two-tier CI
Dockerfile          multi-stage build
lsan.supp           LeakSanitizer suppressions for GLib/ORT allocations
third_party/        ONNX Runtime + nlohmann/json (gitignored, fetched)
models/             yolov8n.onnx + bus.jpg (gitignored, fetched)
req/                project specification (local, gitignored)
```

## Third-party licenses

Project code is MIT licensed (see `LICENSE`). Third-party components:

| Component | License | Notes |
| --- | --- | --- |
| GStreamer and plugins | LGPL-2.1-or-later | Dynamically linked; keep license notices when redistributing. |
| FFmpeg (via `gstreamer1.0-libav`) | LGPL-2.1 / GPL-2.0 depending on build | Used by tests and optional decoders; distributing binaries requires corresponding notices. |
| ONNX Runtime | MIT | Prebuilt under `third_party/onnxruntime` (gitignored). |
| nlohmann/json | MIT | Single header under `third_party/` (gitignored). |
| GoogleTest | BSD-3-Clause | Tests only, fetched by CMake. |
| YOLOv8n model weights (ultralytics) | AGPL-3.0 | Downloaded by `scripts/download_model.py` and the Dockerfile; **not** part of this repository. Commercial use requires an Ultralytics license. |
| `bus.jpg` test image | COCO/ultralytics asset | Downloaded for local tests; not part of this repository. |

## v2 extensions (post-MVP)

- Live RTSP ingest with reconnect backoff and QoS feedback.
- Hungarian assignment + Kalman filter tracking; MOG2 motion gate.
- ARM NEON variant of the BGR→NCHW kernel (Jetson / Raspberry Pi).
- Diagnostic video egress (`appsrc ! x264enc ! mp4mux ! filesink`).
