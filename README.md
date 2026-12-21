# High-Throughput Edge AI Video Inference & Telemetry Engine (C++20)

Production-grade, multi-threaded edge video pipeline: native GStreamer
ingest → allocation-free CV preprocessing with an AVX2 tensor-packing
kernel → ONNX Runtime inference → async percentile telemetry. Designed
for deterministic low latency with zero steady-state heap allocations
on hot paths and lock-free frame transport.

## Status

| Stage | Component | State |
| :--- | :--- | :--- |
| Primitives | `SPSCRingBuffer` (Block / DropNewest), `TripleBuffer`, 64-slot bitmask `FramePool` + RAII `FrameHandle` | done, tested under ASan/UBSan + TSan |
| Stage 1 | `GstStreamIngestor` — GStreamer C-API RAII, stride-safe frame copy into pool slots, EOS/error handling | done, integration tests |
| Stage 2 | AVX2 BGR→NCHW kernel + scalar fallback (runtime dispatch), Laplacian blur + L1/SAD motion gate, bilinear letterbox | done, unit tests |
| Stage 3 | ONNX Runtime inference (pre-bound tensors), YOLOv8 decode, Fast NMS, greedy IoU tracker | planned |
| Stage 4 | 4-thread orchestrator (`std::jthread`), latency histograms, async JSONL exporter | planned |
| DevOps | Dockerfile, split GitHub Actions CI (sanitizer suite + media/ML suite) | planned |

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
    R3 --> S4[Stage 4: telemetry + JSONL]
    FP[(FramePool · 64 slots<br/>atomic bitmask)] -.-> I
    FP -.-> S2
```

Ownership of each pre-allocated `FrameSlot` moves linearly via a
move-only RAII `FrameHandle`; destroying the handle returns the slot
bit to the pool, from any pipeline stage.

## Key design points

- **Zero steady-state allocations.** Frames move through a pre-allocated
  64-slot pool; an `operator new` counter in the test binary asserts
  zero allocations across steady-state kernel, gate and pool loops.
- **Lock-free transport.** SPSC ring buffers with explicit
  `memory_order_acquire`/`release`, cache-line padding to avoid false
  sharing; the triple buffer gives wait-free latest-frame handover.
- **Portable SIMD.** The AVX2 kernel lives in its own translation unit
  compiled with `-mavx2`; `bgr_to_nchw()` dispatches at runtime via
  `__builtin_cpu_supports`, so the same binary also runs on CPUs
  without AVX2.
- **Clean sanitizer CI split.** `pipeline_primitives` is pure C++20 (no
  GLib/ONNX), so ASan/UBSan/TSan runs never touch third-party libraries;
  `lsan.supp` suppresses only known, intentional GLib static
  allocations in the integration suite.

## Build & test

Prerequisites: CMake ≥ 3.16, GCC/Clang with C++20 (`-std=c++2a`),
GStreamer dev packages (`gstreamer-1.0`, `gstreamer-app-1.0`,
`gstreamer-video-1.0`). On Ubuntu/WSL2:

```bash
sudo apt install libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav
```

Release build and tests:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/unit_tests          # pure C++20 primitives: 41 tests
./build/integration_tests   # GStreamer ingest: 8 tests
```

Sanitizer builds:

```bash
cmake -S . -B build-asan -G Ninja -DENABLE_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-asan -j
G_SLICE=always-malloc LSAN_OPTIONS=suppressions=lsan.supp ./build-asan/unit_tests
G_SLICE=always-malloc LSAN_OPTIONS=suppressions=lsan.supp ./build-asan/integration_tests

cmake -S . -B build-tsan -G Ninja -DENABLE_TSAN=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build-tsan -j
./build-tsan/unit_tests
```

`ENABLE_WARNINGS_AS_ERRORS` is ON by default (`-Wall -Wextra -Wpedantic
-Werror`).

## Repository layout

```text
include/pipeline/   public headers (ring buffer, triple buffer, frame pool,
                    SIMD preprocess, quality/motion gate, GStreamer RAII/ingestor)
src/                implementations
tests/              GoogleTest suites + shared zero-alloc counter
req/                project specification (local, gitignored)
lsan.supp           LeakSanitizer suppressions for GLib static allocations
```

## Roadmap

1. ONNX Runtime engine with pre-bound per-slot input tensors, YOLOv8
   output decoding, Fast NMS and greedy IoU tracker.
2. Multi-threaded orchestrator wiring all four stages with
   `std::jthread` / `std::stop_token`, latency histograms (p50–p99.9)
   and async JSONL telemetry.
3. Docker multi-stage build, two-tier GitHub Actions CI, benchmark
   scripts and docs.
