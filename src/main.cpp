#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <string>
#include <thread>

#include "pipeline/pipeline_orchestrator.hpp"

namespace {

volatile std::sig_atomic_t g_interrupted = 0;

void on_sigint(int) {
    g_interrupted = 1;
}

void print_usage(const char* prog) {
    std::printf(
        "usage: %s [options]\n"
        "  --config <path.json>                  JSON config (CLI flags override)\n"
        "  --gst-pipeline <gst-launch fragment>  input source (default: "
        "videotestsrc pattern=ball)\n"
        "  --model <path.onnx>                   YOLOv8 model (default: "
        "models/yolov8n.onnx)\n"
        "  --telemetry <path.jsonl>              telemetry output (default: "
        "telemetry.jsonl)\n"
        "  --help                                this message\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        }
    }

    pipeline::PipelineConfig cfg;
    // First pass: load the JSON config, so CLI flags in the second pass
    // override it regardless of argument order.
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "--config requires a path\n");
                print_usage(argv[0]);
                return 2;
            }
            std::string error;
            if (!pipeline::load_pipeline_config_json(argv[i + 1], cfg,
                                                     error)) {
                std::fprintf(stderr, "config error: %s\n", error.c_str());
                return 1;
            }
            ++i;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            return i + 1 < argc ? argv[++i] : std::string();
        };
        if (arg == "--config") {
            (void)value();  // already loaded in the first pass
        } else if (arg == "--gst-pipeline") {
            cfg.gst_pipeline = value();
        } else if (arg == "--model") {
            cfg.model_path = value();
        } else if (arg == "--telemetry") {
            cfg.telemetry_path = value();
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    std::signal(SIGINT, on_sigint);

    pipeline::PipelineOrchestrator pipe(cfg);
    if (!pipe.start()) {
        std::fprintf(stderr, "start failed: %s\n", pipe.last_error().c_str());
        return 1;
    }

    while (!pipe.finished() && !g_interrupted) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    pipe.stop();

    const auto s = pipe.stats();
    std::printf(
        "\n=== pipeline summary ===\n"
        "frames ingested:   %llu\n"
        "frames processed:  %llu\n"
        "dropped (triple):  %llu\n"
        "dropped (spsc2):   %llu\n"
        "dropped (spsc3):   %llu\n"
        "motion skipped:    %llu\n"
        "fps:               %.2f\n"
        "e2e latency p50:   %llu us\n"
        "e2e latency p95:   %llu us\n"
        "e2e latency p99:   %llu us\n"
        "e2e latency p99.9: %llu us\n"
        "pool slots in use: %llu (0 = all returned)\n",
        static_cast<unsigned long long>(s.frames_ingested),
        static_cast<unsigned long long>(s.frames_processed),
        static_cast<unsigned long long>(s.dropped_triple),
        static_cast<unsigned long long>(s.dropped_spsc2),
        static_cast<unsigned long long>(s.dropped_spsc3),
        static_cast<unsigned long long>(s.motion_skipped), s.fps,
        static_cast<unsigned long long>(s.e2e_p50_us),
        static_cast<unsigned long long>(s.e2e_p95_us),
        static_cast<unsigned long long>(s.e2e_p99_us),
        static_cast<unsigned long long>(s.e2e_p999_us),
        static_cast<unsigned long long>(s.pool_in_use));
    if (!pipe.last_error().empty()) {
        std::fprintf(stderr, "pipeline error: %s\n", pipe.last_error().c_str());
        return 1;
    }
    return 0;
}
