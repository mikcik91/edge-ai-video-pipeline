#include "pipeline/pipeline_orchestrator.hpp"

#include <fstream>
#include <limits>

#include <nlohmann/json.hpp>

namespace pipeline {
namespace {

// Reads a non-negative integer config value. JSON floats (8.5), booleans
// and strings are rejected instead of being silently truncated/wrapped.
bool read_size(const nlohmann::json& j, const char* key, std::size_t& out,
               std::string& error) {
    if (!j.contains(key)) {
        return true;
    }
    const auto& v = j.at(key);
    if (!v.is_number_integer() && !v.is_number_unsigned()) {
        error = std::string("config key '") + key + "' must be an integer";
        return false;
    }
    const long double dv = v.get<long double>();
    if (dv < 0 || dv > 1048576.0L) {
        error = std::string("config key '") + key +
                "' out of range [0, 1048576]";
        return false;
    }
    out = static_cast<std::size_t>(dv);
    return true;
}

}  // namespace

bool load_pipeline_config_json(const std::string& path, PipelineConfig& cfg,
                               std::string& error) {
    std::ifstream f(path);
    if (!f) {
        error = "cannot open config file: " + path;
        return false;
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const nlohmann::json::exception& e) {
        error = "invalid JSON in " + path + ": " + e.what();
        return false;
    }
    if (!j.is_object()) {
        error = "config root must be a JSON object: " + path;
        return false;
    }

    // Apply to a copy so a failed load leaves cfg untouched.
    PipelineConfig next = cfg;
    try {
        if (j.contains("gst_pipeline")) {
            next.gst_pipeline = j.at("gst_pipeline").get<std::string>();
        }
        if (j.contains("model_path")) {
            next.model_path = j.at("model_path").get<std::string>();
        }
        if (j.contains("telemetry_path")) {
            next.telemetry_path = j.at("telemetry_path").get<std::string>();
        }
        if (!read_size(j, "max_frame_width", next.max_frame_width, error) ||
            !read_size(j, "max_frame_height", next.max_frame_height, error) ||
            !read_size(j, "num_slots", next.num_slots, error) ||
            !read_size(j, "letterbox_size", next.letterbox_size, error)) {
            return false;
        }
        if (j.contains("motion_skip_frames")) {
            std::size_t skip = 0;
            if (!read_size(j, "motion_skip_frames", skip, error)) {
                return false;
            }
            if (skip > static_cast<std::size_t>(
                           std::numeric_limits<int>::max())) {
                error = "config key 'motion_skip_frames' too large";
                return false;
            }
            next.motion_skip_frames = static_cast<int>(skip);
        }
        if (j.contains("conf_threshold")) {
            const auto& v = j.at("conf_threshold");
            if (!v.is_number()) {
                error = "config key 'conf_threshold' must be a number";
                return false;
            }
            next.conf_threshold = v.get<float>();
        }
    } catch (const nlohmann::json::exception& e) {
        error = "invalid config value in " + path + ": " + e.what();
        return false;
    }

    if (next.num_slots < 1 || next.num_slots > 64) {
        error = "config key 'num_slots' out of range [1, 64]";
        return false;
    }
    if (next.max_frame_width == 0 || next.max_frame_height == 0 ||
        next.letterbox_size == 0) {
        error = "frame dimensions and letterbox_size must be positive";
        return false;
    }
    if (next.conf_threshold < 0.0f || next.conf_threshold > 1.0f) {
        error = "config key 'conf_threshold' out of range [0, 1]";
        return false;
    }

    cfg = next;
    return true;
}

}  // namespace pipeline
