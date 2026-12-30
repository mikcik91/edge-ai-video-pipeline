cmake_minimum_required(VERSION 3.16)

project(edge_ai_video_pipeline
        VERSION 0.1.0
        DESCRIPTION "High-throughput edge AI video inference and telemetry engine"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(ENABLE_SANITIZERS "Build with ASan+UBSan" OFF)
option(ENABLE_TSAN "Build with ThreadSanitizer" OFF)

if(ENABLE_TSAN)
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=thread)
elseif(ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address,undefined)
endif()

if(ENABLE_WARNINGS_AS_ERRORS)
    if(MSVC)
        add_compile_options(/W4 /WX)
    else()
        add_compile_options(-Wall -Wextra -Wpedantic -Werror)
    endif()
endif()

find_package(Threads REQUIRED)

# Pure C++20 concurrency primitives, memory pool and CV/SIMD kernels.
# No GStreamer, OpenCV or ONNX Runtime dependency.
add_library(pipeline_primitives STATIC
    src/frame_pool.cpp
    src/simd_preprocess.cpp
    src/simd_preprocess_letterbox.cpp
    src/quality_motion_gate.cpp
    src/nms_tracker.cpp
    src/latency_histogram.cpp
)
target_include_directories(pipeline_primitives PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_primitives PUBLIC Threads::Threads)

# The AVX2 kernel is compiled in its own TU so the rest of the library
# stays portable; bgr_to_nchw() dispatches on CPU support at runtime.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
if(COMPILER_SUPPORTS_AVX2)
    target_sources(pipeline_primitives PRIVATE src/simd_preprocess_avx2.cpp)
    set_source_files_properties(src/simd_preprocess_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-mavx2")
    target_compile_definitions(pipeline_primitives PUBLIC PIPELINE_HAS_AVX2)
endif()

# Media/ML layer: GStreamer, OpenCV, ONNX Runtime. Kept out of
# pipeline_primitives so the pure C++20 sanitizer suite never touches GLib.
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(GST IMPORTED_TARGET
        gstreamer-1.0
        gstreamer-app-1.0
        gstreamer-video-1.0
    )
endif()

# ONNX Runtime: prebuilt under third_party/onnxruntime or a system prefix.
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include)
find_library(ONNXRUNTIME_LIB onnxruntime
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib)
if(GST_FOUND)
    add_library(pipeline_core STATIC
        src/gst_ingestor.cpp
    )
    target_link_libraries(pipeline_core PUBLIC
        pipeline_primitives
        PkgConfig::GST
    )
    if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
        target_sources(pipeline_core PRIVATE
            src/onnx_inference_engine.cpp
            src/pipeline_config.cpp
            src/pipeline_orchestrator.cpp
            src/telemetry_exporter.cpp
        )
        target_include_directories(pipeline_core SYSTEM PUBLIC
            ${ONNXRUNTIME_INCLUDE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party
        )
        target_link_libraries(pipeline_core PUBLIC ${ONNXRUNTIME_LIB})
        set(PIPELINE_CORE_HAS_ONNX ON)

        add_executable(edge_vision_runner src/main.cpp)
        target_link_libraries(edge_vision_runner PRIVATE pipeline_core)
    endif()
else()
    message(STATUS "GStreamer not found - pipeline_core and integration tests disabled")
endif()

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(unit_tests
    tests/test_spsc_ring_buffer.cpp
    tests/test_triple_buffer.cpp
    tests/test_frame_pool.cpp
    tests/test_frame_pool_zero_alloc.cpp
    tests/zero_alloc_counter.cpp
    tests/test_simd_preprocess.cpp
    tests/test_letterbox.cpp
    tests/test_quality_motion_gate.cpp
    tests/test_nms_tracker.cpp
    tests/test_latency_histogram.cpp
)
target_link_libraries(unit_tests PRIVATE pipeline_primitives gtest_main)

include(GoogleTest)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    # PRE_TEST defers discovery to test time: sanitizer binaries with a
    # broken runtime (e.g. old TSan + ASLR) would abort at build time.
    gtest_discover_tests(unit_tests DISCOVERY_MODE PRE_TEST)
else()
    gtest_discover_tests(unit_tests)
endif()

if(GST_FOUND)
    add_executable(integration_tests
        tests/test_gst_ingestor.cpp
    )
    target_link_libraries(integration_tests PRIVATE pipeline_core gtest_main)
    gtest_discover_tests(integration_tests DISCOVERY_MODE PRE_TEST)
endif()

if(PIPELINE_CORE_HAS_ONNX)
    add_executable(onnx_integration_tests
        tests/test_onnx_inference.cpp
        tests/test_pipeline_integration.cpp
    )
    target_link_libraries(onnx_integration_tests PRIVATE pipeline_core gtest_main)
    target_compile_definitions(onnx_integration_tests PRIVATE
        YOLO_MODEL_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/yolov8n.onnx"
        BUS_IMAGE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/models/bus.jpg"
        PIPELINE_EXAMPLE_CONFIG_PATH="${CMAKE_CURRENT_SOURCE_DIR}/config/pipeline_config.json")
    gtest_discover_tests(onnx_integration_tests DISCOVERY_MODE PRE_TEST)
endif()
