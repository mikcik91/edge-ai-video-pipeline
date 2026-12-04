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

add_library(pipeline_core STATIC
    src/frame_pool.cpp
)
target_include_directories(pipeline_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pipeline_core PUBLIC Threads::Threads)

add_executable(edge_vision_runner src/main.cpp)
target_link_libraries(edge_vision_runner PRIVATE pipeline_core)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(pipeline_tests
    tests/test_spsc_ring_buffer.cpp
    tests/test_frame_pool.cpp
)
target_link_libraries(pipeline_tests PRIVATE pipeline_core gtest_main)

include(GoogleTest)
gtest_discover_tests(pipeline_tests)
