cmake_minimum_required(VERSION 3.20)
project(llm_engine VERSION 0.1.0 LANGUAGES CXX)

option(LLM_ENABLE_CUDA "Build the optional NVIDIA CUDA kernel backend" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(BUILD_SHARED_LIBS ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(MSVC)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
        "$<$<COMPILE_LANGUAGE:CXX>:/WX>"
        "$<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>"
    )
else()
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:-Wall>"
        "$<$<COMPILE_LANGUAGE:CXX>:-Wextra>"
        "$<$<COMPILE_LANGUAGE:CXX>:-Werror>"
        "$<$<COMPILE_LANGUAGE:CXX>:-O3>"
        "$<$<COMPILE_LANGUAGE:CXX>:-march=native>"
    )
endif()

find_package(OpenMP)

if(LLM_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "LLM_ENABLE_CUDA=ON requires the NVIDIA CUDA Toolkit (nvcc)")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

add_library(llm_core
    cpp_core/src/tensor.cpp
    cpp_core/src/ops.cpp
    cpp_core/src/kv_cache.cpp
    cpp_core/src/transformer.cpp
    cpp_core/src/sampler.cpp
    cpp_core/src/llm_c_api.cpp
)

if(LLM_ENABLE_CUDA)
    target_sources(llm_core PRIVATE cpp_core/src/cuda_backend.cu)
    target_compile_definitions(llm_core PRIVATE LLM_ENABLE_CUDA)
    set_target_properties(llm_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

target_include_directories(llm_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp_core/include
)

target_compile_definitions(llm_core PRIVATE LLM_CORE_BUILD)

if(OpenMP_CXX_FOUND)
    target_link_libraries(llm_core PUBLIC OpenMP::OpenMP_CXX)
endif()

enable_testing()
add_executable(test_core cpp_core/tests/test_core.cpp)
target_link_libraries(test_core PRIVATE llm_core)
add_test(NAME core_smoke_test COMMAND test_core)
