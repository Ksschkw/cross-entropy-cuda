cmake_minimum_required(VERSION 3.24)

project(cross_entropy_cuda LANGUAGES CXX)

option(
    CROSS_ENTROPY_ENABLE_CUDA
    "Build the CUDA GPU layers. Set OFF for CPU-only host tests."
    ON
)

option(
    CROSS_ENTROPY_CPU_SANITIZERS
    "Compile CPU test executables with AddressSanitizer and UndefinedBehaviorSanitizer."
    OFF
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(
        CMAKE_BUILD_TYPE
        Release
        CACHE STRING "Build type"
        FORCE
    )
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(CROSS_ENTROPY_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(
            FATAL_ERROR
            "CROSS_ENTROPY_ENABLE_CUDA=ON but no CUDA compiler was found. "
            "Install the CUDA toolkit and retry, or configure with "
            "-DCROSS_ENTROPY_ENABLE_CUDA=OFF for CPU-only host tests."
        )
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_library(cross_entropy_warnings INTERFACE)
target_compile_options(
    cross_entropy_warnings
    INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        $<$<COMPILE_LANGUAGE:CXX>:-Werror>
        # Omit -Wpedantic for CUDA host passes because nvcc emits GNU-style
        # line directives in generated cudafe1 stub files.
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>
)

add_library(cross_entropy_errors STATIC driver/errors.cpp)
target_include_directories(
    cross_entropy_errors
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(cross_entropy_errors PUBLIC cross_entropy_warnings)

add_library(cross_entropy_cli STATIC host_api/cli.cpp)
target_link_libraries(
    cross_entropy_cli
    PUBLIC
        cross_entropy_errors
        cross_entropy_warnings
)

add_library(cross_entropy_reference STATIC reference/cpu_reference.cpp)
target_link_libraries(
    cross_entropy_reference
    PUBLIC
        cross_entropy_errors
        cross_entropy_warnings
)

add_library(cross_entropy_input STATIC host_api/benchmark_input.cpp)
target_link_libraries(
    cross_entropy_input
    PUBLIC
        cross_entropy_errors
        cross_entropy_warnings
)

add_library(cross_entropy_report STATIC host_api/benchmark_report.cpp)
target_link_libraries(
    cross_entropy_report
    PUBLIC
        cross_entropy_errors
        cross_entropy_warnings
)

if(CROSS_ENTROPY_CPU_SANITIZERS)
    target_compile_options(
        cross_entropy_errors
        PUBLIC
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
    )
    target_link_options(
        cross_entropy_errors
        PUBLIC
            -fsanitize=address,undefined
    )
endif()

if(CROSS_ENTROPY_ENABLE_CUDA)
    add_library(
        cross_entropy_cuda
        STATIC
            driver/cuda_support.cu
            kernels/forward_kernels.cu
            dispatch/dispatch.cu
    )
    target_include_directories(
        cross_entropy_cuda
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(
        cross_entropy_cuda
        PUBLIC
            cross_entropy_errors
            cross_entropy_warnings
            CUDA::cudart
    )

    add_library(
        cross_entropy_runner
        STATIC
            host_api/benchmark_runner.cu
    )
    target_link_libraries(
        cross_entropy_runner
        PUBLIC
            cross_entropy_cuda
            cross_entropy_input
            cross_entropy_reference
            cross_entropy_report
            cross_entropy_warnings
    )

    add_executable(cross_entropy_bench host_api/main.cpp)
    target_link_libraries(
        cross_entropy_bench
        PRIVATE
            cross_entropy_cli
            cross_entropy_runner
            cross_entropy_warnings
    )
endif()

include(CTest)

if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)

    add_executable(
        cpu_reference_test
        tests/reference/cpu_reference_test.cpp
    )
    target_link_libraries(cpu_reference_test PRIVATE cross_entropy_reference)
    add_test(NAME cpu_reference_test COMMAND cpu_reference_test)
    set_tests_properties(cpu_reference_test PROPERTIES LABELS "cpu;unit")

    add_executable(errors_test tests/driver/errors_test.cpp)
    target_link_libraries(errors_test PRIVATE cross_entropy_errors)
    add_test(NAME errors_test COMMAND errors_test)
    set_tests_properties(errors_test PROPERTIES LABELS "cpu;unit")

    add_executable(kernel_variant_test tests/dispatch/kernel_variant_test.cpp)
    target_link_libraries(kernel_variant_test PRIVATE cross_entropy_warnings)
    target_include_directories(
        kernel_variant_test
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
    )
    add_test(NAME kernel_variant_test COMMAND kernel_variant_test)
    set_tests_properties(kernel_variant_test PROPERTIES LABELS "cpu;unit")

    add_executable(cli_test tests/host_api/cli_test.cpp)
    target_link_libraries(cli_test PRIVATE cross_entropy_cli)
    add_test(NAME cli_test COMMAND cli_test)
    set_tests_properties(cli_test PROPERTIES LABELS "cpu;unit")

    add_executable(
        benchmark_input_test
        tests/host_api/benchmark_input_test.cpp
    )
    target_link_libraries(
        benchmark_input_test
        PRIVATE
            cross_entropy_input
            cross_entropy_cli
    )
    add_test(NAME benchmark_input_test COMMAND benchmark_input_test)
    set_tests_properties(benchmark_input_test PROPERTIES LABELS "cpu;unit")

    add_executable(
        benchmark_report_test
        tests/host_api/benchmark_report_test.cpp
    )
    target_link_libraries(
        benchmark_report_test
        PRIVATE
            cross_entropy_report
    )
    add_test(NAME benchmark_report_test COMMAND benchmark_report_test)
    set_tests_properties(benchmark_report_test PROPERTIES LABELS "cpu;unit")

    add_test(
        NAME architecture_check
        COMMAND
            Python3::Interpreter
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_architecture.py
    )
    set_tests_properties(architecture_check PROPERTIES LABELS "static;check")

    add_test(
        NAME text_hygiene
        COMMAND
            Python3::Interpreter
            ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_text_hygiene.py
    )
    set_tests_properties(text_hygiene PROPERTIES LABELS "static;check")

    if(CROSS_ENTROPY_ENABLE_CUDA)
        add_executable(cuda_support_test tests/driver/cuda_support_test.cu)
        target_link_libraries(cuda_support_test PRIVATE cross_entropy_cuda)
        add_test(NAME cuda_support_test COMMAND cuda_support_test)
        set_tests_properties(cuda_support_test PROPERTIES LABELS "gpu;unit")

        add_executable(device_buffer_test tests/memory/device_buffer_test.cu)
        target_link_libraries(device_buffer_test PRIVATE cross_entropy_cuda)
        add_test(NAME device_buffer_test COMMAND device_buffer_test)
        set_tests_properties(device_buffer_test PROPERTIES LABELS "gpu;unit")

        add_executable(
            forward_kernels_test
            tests/kernels/forward_kernels_test.cu
        )
        target_link_libraries(
            forward_kernels_test
            PRIVATE
                cross_entropy_cuda
                cross_entropy_reference
        )
        add_test(NAME forward_kernels_test COMMAND forward_kernels_test)
        set_tests_properties(forward_kernels_test PROPERTIES LABELS "gpu;unit")

        add_executable(
            dispatch_test
            tests/dispatch/dispatch_test.cu
        )
        target_link_libraries(
            dispatch_test
            PRIVATE
                cross_entropy_cuda
                cross_entropy_reference
        )
        add_test(NAME dispatch_test COMMAND dispatch_test)
        set_tests_properties(dispatch_test PROPERTIES LABELS "gpu;unit")

        add_executable(
            benchmark_runner_test
            tests/host_api/benchmark_runner_test.cu
        )
        target_link_libraries(
            benchmark_runner_test
            PRIVATE
                cross_entropy_runner
        )
        add_test(NAME benchmark_runner_test COMMAND benchmark_runner_test)
        set_tests_properties(benchmark_runner_test PROPERTIES LABELS "gpu;unit")

        add_test(
            NAME cli_e2e_test
            COMMAND
                Python3::Interpreter
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/host_api/cli_e2e_test.py
                $<TARGET_FILE:cross_entropy_bench>
        )
        set_tests_properties(cli_e2e_test PROPERTIES LABELS "gpu;e2e")
    endif()
endif()
