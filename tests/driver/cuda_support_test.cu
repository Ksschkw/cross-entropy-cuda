#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "tests/support/test_harness.hpp"

namespace {

__global__ void write_sequence_kernel(std::int32_t* output, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = index * 3 + 7;
    }
}

__global__ void busy_wait_kernel(std::int32_t* output, unsigned int cycles) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned int start_clock = clock();
        while (static_cast<unsigned int>(clock() - start_clock) < cycles) {
        }
        output[0] = 42;
    }
}

void test_checked_errors(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::CrossEntropyError;
    using cross_entropy::ErrorCode;
    using cross_entropy::throw_if_cuda_error;

    bool caught = false;
    try {
        throw_if_cuda_error(
            cudaErrorInvalidValue,
            "cuda_test_operation",
            "synthetic_context_value=99"
        );
    } catch (const CrossEntropyError& error) {
        caught = true;
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(ErrorCode::cuda_error)
        );
        CES_EXPECT_EQ(runner, error.operation(), std::string("cuda_test_operation"));
        CES_EXPECT_TRUE(
            runner,
            error.context().find("synthetic_context_value=99") != std::string::npos
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find("cudaErrorInvalidValue") != std::string::npos
        );
    }
    CES_EXPECT_TRUE(runner, caught);
}

void test_device_queries(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::CudaDeviceInfo;
    using cross_entropy::ErrorCode;
    using cross_entropy::get_cuda_device;
    using cross_entropy::get_cuda_device_count;
    using cross_entropy::query_cuda_device;
    using cross_entropy::set_cuda_device;

    const int device_count = get_cuda_device_count();
    CES_EXPECT_TRUE(runner, device_count > 0);
    if (device_count <= 0) {
        return;
    }

    set_cuda_device(0);
    CES_EXPECT_EQ(runner, get_cuda_device(), 0);

    const CudaDeviceInfo info = query_cuda_device(0);
    std::printf(
        "[INFO] device=0 name=%s cc=%d.%d mem_bytes=%zu sms=%d warp=%d driver=%d runtime=%d\n",
        info.name.c_str(),
        info.compute_major,
        info.compute_minor,
        info.total_global_memory_bytes,
        info.multiprocessor_count,
        info.warp_size,
        info.driver_version,
        info.runtime_version
    );
    CES_EXPECT_EQ(runner, info.device_index, 0);
    CES_EXPECT_TRUE(runner, !info.name.empty());
    CES_EXPECT_TRUE(runner, info.compute_major >= 1);
    CES_EXPECT_TRUE(runner, info.total_global_memory_bytes > 0);
    CES_EXPECT_TRUE(runner, info.multiprocessor_count > 0);
    CES_EXPECT_EQ(runner, info.warp_size, 32);
    CES_EXPECT_TRUE(runner, info.driver_version > 0);
    CES_EXPECT_TRUE(runner, info.runtime_version > 0);

    CES_EXPECT_ERROR(runner, query_cuda_device(-1), ErrorCode::cuda_error);
    CES_EXPECT_ERROR(runner, query_cuda_device(device_count), ErrorCode::cuda_error);
    CES_EXPECT_ERROR(runner, set_cuda_device(-1), ErrorCode::cuda_error);
    CES_EXPECT_ERROR(runner, set_cuda_device(device_count), ErrorCode::cuda_error);
}

void test_stream_and_event_raii(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::CudaEvent;
    using cross_entropy::CudaStream;
    using cross_entropy::ErrorCode;
    using cross_entropy::check_cuda_launch;
    using cross_entropy::throw_if_cuda_error;

    static_assert(!std::is_copy_constructible_v<CudaStream>);
    static_assert(!std::is_copy_assignable_v<CudaStream>);
    static_assert(!std::is_copy_constructible_v<CudaEvent>);
    static_assert(!std::is_copy_assignable_v<CudaEvent>);

    CudaStream stream_a;
    CES_EXPECT_TRUE(runner, stream_a.valid());
    CudaStream stream_b(std::move(stream_a));
    CES_EXPECT_TRUE(runner, !stream_a.valid());
    CES_EXPECT_TRUE(runner, stream_b.valid());
    CES_EXPECT_ERROR(runner, stream_a.synchronize(), ErrorCode::cuda_error);

    CudaStream stream_c;
    stream_c = std::move(stream_b);
    CES_EXPECT_TRUE(runner, !stream_b.valid());
    CES_EXPECT_TRUE(runner, stream_c.valid());

    CudaEvent start_event;
    CudaEvent stop_event;
    CES_EXPECT_TRUE(runner, start_event.valid());
    CES_EXPECT_TRUE(runner, stop_event.valid());

    CudaEvent moved_event(std::move(start_event));
    CES_EXPECT_TRUE(runner, !start_event.valid());
    CES_EXPECT_TRUE(runner, moved_event.valid());
    CES_EXPECT_ERROR(runner, start_event.record(stream_c.get()), ErrorCode::cuda_error);
    CES_EXPECT_ERROR(runner, start_event.synchronize(), ErrorCode::cuda_error);
    CES_EXPECT_ERROR(
        runner,
        CudaEvent::elapsed_milliseconds(start_event, stop_event),
        ErrorCode::cuda_error
    );

    constexpr int element_count = 64;
    const std::size_t size_bytes = static_cast<std::size_t>(element_count) * sizeof(std::int32_t);
    std::int32_t* device_data = nullptr;
    throw_if_cuda_error(
        cudaMalloc(&device_data, size_bytes),
        "cuda_support_test",
        "cudaMalloc for stream ordering test"
    );

    std::vector<std::int32_t> host_data(element_count, -1);
    moved_event.record(stream_c.get());
    write_sequence_kernel<<<1, element_count, 0, stream_c.get()>>>(device_data, element_count);
    check_cuda_launch("cuda_support_test", "write_sequence_kernel");
    busy_wait_kernel<<<1, 32, 0, stream_c.get()>>>(device_data, 50000u);
    check_cuda_launch("cuda_support_test", "busy_wait_kernel");
    stop_event.record(stream_c.get());
    throw_if_cuda_error(
        cudaMemcpyAsync(
            host_data.data(),
            device_data,
            size_bytes,
            cudaMemcpyDeviceToHost,
            stream_c.get()
        ),
        "cuda_support_test",
        "cudaMemcpyAsync D2H"
    );
    stream_c.synchronize();
    stop_event.synchronize();

    const float elapsed_ms = CudaEvent::elapsed_milliseconds(moved_event, stop_event);
    CES_EXPECT_TRUE(runner, std::isfinite(elapsed_ms));
    CES_EXPECT_TRUE(runner, elapsed_ms > 0.0f);
    CES_EXPECT_EQ(runner, host_data[0], 42);
    for (int index = 1; index < element_count; ++index) {
        CES_EXPECT_EQ(runner, host_data[index], index * 3 + 7);
    }

    throw_if_cuda_error(
        cudaFree(device_data),
        "cuda_support_test",
        "cudaFree for stream ordering test"
    );
}

}  // namespace

int main() {
    cross_entropy::test::TestRunner runner("cuda_support_test");
    try {
        test_checked_errors(runner);
        test_device_queries(runner);
        if (cross_entropy::get_cuda_device_count() > 0) {
            test_stream_and_event_raii(runner);
        }
    } catch (const cross_entropy::CrossEntropyError& error) {
        std::printf(
            "[FAIL] uncaught CrossEntropyError code=%d op=%s ctx=%s\n",
            static_cast<int>(error.code()),
            error.operation().c_str(),
            error.context().c_str()
        );
        return 1;
    }
    return runner.finish();
}
