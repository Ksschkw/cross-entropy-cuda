#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "memory/device_buffer.hpp"
#include "tests/support/test_harness.hpp"

namespace {

void test_empty_and_zero_allocation(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::DeviceBuffer;

    static_assert(!std::is_copy_constructible_v<DeviceBuffer<float>>);
    static_assert(!std::is_copy_assignable_v<DeviceBuffer<float>>);

    DeviceBuffer<float> default_buffer;
    CES_EXPECT_TRUE(runner, default_buffer.empty());
    CES_EXPECT_EQ(runner, default_buffer.size(), static_cast<std::size_t>(0));
    CES_EXPECT_EQ(runner, default_buffer.size_bytes(), static_cast<std::size_t>(0));
    CES_EXPECT_TRUE(runner, default_buffer.data() == nullptr);

    DeviceBuffer<float> zero_buffer(0);
    CES_EXPECT_TRUE(runner, zero_buffer.empty());
    CES_EXPECT_EQ(runner, zero_buffer.size(), static_cast<std::size_t>(0));
    CES_EXPECT_TRUE(runner, zero_buffer.data() == nullptr);

    zero_buffer.copy_from_host(nullptr, 0);
    zero_buffer.copy_to_host(nullptr, 0);
    CES_EXPECT_TRUE(runner, zero_buffer.empty());
    CES_EXPECT_TRUE(runner, zero_buffer.data() == nullptr);
}

void test_transfer_round_trip(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::CudaStream;
    using cross_entropy::DeviceBuffer;

    constexpr std::size_t element_count = 1024;
    std::vector<float> host_input(element_count, 0.0f);
    std::vector<float> host_output(element_count, -999.0f);
    for (std::size_t index = 0; index < element_count; ++index) {
        host_input[index] = static_cast<float>(index) * 0.5f - 128.0f;
    }

    DeviceBuffer<float> float_buffer(element_count);
    CES_EXPECT_TRUE(runner, !float_buffer.empty());
    CES_EXPECT_EQ(runner, float_buffer.size(), element_count);
    CES_EXPECT_EQ(runner, float_buffer.size_bytes(), element_count * sizeof(float));
    CES_EXPECT_TRUE(runner, float_buffer.data() != nullptr);

    float_buffer.copy_from_host(host_input.data(), element_count);
    float_buffer.copy_to_host(host_output.data(), element_count);
    for (std::size_t index = 0; index < element_count; ++index) {
        CES_EXPECT_EQ(runner, host_output[index], host_input[index]);
    }

    // Partial copy leaves suffix untouched.
    std::vector<float> partial_output(element_count, -7.0f);
    float_buffer.copy_to_host(partial_output.data(), 16);
    for (std::size_t index = 0; index < 16; ++index) {
        CES_EXPECT_EQ(runner, partial_output[index], host_input[index]);
    }
    CES_EXPECT_EQ(runner, partial_output[16], -7.0f);

    // Async round trip on an explicit stream.
    CudaStream stream;
    std::vector<std::int32_t> label_input = {0, 3, -100, 17, 42};
    std::vector<std::int32_t> label_output(label_input.size(), -1);
    DeviceBuffer<std::int32_t> label_buffer(label_input.size());
    label_buffer.copy_from_host_async(
        label_input.data(),
        label_input.size(),
        stream.get()
    );
    label_buffer.copy_to_host_async(
        label_output.data(),
        label_output.size(),
        stream.get()
    );
    stream.synchronize();
    for (std::size_t index = 0; index < label_input.size(); ++index) {
        CES_EXPECT_EQ(runner, label_output[index], label_input[index]);
    }
}

void test_move_only_ownership(cross_entropy::test::TestRunner& runner) {
    using cross_entropy::DeviceBuffer;

    DeviceBuffer<float> source(16);
    float* original_pointer = source.data();
    CES_EXPECT_TRUE(runner, original_pointer != nullptr);

    DeviceBuffer<float> moved_constructed(std::move(source));
    CES_EXPECT_TRUE(runner, source.empty());
    CES_EXPECT_TRUE(runner, source.data() == nullptr);
    CES_EXPECT_EQ(runner, moved_constructed.size(), static_cast<std::size_t>(16));
    CES_EXPECT_EQ(runner, moved_constructed.data(), original_pointer);

    DeviceBuffer<float> target(8);
    target = std::move(moved_constructed);
    CES_EXPECT_TRUE(runner, moved_constructed.empty());
    CES_EXPECT_TRUE(runner, moved_constructed.data() == nullptr);
    CES_EXPECT_EQ(runner, target.size(), static_cast<std::size_t>(16));
    CES_EXPECT_EQ(runner, target.data(), original_pointer);

    // Verify transfer through moved-to buffer still succeeds.
    std::vector<float> input(16, 3.25f);
    std::vector<float> output(16, 0.0f);
    target.copy_from_host(input.data(), input.size());
    target.copy_to_host(output.data(), output.size());
    CES_EXPECT_EQ(runner, output[0], 3.25f);
    CES_EXPECT_EQ(runner, output[15], 3.25f);
}

void test_bounds_overflow_and_allocation_failure(
    cross_entropy::test::TestRunner& runner
) {
    using cross_entropy::CrossEntropyError;
    using cross_entropy::CudaDeviceInfo;
    using cross_entropy::DeviceBuffer;
    using cross_entropy::ErrorCode;
    using cross_entropy::query_cuda_device;

    DeviceBuffer<float> small(4);
    std::vector<float> host(8, 1.0f);
    CES_EXPECT_ERROR(
        runner,
        small.copy_from_host(host.data(), 5),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        small.copy_to_host(host.data(), 5),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        small.copy_from_host(nullptr, 1),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        small.copy_to_host(nullptr, 1),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        DeviceBuffer<float>::checked_byte_size(
            std::numeric_limits<std::size_t>::max()
        ),
        ErrorCode::invalid_argument
    );
    CES_EXPECT_ERROR(
        runner,
        DeviceBuffer<float>(std::numeric_limits<std::size_t>::max()),
        ErrorCode::invalid_argument
    );

    const CudaDeviceInfo info = query_cuda_device(0);
    // Request strictly more memory than total global VRAM while remaining well
    // below size_t overflow so cudaMalloc itself fails deterministically.
    const std::size_t excessive_elements =
        (info.total_global_memory_bytes / sizeof(float)) + (1ULL << 30);
    const std::size_t excessive_bytes = excessive_elements * sizeof(float);

    bool caught_oom = false;
    try {
        DeviceBuffer<float> impossible(excessive_elements);
        (void)impossible;
    } catch (const CrossEntropyError& error) {
        caught_oom = true;
        CES_EXPECT_EQ(
            runner,
            static_cast<int>(error.code()),
            static_cast<int>(ErrorCode::cuda_error)
        );
        const std::string expected_count =
            "element_count=" + std::to_string(excessive_elements);
        const std::string expected_bytes =
            "size_bytes=" + std::to_string(excessive_bytes);
        CES_EXPECT_TRUE(
            runner,
            error.context().find(expected_count) != std::string::npos
        );
        CES_EXPECT_TRUE(
            runner,
            error.context().find(expected_bytes) != std::string::npos
        );
    }
    CES_EXPECT_TRUE(runner, caught_oom);
    // Clear any sticky runtime error generated by the deliberate failed malloc.
    (void)cudaGetLastError();
}

}  // namespace

int main() {
    cross_entropy::test::TestRunner runner("device_buffer_test");
    try {
        const int device_count = cross_entropy::get_cuda_device_count();
        CES_EXPECT_TRUE(runner, device_count > 0);
        if (device_count <= 0) {
            return runner.finish();
        }
        cross_entropy::set_cuda_device(0);
        test_empty_and_zero_allocation(runner);
        test_transfer_round_trip(runner);
        test_move_only_ownership(runner);
        test_bounds_overflow_and_allocation_failure(runner);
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
