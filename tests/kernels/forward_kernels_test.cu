#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "dispatch/dispatch.hpp"
#include "dispatch/kernel_variant.hpp"
#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"
#include "memory/device_buffer.hpp"
#include "tests/reference/cpu_reference.hpp"
#include "tests/support/test_harness.hpp"

namespace {

// From docs/numerical-analysis.md:
// u = 2^-24 = 5.960464477539063e-08
// absolute_allowance = 2 * u * (S + L + 16) + 1.0e-6
// combined_allowance = absolute_allowance + 4 * u * abs(reference_loss)
constexpr double float32_unit_roundoff = 5.960464477539063e-08;

double combined_allowance(
    cross_entropy::KernelVariant variant,
    std::int64_t column_count,
    double reference_loss
) {
    const cross_entropy::VariantMetadata metadata =
        cross_entropy::describe_kernel_variant(variant, column_count);
    const double absolute_allowance =
        2.0 * float32_unit_roundoff
            * static_cast<double>(
                metadata.serial_elements_per_thread
                + metadata.reduction_tree_levels
                + 16
            )
        + 1.0e-6;
    return absolute_allowance
        + 4.0 * float32_unit_roundoff * std::abs(reference_loss);
}

std::uint64_t splitmix64_next(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    std::uint64_t mixed = state;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    return mixed ^ (mixed >> 31);
}

float generate_logit(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64_next(state) >> 40;
    const double unit = static_cast<double>(bits) / static_cast<double>(1ULL << 24);
    return static_cast<float>(unit * 8.0 - 4.0);
}

struct CaseInput {
    std::string name;
    std::int64_t row_count = 0;
    std::int64_t column_count = 0;
    std::int32_t ignore_index = -100;
    std::vector<float> logits;
    std::vector<std::int32_t> labels;
};

CaseInput make_random_case(
    const std::string& name,
    std::int64_t row_count,
    std::int64_t column_count,
    std::uint64_t seed,
    std::int32_t ignore_index,
    bool include_ignored_rows
) {
    CaseInput test_case;
    test_case.name = name;
    test_case.row_count = row_count;
    test_case.column_count = column_count;
    test_case.ignore_index = ignore_index;
    test_case.logits.resize(static_cast<std::size_t>(row_count * column_count));
    test_case.labels.resize(static_cast<std::size_t>(row_count));

    std::uint64_t state = seed;
    for (float& value : test_case.logits) {
        value = generate_logit(state);
    }
    for (std::int64_t row = 0; row < row_count; ++row) {
        if (include_ignored_rows
            && ((row_count >= 3 && (row == 0 || row == row_count / 2 || row == row_count - 1))
                || (row_count == 2 && row == 0))) {
            // Leave at least one valid row.
            if (row_count > 1 && !(row == row_count - 1 && row_count == 2)) {
                test_case.labels[static_cast<std::size_t>(row)] = ignore_index;
                continue;
            }
        }
        std::int32_t label = static_cast<std::int32_t>(
            splitmix64_next(state) % static_cast<std::uint64_t>(column_count)
        );
        if (label == ignore_index) {
            label = static_cast<std::int32_t>((label + 1) % column_count);
        }
        test_case.labels[static_cast<std::size_t>(row)] = label;
    }
    // Guarantee at least one valid row even on small shapes where the ignored
    // row positions above cover every index.
    bool has_valid = false;
    for (std::int32_t label : test_case.labels) {
        if (label != ignore_index) {
            has_valid = true;
            break;
        }
    }
    if (!has_valid) {
        test_case.labels[0] = 0;
    }
    return test_case;
}

void run_case_for_variant(
    cross_entropy::test::TestRunner& runner,
    const CaseInput& test_case,
    cross_entropy::KernelVariant variant,
    cross_entropy::CudaStream& stream
) {
    using cross_entropy::DeviceBuffer;
    using cross_entropy::ForwardOptions;
    using cross_entropy::dispatch_forward;
    using cross_entropy::kernel_variant_name;
    using cross_entropy::test::CpuReferenceResult;
    using cross_entropy::test::compute_cpu_reference;

    const CpuReferenceResult reference = compute_cpu_reference(
        test_case.logits,
        test_case.labels,
        test_case.row_count,
        test_case.column_count,
        test_case.ignore_index
    );

    DeviceBuffer<float> device_logits(test_case.logits.size());
    DeviceBuffer<std::int32_t> device_labels(test_case.labels.size());
    DeviceBuffer<float> device_losses(static_cast<std::size_t>(test_case.row_count));

    // Pre-fill device output with a non-zero sentinel so ignored rows must
    // explicitly overwrite it with +0.0f.
    const std::vector<float> sentinel(
        static_cast<std::size_t>(test_case.row_count),
        -777.0f
    );
    device_logits.copy_from_host_async(
        test_case.logits.data(),
        test_case.logits.size(),
        stream.get()
    );
    device_labels.copy_from_host_async(
        test_case.labels.data(),
        test_case.labels.size(),
        stream.get()
    );
    device_losses.copy_from_host_async(
        sentinel.data(),
        sentinel.size(),
        stream.get()
    );

    ForwardOptions options;
    options.variant = variant;
    options.row_count = test_case.row_count;
    options.column_count = test_case.column_count;
    options.device_logits = device_logits.data();
    options.device_labels = device_labels.data();
    options.device_row_losses = device_losses.data();
    options.ignore_index = test_case.ignore_index;
    options.stream = stream.get();
    (void)dispatch_forward(options);

    std::vector<float> actual_losses(static_cast<std::size_t>(test_case.row_count), -999.0f);
    device_losses.copy_to_host_async(
        actual_losses.data(),
        actual_losses.size(),
        stream.get()
    );
    stream.synchronize();

    double max_abs_error = 0.0;
    double valid_sum = 0.0;
    std::int64_t valid_count = 0;
    double max_ref_loss_abs = 0.0;

    for (std::int64_t row = 0; row < test_case.row_count; ++row) {
        const std::size_t idx = static_cast<std::size_t>(row);
        const float actual = actual_losses[idx];
        if (test_case.labels[idx] == test_case.ignore_index) {
            CES_EXPECT_EQ(runner, actual, 0.0f);
            CES_EXPECT_TRUE(runner, !std::signbit(actual));
            continue;
        }
        const double expected = reference.row_losses[idx];
        const double tolerance =
            combined_allowance(variant, test_case.column_count, expected);
        const double abs_error = std::abs(static_cast<double>(actual) - expected);
        if (abs_error > max_abs_error) {
            max_abs_error = abs_error;
        }
        if (std::abs(expected) > max_ref_loss_abs) {
            max_ref_loss_abs = std::abs(expected);
        }
        CES_EXPECT_NEAR(
            runner,
            static_cast<double>(actual),
            expected,
            tolerance,
            "docs/numerical-analysis.md combined_allowance"
        );
        valid_sum += static_cast<double>(actual);
        ++valid_count;
    }

    CES_EXPECT_EQ(runner, valid_count, reference.valid_row_count);
    const double actual_mean = valid_sum / static_cast<double>(valid_count);
    const double mean_tolerance =
        combined_allowance(variant, test_case.column_count, reference.mean_loss);
    CES_EXPECT_NEAR(
        runner,
        actual_mean,
        reference.mean_loss,
        mean_tolerance,
        "docs/numerical-analysis.md mean combined_allowance"
    );

    const std::string_view vname = kernel_variant_name(variant);
    std::printf(
        "[INFO] variant=%.*s case=%s shape=%lldx%lld max_abs_error=%.6e mean_abs_error=%.6e bound=%.6e\n",
        static_cast<int>(vname.size()),
        vname.data(),
        test_case.name.c_str(),
        static_cast<long long>(test_case.row_count),
        static_cast<long long>(test_case.column_count),
        max_abs_error,
        std::abs(actual_mean - reference.mean_loss),
        combined_allowance(variant, test_case.column_count, max_ref_loss_abs)
    );
}

std::vector<CaseInput> build_cases() {
    std::vector<CaseInput> cases;
    cases.push_back(make_random_case("shape_1x1", 1, 1, 101, -100, false));
    cases.push_back(make_random_case("shape_1x7", 1, 7, 102, -100, false));
    cases.push_back(make_random_case("shape_7x13_ignored", 7, 13, 103, -100, true));
    cases.push_back(make_random_case("shape_13x17_ignored", 13, 17, 104, -100, true));
    cases.push_back(make_random_case("shape_5x257_ignored", 5, 257, 105, -100, true));
    cases.push_back(make_random_case("shape_16x4099_ignored", 16, 4099, 106, -100, true));

    // Multi-row single-column case with an ignored row.
    CaseInput one_col;
    one_col.name = "one_column_multi_row";
    one_col.row_count = 3;
    one_col.column_count = 1;
    one_col.ignore_index = -100;
    one_col.logits = {-5.0f, 12.5f, 0.0f};
    one_col.labels = {0, -100, 0};
    cases.push_back(one_col);

    // -0.0 and subnormal finite logits.
    CaseInput subnormals;
    subnormals.name = "neg_zero_and_subnormals";
    subnormals.row_count = 3;
    subnormals.column_count = 5;
    subnormals.ignore_index = -100;
    const float tiny = std::numeric_limits<float>::denorm_min();
    subnormals.logits = {
        -0.0f, 0.0f, tiny, -tiny, 1.0e-42f,
        -0.0f, -tiny, -0.0f, tiny, 0.0f,
        tiny, 2.0f * tiny, -2.0f * tiny, -0.0f, 3.0f * tiny,
    };
    subnormals.labels = {0, 2, -100};
    cases.push_back(subnormals);

    // Large positive and negative finite offsets and extreme row spread.
    CaseInput offsets;
    offsets.name = "large_finite_offsets";
    offsets.row_count = 4;
    offsets.column_count = 4;
    offsets.ignore_index = -100;
    offsets.logits = {
        1.0e6f, 1.0e6f + 1.0f, 1.0e6f - 1.0f, 1.0e6f,
        -1.0e6f, -1.0e6f + 2.0f, -1.0e6f - 2.0f, -1.0e6f,
        -500.0f, 500.0f, 499.0f, -100.0f,
        3.0f, 3.0f, 3.0f, 3.0f,
    };
    offsets.labels = {1, 2, 0, 3};
    cases.push_back(offsets);

    // In-range non-negative ignore_index (2) mixed with valid labels at edges.
    CaseInput in_range_ignore;
    in_range_ignore.name = "in_range_ignore_index";
    in_range_ignore.row_count = 4;
    in_range_ignore.column_count = 5;
    in_range_ignore.ignore_index = 2;
    in_range_ignore.logits = {
        0.1f, -0.2f, 5.0f, 0.4f, -0.5f,
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
        -1.0f, -2.0f, -3.0f, -4.0f, -5.0f,
        2.0f, 0.5f, -1.5f, 1.5f, -0.5f,
    };
    in_range_ignore.labels = {0, 2, 4, 2};
    cases.push_back(in_range_ignore);

    return cases;
}

}  // namespace

int main() {
    cross_entropy::test::TestRunner runner("forward_kernels_test");
    try {
        const int device_count = cross_entropy::get_cuda_device_count();
        CES_EXPECT_TRUE(runner, device_count > 0);
        if (device_count <= 0) {
            return runner.finish();
        }
        cross_entropy::set_cuda_device(0);
        cross_entropy::CudaStream stream;

        const std::vector<CaseInput> cases = build_cases();
        const std::vector<cross_entropy::KernelVariant> variants = {
            cross_entropy::KernelVariant::naive,
            cross_entropy::KernelVariant::block_two_pass,
            cross_entropy::KernelVariant::block_online,
        };
        for (const cross_entropy::KernelVariant variant : variants) {
            for (const CaseInput& test_case : cases) {
                run_case_for_variant(runner, test_case, variant, stream);
            }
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
