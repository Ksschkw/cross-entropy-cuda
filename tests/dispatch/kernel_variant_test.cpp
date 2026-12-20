#include <string>
#include <string_view>

#include "dispatch/kernel_variant.hpp"
#include "tests/support/test_harness.hpp"

namespace {

using cross_entropy::KernelVariant;
using cross_entropy::kernel_variant_name;
using cross_entropy::parse_kernel_variant;
using cross_entropy::test::TestRunner;

void test_round_trip_names(TestRunner& runner) {
    CES_EXPECT_EQ(
        runner,
        std::string(kernel_variant_name(KernelVariant::naive)),
        std::string("naive")
    );
    CES_EXPECT_EQ(
        runner,
        std::string(kernel_variant_name(KernelVariant::block_two_pass)),
        std::string("block_two_pass")
    );
    CES_EXPECT_EQ(
        runner,
        std::string(kernel_variant_name(KernelVariant::block_online)),
        std::string("block_online")
    );
    CES_EXPECT_TRUE(runner, parse_kernel_variant("naive") == KernelVariant::naive);
    CES_EXPECT_TRUE(
        runner,
        parse_kernel_variant("block_two_pass") == KernelVariant::block_two_pass
    );
    CES_EXPECT_TRUE(
        runner,
        parse_kernel_variant("block_online") == KernelVariant::block_online
    );
}

void test_unknown_names_are_rejected(TestRunner& runner) {
    CES_EXPECT_TRUE(runner, !parse_kernel_variant("").has_value());
    CES_EXPECT_TRUE(runner, !parse_kernel_variant("Naive").has_value());
    CES_EXPECT_TRUE(runner, !parse_kernel_variant("block_online ").has_value());
    CES_EXPECT_TRUE(runner, !parse_kernel_variant("block_online_vec4").has_value());
}

}  // namespace

int main() {
    TestRunner runner("kernel_variant_test");
    test_round_trip_names(runner);
    test_unknown_names_are_rejected(runner);
    return runner.finish();
}
