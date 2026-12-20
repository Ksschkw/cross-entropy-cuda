#pragma once

#include <optional>
#include <string_view>

namespace cross_entropy {

enum class KernelVariant {
    naive,
    block_two_pass,
    block_online,
};

inline std::string_view kernel_variant_name(KernelVariant variant) noexcept {
    switch (variant) {
        case KernelVariant::naive:
            return "naive";
        case KernelVariant::block_two_pass:
            return "block_two_pass";
        case KernelVariant::block_online:
            return "block_online";
    }
    return "unknown";
}

inline std::optional<KernelVariant> parse_kernel_variant(
    std::string_view name
) noexcept {
    if (name == "naive") {
        return KernelVariant::naive;
    }
    if (name == "block_two_pass") {
        return KernelVariant::block_two_pass;
    }
    if (name == "block_online") {
        return KernelVariant::block_online;
    }
    return std::nullopt;
}

}  // namespace cross_entropy
