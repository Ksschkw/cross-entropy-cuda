#include "kernels/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <math_constants.h>

namespace cross_entropy::kernels {

namespace {

constexpr unsigned int full_warp_mask = 0xffffffffu;

struct OnlineLogSumExp {
    float maximum;
    float sum_exp;
};

__device__ __forceinline__ OnlineLogSumExp empty_online_state() {
    return {-CUDART_INF_F, 0.0f};
}

__device__ __forceinline__ OnlineLogSumExp online_update(
    OnlineLogSumExp current,
    float logit
) {
    if (current.sum_exp == 0.0f) {
        return {logit, 1.0f};
    }
    if (logit > current.maximum) {
        return {logit, current.sum_exp * expf(current.maximum - logit) + 1.0f};
    }
    return {current.maximum, current.sum_exp + expf(logit - current.maximum)};
}

__device__ __forceinline__ OnlineLogSumExp online_combine(
    OnlineLogSumExp left,
    OnlineLogSumExp right
) {
    if (left.sum_exp == 0.0f) {
        return right;
    }
    if (right.sum_exp == 0.0f) {
        return left;
    }
    if (left.maximum >= right.maximum) {
        return {
            left.maximum,
            left.sum_exp + right.sum_exp * expf(right.maximum - left.maximum)
        };
    }
    return {
        right.maximum,
        right.sum_exp + left.sum_exp * expf(left.maximum - right.maximum)
    };
}

__device__ __forceinline__ float warp_reduce_max(float current) {
    for (int offset = warp_size_threads / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(full_warp_mask, current, offset);
        if (other > current) {
            current = other;
        }
    }
    return current;
}

__device__ __forceinline__ float warp_reduce_sum(float current) {
    for (int offset = warp_size_threads / 2; offset > 0; offset >>= 1) {
        current += __shfl_down_sync(full_warp_mask, current, offset);
    }
    return current;
}

__device__ __forceinline__ OnlineLogSumExp warp_reduce_online(
    OnlineLogSumExp current
) {
    for (int offset = warp_size_threads / 2; offset > 0; offset >>= 1) {
        OnlineLogSumExp other;
        other.maximum = __shfl_down_sync(full_warp_mask, current.maximum, offset);
        other.sum_exp = __shfl_down_sync(full_warp_mask, current.sum_exp, offset);
        current = online_combine(current, other);
    }
    return current;
}

__device__ __forceinline__ float finalize_loss(
    float row_maximum,
    float row_sum_exp,
    float target_logit
) {
    // Subtract target_logit from row_maximum before adding logf(row_sum_exp)
    // to prevent catastrophic cancellation when row logits carry a large
    // finite offset.
    return (row_maximum - target_logit) + logf(row_sum_exp);
}

}  // namespace

__global__ void naive_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x)
            * static_cast<std::int64_t>(blockDim.x)
        + static_cast<std::int64_t>(threadIdx.x);
    if (row >= row_count) {
        return;
    }

    const std::int32_t label = labels[row];
    if (label == ignore_index) {
        row_losses[row] = 0.0f;
        return;
    }

    const float* row_logits = logits + row * column_count;
    OnlineLogSumExp running = empty_online_state();
    for (std::int64_t column = 0; column < column_count; ++column) {
        running = online_update(running, row_logits[column]);
    }
    row_losses[row] = finalize_loss(
        running.maximum,
        running.sum_exp,
        row_logits[static_cast<std::int64_t>(label)]
    );
}

__global__ void block_two_pass_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= row_count) {
        return;
    }

    const int thread_index = static_cast<int>(threadIdx.x);
    const std::int32_t label = labels[row];
    if (label == ignore_index) {
        if (thread_index == 0) {
            row_losses[row] = 0.0f;
        }
        return;
    }

    const int warp_index = thread_index / warp_size_threads;
    const int lane_index = thread_index % warp_size_threads;
    const int warp_count =
        (static_cast<int>(blockDim.x) + warp_size_threads - 1)
        / warp_size_threads;
    const float* row_logits = logits + row * column_count;

    // Pass 1: find row maximum across all columns with a fixed warp-then-block
    // reduction order.
    float thread_maximum = -CUDART_INF_F;
    for (std::int64_t column = thread_index;
         column < column_count;
         column += static_cast<std::int64_t>(blockDim.x)) {
        const float value = row_logits[column];
        if (value > thread_maximum) {
            thread_maximum = value;
        }
    }

    thread_maximum = warp_reduce_max(thread_maximum);

    __shared__ float warp_maxima[max_warps_per_block];
    __shared__ float shared_row_maximum;
    if (lane_index == 0) {
        warp_maxima[warp_index] = thread_maximum;
    }
    __syncthreads();

    if (thread_index == 0) {
        float row_maximum = warp_maxima[0];
        for (int index = 1; index < warp_count; ++index) {
            if (warp_maxima[index] > row_maximum) {
                row_maximum = warp_maxima[index];
            }
        }
        shared_row_maximum = row_maximum;
    }
    __syncthreads();

    // Pass 2: sum exp(logit - row_maximum) in fixed warp-index order.
    const float row_maximum = shared_row_maximum;
    float thread_sum = 0.0f;
    for (std::int64_t column = thread_index;
         column < column_count;
         column += static_cast<std::int64_t>(blockDim.x)) {
        thread_sum += expf(row_logits[column] - row_maximum);
    }

    thread_sum = warp_reduce_sum(thread_sum);

    __shared__ float warp_sums[max_warps_per_block];
    if (lane_index == 0) {
        warp_sums[warp_index] = thread_sum;
    }
    __syncthreads();

    if (thread_index == 0) {
        float row_sum = warp_sums[0];
        for (int index = 1; index < warp_count; ++index) {
            row_sum += warp_sums[index];
        }
        row_losses[row] = finalize_loss(
            row_maximum,
            row_sum,
            row_logits[static_cast<std::int64_t>(label)]
        );
    }
}

__global__ void block_online_forward_kernel(
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= row_count) {
        return;
    }

    const int thread_index = static_cast<int>(threadIdx.x);
    const std::int32_t label = labels[row];
    if (label == ignore_index) {
        if (thread_index == 0) {
            row_losses[row] = 0.0f;
        }
        return;
    }

    const int warp_index = thread_index / warp_size_threads;
    const int lane_index = thread_index % warp_size_threads;
    const int warp_count =
        (static_cast<int>(blockDim.x) + warp_size_threads - 1)
        / warp_size_threads;
    const float* row_logits = logits + row * column_count;

    // Single pass: each thread builds an online (max, sum_exp) state, warps
    // reduce via shuffle, and thread 0 merges warp states in ascending warp
    // index order.
    OnlineLogSumExp thread_state = empty_online_state();
    for (std::int64_t column = thread_index;
         column < column_count;
         column += static_cast<std::int64_t>(blockDim.x)) {
        thread_state = online_update(thread_state, row_logits[column]);
    }

    thread_state = warp_reduce_online(thread_state);

    __shared__ OnlineLogSumExp warp_states[max_warps_per_block];
    if (lane_index == 0) {
        warp_states[warp_index] = thread_state;
    }
    __syncthreads();

    if (thread_index == 0) {
        OnlineLogSumExp row_state = warp_states[0];
        for (int index = 1; index < warp_count; ++index) {
            row_state = online_combine(row_state, warp_states[index]);
        }
        row_losses[row] = finalize_loss(
            row_state.maximum,
            row_state.sum_exp,
            row_logits[static_cast<std::int64_t>(label)]
        );
    }
}

void launch_naive_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    naive_forward_kernel<<<grid_dim, block_dim, 0, stream>>>(
        logits,
        labels,
        row_losses,
        row_count,
        column_count,
        ignore_index
    );
}

void launch_block_two_pass_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    block_two_pass_forward_kernel<<<grid_dim, block_dim, 0, stream>>>(
        logits,
        labels,
        row_losses,
        row_count,
        column_count,
        ignore_index
    );
}

void launch_block_online_forward_kernel(
    dim3 grid_dim,
    dim3 block_dim,
    cudaStream_t stream,
    const float* logits,
    const std::int32_t* labels,
    float* row_losses,
    std::int64_t row_count,
    std::int64_t column_count,
    std::int32_t ignore_index
) {
    block_online_forward_kernel<<<grid_dim, block_dim, 0, stream>>>(
        logits,
        labels,
        row_losses,
        row_count,
        column_count,
        ignore_index
    );
}

}  // namespace cross_entropy::kernels
