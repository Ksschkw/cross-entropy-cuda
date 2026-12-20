#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include <cuda_runtime.h>

namespace cross_entropy {

struct CudaDeviceInfo {
    int device_index = -1;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    std::size_t total_global_memory_bytes = 0;
    int multiprocessor_count = 0;
    int warp_size = 0;
    int driver_version = 0;
    int runtime_version = 0;
};

// Throws CrossEntropyError(ErrorCode::cuda_error) with CUDA error name,
// description, operation name, and optional context when status != cudaSuccess.
void throw_if_cuda_error(
    cudaError_t status,
    std::string_view operation,
    std::string_view context = {}
);

// Checks cudaGetLastError() after a kernel launch and throws on error.
void check_cuda_launch(
    std::string_view operation,
    std::string_view context = {}
);

int get_cuda_device_count();
int get_cuda_device();
void set_cuda_device(int device_index);

// Queries device properties plus CUDA driver and runtime versions for the
// specified device index. Throws CrossEntropyError(ErrorCode::cuda_error) if
// no device exists or the index is out of range.
CudaDeviceInfo query_cuda_device(int device_index);

// Move-only RAII owner for a created CUDA stream.
// Copying is deleted. Destroyed automatically on scope exit without throwing.
class CudaStream {
public:
    explicit CudaStream(unsigned int flags = cudaStreamDefault);
    ~CudaStream() noexcept;

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    CudaStream(CudaStream&& other) noexcept;
    CudaStream& operator=(CudaStream&& other) noexcept;

    cudaStream_t get() const noexcept;
    bool valid() const noexcept;
    void synchronize() const;
    void reset() noexcept;

private:
    cudaStream_t stream_ = nullptr;
};

// Move-only RAII owner for a created CUDA event.
// Copying is deleted. Destroyed automatically on scope exit without throwing.
class CudaEvent {
public:
    explicit CudaEvent(unsigned int flags = cudaEventDefault);
    ~CudaEvent() noexcept;

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    CudaEvent(CudaEvent&& other) noexcept;
    CudaEvent& operator=(CudaEvent&& other) noexcept;

    cudaEvent_t get() const noexcept;
    bool valid() const noexcept;
    void record(cudaStream_t stream = nullptr) const;
    void synchronize() const;
    void reset() noexcept;

    // Returns elapsed time in milliseconds between two recorded events.
    static float elapsed_milliseconds(
        const CudaEvent& start_event,
        const CudaEvent& stop_event
    );

private:
    cudaEvent_t event_ = nullptr;
};

}  // namespace cross_entropy
