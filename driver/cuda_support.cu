#include "driver/cuda_support.hpp"

#include <sstream>
#include <string>

#include "driver/errors.hpp"

namespace cross_entropy {

namespace {

std::string build_cuda_error_context(
    cudaError_t status,
    std::string_view context
) {
    std::ostringstream message;
    if (!context.empty()) {
        message << context << "; ";
    }
    const char* error_name = cudaGetErrorName(status);
    const char* error_text = cudaGetErrorString(status);
    message << "cuda_error_code=" << static_cast<int>(status)
            << " name=" << (error_name != nullptr ? error_name : "unknown")
            << " detail=" << (error_text != nullptr ? error_text : "unknown");
    return message.str();
}

}  // namespace

void throw_if_cuda_error(
    cudaError_t status,
    std::string_view operation,
    std::string_view context
) {
    if (status == cudaSuccess) {
        return;
    }
    throw CrossEntropyError(
        ErrorCode::cuda_error,
        std::string(operation),
        build_cuda_error_context(status, context)
    );
}

void check_cuda_launch(
    std::string_view operation,
    std::string_view context
) {
    throw_if_cuda_error(cudaGetLastError(), operation, context);
}

int get_cuda_device_count() {
    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    throw_if_cuda_error(
        status,
        "get_cuda_device_count",
        "failed to query CUDA device count"
    );
    return device_count;
}

int get_cuda_device() {
    int device_index = -1;
    const cudaError_t status = cudaGetDevice(&device_index);
    throw_if_cuda_error(
        status,
        "get_cuda_device",
        "failed to query active CUDA device"
    );
    return device_index;
}

void set_cuda_device(int device_index) {
    const int device_count = get_cuda_device_count();
    if (device_count <= 0) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "set_cuda_device",
            "no CUDA devices are available"
        );
    }
    if (device_index < 0 || device_index >= device_count) {
        std::ostringstream context;
        context << "device_index=" << device_index
                << " out of range [0, " << device_count << ")";
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "set_cuda_device",
            context.str()
        );
    }
    std::ostringstream context;
    context << "device_index=" << device_index;
    throw_if_cuda_error(
        cudaSetDevice(device_index),
        "set_cuda_device",
        context.str()
    );
}

CudaDeviceInfo query_cuda_device(int device_index) {
    const int device_count = get_cuda_device_count();
    if (device_count <= 0) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "query_cuda_device",
            "no CUDA devices are available"
        );
    }
    if (device_index < 0 || device_index >= device_count) {
        std::ostringstream context;
        context << "device_index=" << device_index
                << " out of range [0, " << device_count << ")";
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "query_cuda_device",
            context.str()
        );
    }

    cudaDeviceProp properties{};
    std::ostringstream context;
    context << "device_index=" << device_index;
    throw_if_cuda_error(
        cudaGetDeviceProperties(&properties, device_index),
        "query_cuda_device",
        context.str()
    );

    int driver_version = 0;
    throw_if_cuda_error(
        cudaDriverGetVersion(&driver_version),
        "query_cuda_device",
        "cudaDriverGetVersion failed"
    );

    int runtime_version = 0;
    throw_if_cuda_error(
        cudaRuntimeGetVersion(&runtime_version),
        "query_cuda_device",
        "cudaRuntimeGetVersion failed"
    );

    CudaDeviceInfo info;
    info.device_index = device_index;
    info.name = properties.name;
    info.compute_major = properties.major;
    info.compute_minor = properties.minor;
    info.total_global_memory_bytes = properties.totalGlobalMem;
    info.multiprocessor_count = properties.multiProcessorCount;
    info.warp_size = properties.warpSize;
    info.driver_version = driver_version;
    info.runtime_version = runtime_version;
    return info;
}

CudaStream::CudaStream(unsigned int flags) {
    std::ostringstream context;
    context << "flags=" << flags;
    throw_if_cuda_error(
        cudaStreamCreateWithFlags(&stream_, flags),
        "CudaStream::create",
        context.str()
    );
}

CudaStream::~CudaStream() noexcept {
    reset();
}

CudaStream::CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) {
    other.stream_ = nullptr;
}

CudaStream& CudaStream::operator=(CudaStream&& other) noexcept {
    if (this != &other) {
        reset();
        stream_ = other.stream_;
        other.stream_ = nullptr;
    }
    return *this;
}

cudaStream_t CudaStream::get() const noexcept {
    return stream_;
}

bool CudaStream::valid() const noexcept {
    return stream_ != nullptr;
}

void CudaStream::synchronize() const {
    if (stream_ == nullptr) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "CudaStream::synchronize",
            "cannot synchronize a moved-from or null stream"
        );
    }
    throw_if_cuda_error(
        cudaStreamSynchronize(stream_),
        "CudaStream::synchronize",
        "cudaStreamSynchronize failed"
    );
}

void CudaStream::reset() noexcept {
    if (stream_ != nullptr) {
        (void)cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

CudaEvent::CudaEvent(unsigned int flags) {
    std::ostringstream context;
    context << "flags=" << flags;
    throw_if_cuda_error(
        cudaEventCreateWithFlags(&event_, flags),
        "CudaEvent::create",
        context.str()
    );
}

CudaEvent::~CudaEvent() noexcept {
    reset();
}

CudaEvent::CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) {
    other.event_ = nullptr;
}

CudaEvent& CudaEvent::operator=(CudaEvent&& other) noexcept {
    if (this != &other) {
        reset();
        event_ = other.event_;
        other.event_ = nullptr;
    }
    return *this;
}

cudaEvent_t CudaEvent::get() const noexcept {
    return event_;
}

bool CudaEvent::valid() const noexcept {
    return event_ != nullptr;
}

void CudaEvent::record(cudaStream_t stream) const {
    if (event_ == nullptr) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "CudaEvent::record",
            "cannot record a moved-from or null event"
        );
    }
    throw_if_cuda_error(
        cudaEventRecord(event_, stream),
        "CudaEvent::record",
        "cudaEventRecord failed"
    );
}

void CudaEvent::synchronize() const {
    if (event_ == nullptr) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "CudaEvent::synchronize",
            "cannot synchronize a moved-from or null event"
        );
    }
    throw_if_cuda_error(
        cudaEventSynchronize(event_),
        "CudaEvent::synchronize",
        "cudaEventSynchronize failed"
    );
}

void CudaEvent::reset() noexcept {
    if (event_ != nullptr) {
        (void)cudaEventDestroy(event_);
        event_ = nullptr;
    }
}

float CudaEvent::elapsed_milliseconds(
    const CudaEvent& start_event,
    const CudaEvent& stop_event
) {
    if (start_event.event_ == nullptr || stop_event.event_ == nullptr) {
        throw CrossEntropyError(
            ErrorCode::cuda_error,
            "CudaEvent::elapsed_milliseconds",
            "start_event and stop_event must both be valid"
        );
    }
    float elapsed_ms = 0.0f;
    throw_if_cuda_error(
        cudaEventElapsedTime(&elapsed_ms, start_event.event_, stop_event.event_),
        "CudaEvent::elapsed_milliseconds",
        "cudaEventElapsedTime failed"
    );
    return elapsed_ms;
}

}  // namespace cross_entropy
