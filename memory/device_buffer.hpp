#pragma once

#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>

#include <cuda_runtime.h>

#include "driver/cuda_support.hpp"
#include "driver/errors.hpp"

namespace cross_entropy {

// Typed, move-only owner for a cudaMalloc device allocation.
// Copying is deleted. Freed automatically in the destructor without throwing.
// Transfers validate pointer non-nullness and element count against capacity.
template <typename T>
class DeviceBuffer {
    static_assert(
        std::is_trivially_copyable_v<T>,
        "DeviceBuffer requires a trivially copyable element type"
    );

public:
    DeviceBuffer() noexcept = default;

    explicit DeviceBuffer(std::size_t element_count) {
        allocate(element_count);
    }

    ~DeviceBuffer() noexcept {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : device_pointer_(other.device_pointer_),
          element_count_(other.element_count_) {
        other.device_pointer_ = nullptr;
        other.element_count_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            device_pointer_ = other.device_pointer_;
            element_count_ = other.element_count_;
            other.device_pointer_ = nullptr;
            other.element_count_ = 0;
        }
        return *this;
    }

    static std::size_t checked_byte_size(std::size_t element_count) {
        if (element_count
            > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            std::ostringstream context;
            context << "element_count=" << element_count
                    << " * element_size_bytes=" << sizeof(T)
                    << " overflows size_t";
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                "DeviceBuffer::checked_byte_size",
                context.str()
            );
        }
        return element_count * sizeof(T);
    }

    void reset() noexcept {
        if (device_pointer_ != nullptr) {
            (void)cudaFree(device_pointer_);
            device_pointer_ = nullptr;
        }
        element_count_ = 0;
    }

    T* data() noexcept {
        return device_pointer_;
    }

    const T* data() const noexcept {
        return device_pointer_;
    }

    std::size_t size() const noexcept {
        return element_count_;
    }

    std::size_t size_bytes() const noexcept {
        return element_count_ * sizeof(T);
    }

    bool empty() const noexcept {
        return element_count_ == 0;
    }

    void copy_from_host(const T* host_source, std::size_t count) {
        validate_transfer("DeviceBuffer::copy_from_host", host_source, count);
        if (count == 0) {
            return;
        }
        const std::size_t copy_bytes = checked_byte_size(count);
        std::ostringstream context;
        context << "element_count=" << count << " size_bytes=" << copy_bytes;
        throw_if_cuda_error(
            cudaMemcpy(
                device_pointer_,
                host_source,
                copy_bytes,
                cudaMemcpyHostToDevice
            ),
            "DeviceBuffer::copy_from_host",
            context.str()
        );
    }

    void copy_from_host_async(
        const T* host_source,
        std::size_t count,
        cudaStream_t stream
    ) {
        validate_transfer(
            "DeviceBuffer::copy_from_host_async",
            host_source,
            count
        );
        if (count == 0) {
            return;
        }
        const std::size_t copy_bytes = checked_byte_size(count);
        std::ostringstream context;
        context << "element_count=" << count << " size_bytes=" << copy_bytes;
        throw_if_cuda_error(
            cudaMemcpyAsync(
                device_pointer_,
                host_source,
                copy_bytes,
                cudaMemcpyHostToDevice,
                stream
            ),
            "DeviceBuffer::copy_from_host_async",
            context.str()
        );
    }

    void copy_to_host(T* host_destination, std::size_t count) const {
        validate_transfer("DeviceBuffer::copy_to_host", host_destination, count);
        if (count == 0) {
            return;
        }
        const std::size_t copy_bytes = checked_byte_size(count);
        std::ostringstream context;
        context << "element_count=" << count << " size_bytes=" << copy_bytes;
        throw_if_cuda_error(
            cudaMemcpy(
                host_destination,
                device_pointer_,
                copy_bytes,
                cudaMemcpyDeviceToHost
            ),
            "DeviceBuffer::copy_to_host",
            context.str()
        );
    }

    void copy_to_host_async(
        T* host_destination,
        std::size_t count,
        cudaStream_t stream
    ) const {
        validate_transfer(
            "DeviceBuffer::copy_to_host_async",
            host_destination,
            count
        );
        if (count == 0) {
            return;
        }
        const std::size_t copy_bytes = checked_byte_size(count);
        std::ostringstream context;
        context << "element_count=" << count << " size_bytes=" << copy_bytes;
        throw_if_cuda_error(
            cudaMemcpyAsync(
                host_destination,
                device_pointer_,
                copy_bytes,
                cudaMemcpyDeviceToHost,
                stream
            ),
            "DeviceBuffer::copy_to_host_async",
            context.str()
        );
    }

private:
    void allocate(std::size_t element_count) {
        if (element_count == 0) {
            return;
        }
        const std::size_t allocation_bytes = checked_byte_size(element_count);
        void* raw_pointer = nullptr;
        const cudaError_t status = cudaMalloc(&raw_pointer, allocation_bytes);
        if (status != cudaSuccess) {
            std::ostringstream context;
            context << "element_count=" << element_count
                    << " size_bytes=" << allocation_bytes;
            throw_if_cuda_error(
                status,
                "DeviceBuffer::allocate",
                context.str()
            );
        }
        // Safe: cudaMalloc guarantees alignment suitable for any trivially
        // copyable type supported by the device runtime.
        device_pointer_ = static_cast<T*>(raw_pointer);
        element_count_ = element_count;
    }

    void validate_transfer(
        std::string_view operation,
        const void* host_pointer,
        std::size_t count
    ) const {
        if (count > element_count_) {
            std::ostringstream context;
            context << "requested element_count=" << count
                    << " exceeds buffer capacity=" << element_count_;
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                std::string(operation),
                context.str()
            );
        }
        if (count > 0 && host_pointer == nullptr) {
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                std::string(operation),
                "host pointer must not be null when count > 0"
            );
        }
        if (count > 0 && device_pointer_ == nullptr) {
            throw CrossEntropyError(
                ErrorCode::invalid_argument,
                std::string(operation),
                "device buffer pointer is null"
            );
        }
    }

    T* device_pointer_ = nullptr;
    std::size_t element_count_ = 0;
};

}  // namespace cross_entropy
