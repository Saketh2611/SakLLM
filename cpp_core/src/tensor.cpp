#include "tensor.hpp"

#include <new>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <cstdlib>
#endif

namespace llm {

ArenaAllocator::ArenaAllocator(size_t bytes)
    : base_(nullptr), capacity_(bytes), used_(0) {
    if (bytes == 0) {
        return;
    }
#if defined(_WIN32)
    base_ = static_cast<float*>(_aligned_malloc(bytes, 64));
#else
    if (posix_memalign(reinterpret_cast<void**>(&base_), 64, bytes) != 0) {
        base_ = nullptr;
    }
#endif
    if (base_ == nullptr) {
        throw std::bad_alloc();
    }
}

ArenaAllocator::~ArenaAllocator() {
#if defined(_WIN32)
    _aligned_free(base_);
#else
    std::free(base_);
#endif
}

float* ArenaAllocator::allocate(size_t floats) {
    const size_t bytes = floats * sizeof(float);
    const size_t aligned_used = (used_ + 63) & ~size_t{63};
    if (bytes > capacity_ - aligned_used) {
        throw std::bad_alloc();
    }
    float* result = reinterpret_cast<float*>(
        reinterpret_cast<std::byte*>(base_) + aligned_used
    );
    used_ = aligned_used + bytes;
    return result;
}

void ArenaAllocator::reset() {
    used_ = 0;
}

size_t ArenaAllocator::capacity() const {
    return capacity_;
}

size_t ArenaAllocator::used() const {
    return used_;
}

} // namespace llm
