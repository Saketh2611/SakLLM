#ifndef LLM_TENSOR_HPP
#define LLM_TENSOR_HPP

#include <cstddef>
#include <cstdint>
#include <cstdint>

namespace llm {

enum class DType : uint8_t {
    Float32,
};

struct Tensor {
    float* data = nullptr;
    int32_t shape[4] = {};
    int32_t strides[4] = {};
    DType dtype = DType::Float32;
};

class ArenaAllocator {
public:
    explicit ArenaAllocator(size_t bytes);
    ~ArenaAllocator();

    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    float* allocate(size_t floats);
    void reset();
    size_t capacity() const;
    size_t used() const;

private:
    float* base_;
    size_t capacity_;
    size_t used_;
};

} // namespace llm

#endif
