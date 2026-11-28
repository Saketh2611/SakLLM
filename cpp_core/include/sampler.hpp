#ifndef LLM_SAMPLER_HPP
#define LLM_SAMPLER_HPP

#include <cstdint>

namespace llm {
int32_t sample_argmax(const float* logits, int32_t vocab_size);
}

#endif
