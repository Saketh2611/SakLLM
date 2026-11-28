#include "sampler.hpp"

namespace llm {

int32_t sample_argmax(const float* logits, int32_t vocab_size) {
    if (vocab_size <= 0) {
        return -1;
    }
    int32_t best = 0;
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

} // namespace llm
