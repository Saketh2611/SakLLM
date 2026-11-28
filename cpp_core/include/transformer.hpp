#ifndef LLM_TRANSFORMER_HPP
#define LLM_TRANSFORMER_HPP

#include "kv_cache.hpp"
#include "llm_c_api.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

class LlamaModel {
public:
    explicit LlamaModel(const llm_config_t& config);

    int32_t bind_weight(const char* tensor_name, const float* data,
                        size_t num_elements);
    int32_t finalize();
    int32_t forward_step(int32_t seq_id, int32_t token_id, int32_t pos,
                         float* out_logits);
    int32_t forward_prefill(const int32_t* token_ids, int32_t count,
                            int32_t start_pos, int32_t seq_id,
                            float* out_logits);

    KVCache& kv_cache();

private:
    llm_config_t config_;
    std::unordered_map<std::string, const float*> weights_;
    std::unordered_map<std::string, size_t> weight_sizes_;
    KVCache kv_cache_;
    bool finalized_;

    const float* weight(const std::string& name) const;
};

}

#endif
