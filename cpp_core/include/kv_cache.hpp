#ifndef LLM_KV_CACHE_HPP
#define LLM_KV_CACHE_HPP

#include <cstdint>
#include <vector>

namespace llm {

class KVCache {
public:
    KVCache(int32_t n_layers, int32_t max_seq_len, int32_t n_kv_heads,
            int32_t head_dim, int32_t max_slots = 16);

    int32_t allocate();
    void free(int32_t seq_id);
    void reset(int32_t seq_id);
    bool valid_slot(int32_t seq_id) const;

    float* key(int32_t seq_id, int32_t layer, int32_t pos,
               int32_t kv_head);
    float* value(int32_t seq_id, int32_t layer, int32_t pos,
                 int32_t kv_head);
    const float* key(int32_t seq_id, int32_t layer, int32_t pos,
                     int32_t kv_head) const;
    const float* value(int32_t seq_id, int32_t layer, int32_t pos,
                       int32_t kv_head) const;

private:
    int32_t n_layers_;
    int32_t max_seq_len_;
    int32_t n_kv_heads_;
    int32_t head_dim_;
    int32_t max_slots_;
    std::vector<uint8_t> occupied_;
    std::vector<float> keys_;
    std::vector<float> values_;

    size_t offset(int32_t seq_id, int32_t layer, int32_t pos,
                  int32_t kv_head) const;
};

}

#endif
