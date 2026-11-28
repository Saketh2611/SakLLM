#include "kv_cache.hpp"

#include <algorithm>
#include <limits>

namespace llm {

KVCache::KVCache(int32_t n_layers, int32_t max_seq_len, int32_t n_kv_heads,
                 int32_t head_dim, int32_t max_slots)
    : n_layers_(n_layers),
      max_seq_len_(max_seq_len),
      n_kv_heads_(n_kv_heads),
      head_dim_(head_dim),
      max_slots_(max_slots),
      occupied_(static_cast<size_t>(max_slots), 0),
      keys_(static_cast<size_t>(max_slots) *
            static_cast<size_t>(n_layers) *
            static_cast<size_t>(max_seq_len) *
            static_cast<size_t>(n_kv_heads) *
            static_cast<size_t>(head_dim), 0.0f),
      values_(keys_.size(), 0.0f) {}

int32_t KVCache::allocate() {
    for (int32_t slot = 0; slot < max_slots_; ++slot) {
        if (occupied_[static_cast<size_t>(slot)] == 0) {
            occupied_[static_cast<size_t>(slot)] = 1;
            reset(slot);
            return slot;
        }
    }
    return -1;
}

void KVCache::free(int32_t seq_id) {
    if (valid_slot(seq_id)) {
        occupied_[static_cast<size_t>(seq_id)] = 0;
        reset(seq_id);
    }
}

void KVCache::reset(int32_t seq_id) {
    if (seq_id < 0 || seq_id >= max_slots_) {
        return;
    }
    const size_t slot_span =
        static_cast<size_t>(n_layers_) *
        static_cast<size_t>(max_seq_len_) *
        static_cast<size_t>(n_kv_heads_) *
        static_cast<size_t>(head_dim_);
    const size_t begin = static_cast<size_t>(seq_id) * slot_span;
    std::fill(keys_.begin() + static_cast<std::ptrdiff_t>(begin),
              keys_.begin() + static_cast<std::ptrdiff_t>(begin + slot_span),
              0.0f);
    std::fill(values_.begin() + static_cast<std::ptrdiff_t>(begin),
              values_.begin() + static_cast<std::ptrdiff_t>(begin + slot_span),
              0.0f);
}

bool KVCache::valid_slot(int32_t seq_id) const {
    return seq_id >= 0 && seq_id < max_slots_ &&
           occupied_[static_cast<size_t>(seq_id)] != 0;
}

size_t KVCache::offset(int32_t seq_id, int32_t layer, int32_t pos,
                       int32_t kv_head) const {
    return (static_cast<size_t>(seq_id) *
                static_cast<size_t>(n_layers_) *
                static_cast<size_t>(max_seq_len_) *
                static_cast<size_t>(n_kv_heads_) *
                static_cast<size_t>(head_dim_) +
            static_cast<size_t>(layer) *
                static_cast<size_t>(max_seq_len_) *
                static_cast<size_t>(n_kv_heads_) *
                static_cast<size_t>(head_dim_) +
            static_cast<size_t>(pos) *
                static_cast<size_t>(n_kv_heads_) *
                static_cast<size_t>(head_dim_) +
            static_cast<size_t>(kv_head) *
                static_cast<size_t>(head_dim_));
}

float* KVCache::key(int32_t seq_id, int32_t layer, int32_t pos,
                    int32_t kv_head) {
    return &keys_[offset(seq_id, layer, pos, kv_head)];
}

float* KVCache::value(int32_t seq_id, int32_t layer, int32_t pos,
                      int32_t kv_head) {
    return &values_[offset(seq_id, layer, pos, kv_head)];
}

const float* KVCache::key(int32_t seq_id, int32_t layer, int32_t pos,
                          int32_t kv_head) const {
    return &keys_[offset(seq_id, layer, pos, kv_head)];
}

const float* KVCache::value(int32_t seq_id, int32_t layer, int32_t pos,
                            int32_t kv_head) const {
    return &values_[offset(seq_id, layer, pos, kv_head)];
}

} // namespace llm
