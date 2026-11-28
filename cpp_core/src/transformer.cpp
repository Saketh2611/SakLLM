#include "transformer.hpp"

#include "ops.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

namespace llm {

LlamaModel::LlamaModel(const llm_config_t& config)
    : config_(config),
      kv_cache_(config.n_layers, config.max_seq_len, config.n_kv_heads,
                config.d_model / config.n_heads),
      finalized_(false) {}

const float* LlamaModel::weight(const std::string& name) const {
    const auto found = weights_.find(name);
    return found == weights_.end() ? nullptr : found->second;
}

int32_t LlamaModel::bind_weight(const char* tensor_name, const float* data,
                                size_t num_elements) {
    if (tensor_name == nullptr || data == nullptr || num_elements == 0) {
        return -1;
    }
    weights_[tensor_name] = data;
    weight_sizes_[tensor_name] = num_elements;
    return 0;
}

int32_t LlamaModel::finalize() {
    if (weights_.find("tok_embeddings.weight") == weights_.end() ||
        weights_.find("norm.weight") == weights_.end() ||
        weights_.find("output.weight") == weights_.end()) {
        return -10;
    }
    for (int32_t layer = 0; layer < config_.n_layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        const char* suffixes[] = {
            "attention_norm.weight", "attention.wq.weight",
            "attention.wk.weight", "attention.wv.weight",
            "attention.wo.weight", "ffn_norm.weight",
            "feed_forward.w1.weight", "feed_forward.w2.weight",
            "feed_forward.w3.weight"
        };
        for (const char* suffix : suffixes) {
            if (weights_.find(prefix + suffix) == weights_.end()) {
                return -11;
            }
        }
    }
    finalized_ = true;
    return 0;
}

KVCache& LlamaModel::kv_cache() {
    return kv_cache_;
}

int32_t LlamaModel::forward_step(int32_t seq_id, int32_t token_id, int32_t pos,
                                 float* out_logits) {
    if (!finalized_ || !kv_cache_.valid_slot(seq_id) ||
        pos < 0 || pos >= config_.max_seq_len ||
        token_id < 0 || token_id >= config_.vocab_size ||
        out_logits == nullptr) {
        return -1;
    }

    const int32_t d_model = config_.d_model;
    const int32_t n_heads = config_.n_heads;
    const int32_t n_kv_heads = config_.n_kv_heads;
    const int32_t head_dim = d_model / n_heads;
    if (head_dim <= 0 || d_model % n_heads != 0 ||
        n_heads % n_kv_heads != 0) {
        return -2;
    }

    std::vector<float> x(static_cast<size_t>(d_model));
    std::vector<float> norm(static_cast<size_t>(d_model));
    std::vector<float> q(static_cast<size_t>(n_heads * head_dim));
    std::vector<float> k(static_cast<size_t>(n_kv_heads * head_dim));
    std::vector<float> v(static_cast<size_t>(n_kv_heads * head_dim));
    std::vector<float> attn(static_cast<size_t>(n_heads * head_dim));
    std::vector<float> gate(static_cast<size_t>(config_.intermediate_size));
    std::vector<float> up(static_cast<size_t>(config_.intermediate_size));
    std::vector<float> swiglu(static_cast<size_t>(config_.intermediate_size));

    const float* embedding = weight("tok_embeddings.weight");
    std::memcpy(x.data(), embedding + static_cast<size_t>(token_id) * d_model,
                static_cast<size_t>(d_model) * sizeof(float));
    for (int32_t layer = 0; layer < config_.n_layers; ++layer) {
        const std::string prefix = "layers." + std::to_string(layer) + ".";
        rmsnorm(norm.data(), x.data(),
                weight(prefix + "attention_norm.weight"), d_model,
                config_.rms_norm_eps);

        matmul_nt(norm.data(), weight(prefix + "attention.wq.weight"), q.data(),
                  1, d_model, n_heads * head_dim);
        matmul_nt(norm.data(), weight(prefix + "attention.wk.weight"), k.data(),
                  1, d_model, n_kv_heads * head_dim);
        matmul_nt(norm.data(), weight(prefix + "attention.wv.weight"), v.data(),
                  1, d_model, n_kv_heads * head_dim);

        for (int32_t head = 0; head < n_heads; ++head) {
            rope_inplace(q.data() + head * head_dim, nullptr,
                         pos, head_dim, config_.rope_theta);
        }
        for (int32_t kv_head = 0; kv_head < n_kv_heads; ++kv_head) {
            rope_inplace(nullptr, k.data() + kv_head * head_dim,
                         pos, head_dim, config_.rope_theta);
        }

        for (int32_t kv_head = 0; kv_head < n_kv_heads; ++kv_head) {
            std::memcpy(kv_cache_.key(seq_id, layer, pos, kv_head),
                        k.data() + kv_head * head_dim,
                        static_cast<size_t>(head_dim) * sizeof(float));
            std::memcpy(kv_cache_.value(seq_id, layer, pos, kv_head),
                        v.data() + kv_head * head_dim,
                        static_cast<size_t>(head_dim) * sizeof(float));
        }

        std::fill(attn.begin(), attn.end(), 0.0f);
        const int32_t kv_group = n_heads / n_kv_heads;
        for (int32_t head = 0; head < n_heads; ++head) {
            const int32_t kv_head = head / kv_group;
            std::vector<float> scores(static_cast<size_t>(pos + 1));
            for (int32_t t = 0; t <= pos; ++t) {
                const float* key = kv_cache_.key(seq_id, layer, t, kv_head);
                float dot = 0.0f;
                for (int32_t dim = 0; dim < head_dim; ++dim) {
                    dot += q[head * head_dim + dim] * key[dim];
                }
                scores[static_cast<size_t>(t)] =
                    dot / std::sqrt(static_cast<float>(head_dim));
            }
            softmax_inplace(scores.data(), pos + 1);
            for (int32_t dim = 0; dim < head_dim; ++dim) {
                float weighted = 0.0f;
                for (int32_t t = 0; t <= pos; ++t) {
                    weighted += scores[static_cast<size_t>(t)] *
                        kv_cache_.value(seq_id, layer, t, kv_head)[dim];
                }
                attn[head * head_dim + dim] = weighted;
            }
        }

        std::vector<float> attention_output(static_cast<size_t>(d_model));
        matmul_nt(attn.data(), weight(prefix + "attention.wo.weight"),
                  attention_output.data(), 1, d_model, d_model);
        for (int32_t dim = 0; dim < d_model; ++dim) {
            x[dim] += attention_output[dim];
        }

        rmsnorm(norm.data(), x.data(), weight(prefix + "ffn_norm.weight"),
                d_model, config_.rms_norm_eps);
        matmul_nt(norm.data(), weight(prefix + "feed_forward.w1.weight"),
                  gate.data(), 1, d_model, config_.intermediate_size);
        matmul_nt(norm.data(), weight(prefix + "feed_forward.w3.weight"),
                  up.data(), 1, d_model, config_.intermediate_size);
        silu_mul(gate.data(), up.data(), swiglu.data(), config_.intermediate_size);

        std::vector<float> ffn_output(static_cast<size_t>(d_model));
        matmul_nt(swiglu.data(), weight(prefix + "feed_forward.w2.weight"),
                  ffn_output.data(), 1, config_.intermediate_size, d_model);
        for (int32_t dim = 0; dim < d_model; ++dim) {
            x[dim] += ffn_output[dim];
        }
    }

    rmsnorm(norm.data(), x.data(), weight("norm.weight"), d_model,
            config_.rms_norm_eps);
    matmul_nt(norm.data(), weight("output.weight"), out_logits,
              1, d_model, config_.vocab_size);
    return 0;
}

int32_t LlamaModel::forward_prefill(const int32_t* token_ids, int32_t count,
                                    int32_t start_pos, int32_t seq_id,
                                    float* out_logits) {
    if (token_ids == nullptr || count <= 0 ||
        start_pos < 0 || start_pos + count > config_.max_seq_len) {
        return -1;
    }
    int32_t status = 0;
    for (int32_t index = 0; index < count; ++index) {
        status = forward_step(seq_id, token_ids[index], start_pos + index,
                              out_logits);
        if (status != 0) {
            break;
        }
    }
    return status;
}

} // namespace llm
