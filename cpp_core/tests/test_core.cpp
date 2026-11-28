#include "llm_c_api.h"
#include "ops.hpp"
#include "tensor.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {

bool near(float actual, float expected, float tolerance = 1e-5f) {
    return std::fabs(actual - expected) <= tolerance;
}

void test_rmsnorm() {
    const float x[] = {1.0f, 2.0f, 3.0f};
    const float weight[] = {1.0f, 1.0f, 1.0f};
    float out[3];
    llm::rmsnorm(out, x, weight, 3, 0.0f);
    const float scale = 1.0f / std::sqrt((1.0f + 4.0f + 9.0f) / 3.0f);
    assert(near(out[0], 1.0f * scale));
    assert(near(out[1], 2.0f * scale));
    assert(near(out[2], 3.0f * scale));
}

void test_matmul() {
    const float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[] = {5.0f, 6.0f, 7.0f, 8.0f};
    float c[4];
    llm::matmul(a, b, c, 2, 2, 2);
    assert(near(c[0], 19.0f));
    assert(near(c[1], 22.0f));
    assert(near(c[2], 43.0f));
    assert(near(c[3], 50.0f));
}

void test_matmul_nt() {
    const float a[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float b[] = {5.0f, 6.0f, 7.0f, 8.0f};
    float c[4];
    llm::matmul_nt(a, b, c, 2, 2, 2);
    assert(near(c[0], 17.0f));
    assert(near(c[1], 23.0f));
    assert(near(c[2], 39.0f));
    assert(near(c[3], 53.0f));
}

void test_layernorm() {
    const float x[] = {1.0f, 2.0f, 3.0f};
    const float weight[] = {1.0f, 1.0f, 1.0f};
    const float bias[] = {0.1f, 0.2f, 0.3f};
    float out[3];
    llm::layernorm(out, x, weight, bias, 3, 0.0f);
    assert(near(out[0], -1.2247449f + 0.1f));
    assert(near(out[1], 0.0f + 0.2f));
    assert(near(out[2], 1.2247449f + 0.3f));
}

void test_rope_and_softmax() {
    float q[] = {1.0f, 0.0f};
    float k[] = {0.0f, 1.0f};
    llm::rope_inplace(q, k, 0, 2, 10000.0f);
    assert(near(q[0], 1.0f) && near(q[1], 0.0f));
    assert(near(k[0], 0.0f) && near(k[1], 1.0f));

    float probabilities[] = {1.0f, 2.0f};
    llm::softmax_inplace(probabilities, 2);
    const float sum = probabilities[0] + probabilities[1];
    assert(near(sum, 1.0f));
    assert(near(probabilities[0], 0.26894143f));
    assert(near(probabilities[1], 0.73105858f));
}

void test_silu_mul() {
    const float gate[] = {0.0f, 1.0f};
    const float up[] = {2.0f, 3.0f};
    float out[2];
    llm::silu_mul(gate, up, out, 2);
    assert(near(out[0], 0.0f));
    assert(near(out[1], 2.1931754f));
}

void test_arena_alignment() {
    llm::ArenaAllocator arena(1024);
    assert(reinterpret_cast<std::uintptr_t>(arena.allocate(3)) % 64 == 0);
    arena.reset();
    assert(arena.used() == 0);
}

void test_kv_and_tiny_forward() {
    llm_config_t config{};
    config.vocab_size = 8;
    config.d_model = 4;
    config.n_layers = 1;
    config.n_heads = 2;
    config.n_kv_heads = 1;
    config.intermediate_size = 8;
    config.max_seq_len = 16;
    config.rope_theta = 10000.0f;
    config.rms_norm_eps = 1e-6f;

    llm_model_handle model = nullptr;
    assert(llm_model_create(&config, &model) == 0);

    std::vector<float> embedding(static_cast<size_t>(config.vocab_size * config.d_model), 0.0f);
    std::vector<float> norm(static_cast<size_t>(config.d_model), 1.0f);
    std::vector<float> output(static_cast<size_t>(config.vocab_size * config.d_model), 0.0f);
    std::vector<float> attention_norm(static_cast<size_t>(config.d_model), 1.0f);
    std::vector<float> wq(static_cast<size_t>(config.d_model * config.d_model), 0.0f);
    std::vector<float> wk(static_cast<size_t>(config.d_model * (config.d_model / config.n_heads)), 0.0f);
    std::vector<float> wv(static_cast<size_t>(config.d_model * (config.d_model / config.n_heads)), 0.0f);
    std::vector<float> wo(static_cast<size_t>(config.d_model * config.d_model), 0.0f);
    std::vector<float> ffn_norm(static_cast<size_t>(config.d_model), 1.0f);
    std::vector<float> w1(static_cast<size_t>(config.d_model * config.intermediate_size), 0.0f);
    std::vector<float> w2(static_cast<size_t>(config.d_model * config.intermediate_size), 0.0f);
    std::vector<float> w3(static_cast<size_t>(config.d_model * config.intermediate_size), 0.0f);

    assert(llm_model_bind_weight(model, "tok_embeddings.weight", embedding.data(), embedding.size()) == 0);
    assert(llm_model_bind_weight(model, "norm.weight", norm.data(), norm.size()) == 0);
    assert(llm_model_bind_weight(model, "output.weight", output.data(), output.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.attention_norm.weight", attention_norm.data(), attention_norm.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.attention.wq.weight", wq.data(), wq.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.attention.wk.weight", wk.data(), wk.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.attention.wv.weight", wv.data(), wv.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.attention.wo.weight", wo.data(), wo.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.ffn_norm.weight", ffn_norm.data(), ffn_norm.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.feed_forward.w1.weight", w1.data(), w1.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.feed_forward.w2.weight", w2.data(), w2.size()) == 0);
    assert(llm_model_bind_weight(model, "layers.0.feed_forward.w3.weight", w3.data(), w3.size()) == 0);
    assert(llm_model_finalize(model) == 0);

    int32_t seq_id = -1;
    assert(llm_kv_alloc(model, &seq_id) == 0);
    assert(seq_id >= 0);

    std::vector<float> logits(static_cast<size_t>(config.vocab_size), 123.0f);
    assert(llm_forward_step(model, seq_id, 1, 0, logits.data()) == 0);
    for (float value : logits) {
        assert(std::isfinite(value));
        assert(near(value, 0.0f));
    }

    assert(llm_kv_free(model, seq_id) == 0);
    assert(llm_model_destroy(model) == 0);
}

}

int main() {
    const int32_t gpu_available = llm_gpu_available();
    assert(gpu_available == 0 || gpu_available == 1);
    test_rmsnorm();
    test_matmul();
    test_matmul_nt();
    test_layernorm();
    test_rope_and_softmax();
    test_silu_mul();
    test_arena_alignment();
    test_kv_and_tiny_forward();
    return 0;
}
