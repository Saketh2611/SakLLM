#include "llm_c_api.h"

#include "sampler.hpp"
#include "transformer.hpp"

#ifdef LLM_ENABLE_CUDA
#include "cuda_backend.hpp"
#endif

#include <cmath>
#include <memory>
#include <new>
#include <exception>

struct llm_model_t {
    llm_config_t config;
    std::unique_ptr<llm::LlamaModel> llama;
};

extern "C" {

LLM_CORE_API int32_t llm_model_create(const llm_config_t* cfg, llm_model_handle* out_model) {
    if (cfg == nullptr || out_model == nullptr) {
        return -1;
    }
    if (cfg->vocab_size <= 0 || cfg->d_model <= 0 || cfg->n_layers < 0 ||
        cfg->n_heads <= 0 || cfg->n_kv_heads <= 0 || cfg->intermediate_size <= 0 ||
        cfg->max_seq_len <= 0 || !std::isfinite(cfg->rope_theta) ||
        !std::isfinite(cfg->rms_norm_eps)) {
        return -2;
    }
    try {
        llm_model_t* model = new llm_model_t;
        model->config = *cfg;
        model->llama = std::make_unique<llm::LlamaModel>(*cfg);
        *out_model = model;
        return 0;
    } catch (const std::bad_alloc&) {
        return -3;
    }
}

LLM_CORE_API int32_t llm_model_bind_weight(
    llm_model_handle model,
    const char* tensor_name,
    const float* data,
    size_t num_elements
) {
    if (model == nullptr) {
        return -1;
    }
    return model->llama->bind_weight(tensor_name, data, num_elements);
}

LLM_CORE_API int32_t llm_model_finalize(llm_model_handle model) {
    return model == nullptr ? -1 : model->llama->finalize();
}

LLM_CORE_API int32_t llm_kv_alloc(llm_model_handle model, int32_t* out_seq_id) {
    if (model == nullptr || out_seq_id == nullptr) {
        return -1;
    }
    *out_seq_id = model->llama->kv_cache().allocate();
    if (*out_seq_id < 0) {
        return -2;
    }
    return 0;
}

LLM_CORE_API int32_t llm_kv_free(llm_model_handle model, int32_t seq_id) {
    if (model == nullptr) {
        return -1;
    }
    model->llama->kv_cache().free(seq_id);
    return 0;
}

LLM_CORE_API int32_t llm_forward_step(
    llm_model_handle model,
    int32_t seq_id,
    int32_t token_id,
    int32_t pos,
    float* out_logits
) {
    if (model == nullptr) {
        return -1;
    }
    try {
        return model->llama->forward_step(seq_id, token_id, pos, out_logits);
    } catch (const std::exception&) {
        return -4;
    }
}

LLM_CORE_API int32_t llm_sample(
    const float* logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t seed
) {
    (void)temperature;
    (void)top_k;
    (void)top_p;
    (void)seed;
    return llm::sample_argmax(logits, vocab_size);
}

LLM_CORE_API int32_t llm_gpu_available(void) {
#ifdef LLM_ENABLE_CUDA
    try {
        return llm::cuda_backend::available() ? 1 : 0;
    } catch (const std::exception&) {
        return -1;
    }
#else
    return 0;
#endif
}

LLM_CORE_API int32_t llm_model_destroy(llm_model_handle model) {
    delete model;
    return 0;
}

} // extern "C"
