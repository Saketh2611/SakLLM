#ifndef LLM_C_API_H
#define LLM_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(LLM_CORE_BUILD)
#define LLM_CORE_API __declspec(dllexport)
#else
#define LLM_CORE_API __declspec(dllimport)
#endif
#else
#define LLM_CORE_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llm_model_t* llm_model_handle;

typedef struct llm_config_t {
    int32_t vocab_size;
    int32_t d_model;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t intermediate_size;
    int32_t max_seq_len;
    float rope_theta;
    float rms_norm_eps;
} llm_config_t;

LLM_CORE_API int32_t llm_model_create(const llm_config_t* cfg, llm_model_handle* out_model);
LLM_CORE_API int32_t llm_model_bind_weight(
    llm_model_handle model,
    const char* tensor_name,
    const float* data,
    size_t num_elements
);
LLM_CORE_API int32_t llm_model_finalize(llm_model_handle model);
LLM_CORE_API int32_t llm_kv_alloc(llm_model_handle model, int32_t* out_seq_id);
LLM_CORE_API int32_t llm_kv_free(llm_model_handle model, int32_t seq_id);
LLM_CORE_API int32_t llm_forward_step(
    llm_model_handle model,
    int32_t seq_id,
    int32_t token_id,
    int32_t pos,
    float* out_logits
);
LLM_CORE_API int32_t llm_sample(
    const float* logits,
    int32_t vocab_size,
    float temperature,
    int32_t top_k,
    float top_p,
    uint64_t seed
);
LLM_CORE_API int32_t llm_gpu_available(void);
LLM_CORE_API int32_t llm_model_destroy(llm_model_handle model);

#ifdef __cplusplus
}
#endif

#endif
