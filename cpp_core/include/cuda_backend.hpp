#ifndef LLM_CUDA_BACKEND_HPP
#define LLM_CUDA_BACKEND_HPP

namespace llm::cuda_backend {

bool available();
bool rmsnorm(float* out, const float* x, const float* weight, int size, float eps);
bool matmul(const float* a, const float* b, float* c, int m, int k, int n);
bool matmul_nt(const float* a, const float* b, float* c, int m, int k, int n);
bool layernorm(float* out, const float* x, const float* weight,
               const float* bias, int size, float eps);
bool rope_inplace(float* q, float* k, int pos, int head_dim, float theta);
bool softmax_inplace(float* x, int size);
bool silu_mul(const float* gate, const float* up, float* out, int size);

} // namespace llm::cuda_backend

#endif
