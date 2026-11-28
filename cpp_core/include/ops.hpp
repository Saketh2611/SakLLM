#ifndef LLM_OPS_HPP
#define LLM_OPS_HPP

namespace llm {
void rmsnorm(float* out, const float* x, const float* weight, int size, float eps);
void matmul(const float* a, const float* b, float* c, int m, int k, int n);
void matmul_nt(const float* a, const float* b, float* c, int m, int k, int n);
void layernorm(
    float* out,
    const float* x,
    const float* weight,
    const float* bias,
    int size,
    float eps
);
void rope_inplace(float* q, float* k, int pos, int head_dim, float theta);
void softmax_inplace(float* x, int size);
void silu_mul(const float* gate, const float* up, float* out, int size);
}

#endif
