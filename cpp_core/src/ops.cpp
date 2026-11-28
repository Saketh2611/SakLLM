#include "ops.hpp"

#include <cmath>
#include <algorithm>
#include <limits>

#ifdef LLM_ENABLE_CUDA
#include "cuda_backend.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace llm {

void rmsnorm(float* out, const float* x, const float* weight, int size, float eps) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::rmsnorm(out, x, weight, size, eps)) {
        return;
    }
#endif
    float sum_squares = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum_squares += x[i] * x[i];
    }
    const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) {
        out[i] = x[i] * scale * weight[i];
    }
}

void matmul(const float* a, const float* b, float* c, int m, int k, int n) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::matmul(a, b, c, m, k, n)) {
        return;
    }
#endif
    std::fill(c, c + m * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            const float av = a[i * k + p];
            for (int j = 0; j < n; ++j) {
                c[i * n + j] += av * b[p * n + j];
            }
        }
    }
}

void matmul_nt(const float* a, const float* b, float* c, int m, int k, int n) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::matmul_nt(a, b, c, m, k, n)) {
        return;
    }
#endif
    std::fill(c, c + m * n, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < k; ++p) {
                sum += a[i * k + p] * b[j * k + p];
            }
            c[i * n + j] = sum;
        }
    }
}

void layernorm(
    float* out,
    const float* x,
    const float* weight,
    const float* bias,
    int size,
    float eps
) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::layernorm(out, x, weight, bias, size, eps)) {
        return;
    }
#endif
    float mean = 0.0f;
    for (int i = 0; i < size; ++i) {
        mean += x[i];
    }
    mean /= static_cast<float>(size);

    float variance = 0.0f;
    for (int i = 0; i < size; ++i) {
        const float centered = x[i] - mean;
        variance += centered * centered;
    }
    const float scale = 1.0f / std::sqrt(variance / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) {
        out[i] = (x[i] - mean) * scale * weight[i] + (bias == nullptr ? 0.0f : bias[i]);
    }
}

void rope_inplace(float* q, float* k, int pos, int head_dim, float theta) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::rope_inplace(q, k, pos, head_dim, theta)) {
        return;
    }
#endif
    if (head_dim < 2) {
        return;
    }
    for (int pair = 0; pair < head_dim; pair += 2) {
        const float exponent = -static_cast<float>(pair) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(pos) *
            std::pow(theta, exponent);
        const float cosine = std::cos(angle);
        const float sine = std::sin(angle);
        if (q != nullptr) {
            const float q0 = q[pair];
            const float q1 = q[pair + 1];
            q[pair] = q0 * cosine - q1 * sine;
            q[pair + 1] = q0 * sine + q1 * cosine;
        }
        if (k != nullptr) {
            const float k0 = k[pair];
            const float k1 = k[pair + 1];
            k[pair] = k0 * cosine - k1 * sine;
            k[pair + 1] = k0 * sine + k1 * cosine;
        }
    }
}

void softmax_inplace(float* x, int size) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::softmax_inplace(x, size)) {
        return;
    }
#endif
    if (size <= 0) {
        return;
    }
    float maximum = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < size; ++i) {
        maximum = std::max(maximum, x[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < size; ++i) {
        x[i] = std::exp(x[i] - maximum);
        sum += x[i];
    }
    const float inverse_sum = 1.0f / sum;
    for (int i = 0; i < size; ++i) {
        x[i] *= inverse_sum;
    }
}

void silu_mul(const float* gate, const float* up, float* out, int size) {
#ifdef LLM_ENABLE_CUDA
    if (cuda_backend::silu_mul(gate, up, out, size)) {
        return;
    }
#endif
    for (int i = 0; i < size; ++i) {
        const float silu = gate[i] / (1.0f + std::exp(-gate[i]));
        out[i] = silu * up[i];
    }
}

} // namespace llm
