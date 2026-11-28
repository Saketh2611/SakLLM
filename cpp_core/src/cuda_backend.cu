#include "cuda_backend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace llm::cuda_backend {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count) : pointer_(nullptr) {
        if (count != 0) {
            check(cudaMalloc(reinterpret_cast<void**>(&pointer_), count * sizeof(T)),
                  "cudaMalloc");
        }
    }

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const {
        return pointer_;
    }

    void copy_from(const T* source, size_t count) {
        check(cudaMemcpy(pointer_, source, count * sizeof(T), cudaMemcpyHostToDevice),
              "cudaMemcpy host-to-device");
    }

    void copy_to(T* target, size_t count) const {
        check(cudaMemcpy(target, pointer_, count * sizeof(T), cudaMemcpyDeviceToHost),
              "cudaMemcpy device-to-host");
    }

private:
    T* pointer_;
};

void finish() {
    check(cudaGetLastError(), "CUDA kernel launch");
    check(cudaDeviceSynchronize(), "CUDA kernel execution");
}

__global__ void rmsnorm_kernel(float* out, const float* x,
                               const float* weight, int size, float eps) {
    __shared__ float partial[256];
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int i = lane; i < size; i += blockDim.x) {
        sum += x[i] * x[i];
    }
    partial[lane] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / static_cast<float>(size) + eps);
    for (int i = lane; i < size; i += blockDim.x) {
        out[i] = x[i] * scale * weight[i];
    }
}

__global__ void matmul_kernel(const float* a, const float* b, float* c,
                              int m, int k, int n, bool transpose_b) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = m * n;
    if (index >= count) {
        return;
    }
    const int row = index / n;
    const int column = index % n;
    float sum = 0.0f;
    for (int inner = 0; inner < k; ++inner) {
        const float rhs = transpose_b
            ? b[column * k + inner]
            : b[inner * n + column];
        sum += a[row * k + inner] * rhs;
    }
    c[index] = sum;
}

__global__ void layernorm_kernel(float* out, const float* x,
                                 const float* weight, const float* bias,
                                 int size, float eps) {
    __shared__ float partial[256];
    __shared__ float mean;
    __shared__ float scale;
    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int i = lane; i < size; i += blockDim.x) {
        sum += x[i];
    }
    partial[lane] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        mean = partial[0] / static_cast<float>(size);
    }
    __syncthreads();

    float variance_sum = 0.0f;
    for (int i = lane; i < size; i += blockDim.x) {
        const float centered = x[i] - mean;
        variance_sum += centered * centered;
    }
    partial[lane] = variance_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        scale = rsqrtf(partial[0] / static_cast<float>(size) + eps);
    }
    __syncthreads();
    for (int i = lane; i < size; i += blockDim.x) {
        out[i] = (x[i] - mean) * scale * weight[i] +
            (bias == nullptr ? 0.0f : bias[i]);
    }
}

__global__ void rope_kernel(float* q, float* k, int pos,
                            int head_dim, float theta) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= head_dim / 2) {
        return;
    }
    const int index = pair * 2;
    const float exponent = -static_cast<float>(index) /
        static_cast<float>(head_dim);
    const float angle = static_cast<float>(pos) * powf(theta, exponent);
    const float cosine = cosf(angle);
    const float sine = sinf(angle);
    if (q != nullptr) {
        const float first = q[index];
        const float second = q[index + 1];
        q[index] = first * cosine - second * sine;
        q[index + 1] = first * sine + second * cosine;
    }
    if (k != nullptr) {
        const float first = k[index];
        const float second = k[index + 1];
        k[index] = first * cosine - second * sine;
        k[index + 1] = first * sine + second * cosine;
    }
}

__global__ void softmax_kernel(float* x, int size) {
    __shared__ float partial[256];
    __shared__ float maximum;
    __shared__ float denominator;
    const int lane = threadIdx.x;
    float local_max = -FLT_MAX;
    for (int i = lane; i < size; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    partial[lane] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] = fmaxf(partial[lane], partial[lane + stride]);
        }
        __syncthreads();
    }
    if (lane == 0) {
        maximum = partial[0];
    }
    __syncthreads();

    float local_sum = 0.0f;
    for (int i = lane; i < size; i += blockDim.x) {
        local_sum += expf(x[i] - maximum);
    }
    partial[lane] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            partial[lane] += partial[lane + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        denominator = partial[0];
    }
    __syncthreads();
    for (int i = lane; i < size; i += blockDim.x) {
        x[i] = expf(x[i] - maximum) / denominator;
    }
}

__global__ void silu_mul_kernel(const float* gate, const float* up,
                                float* out, int size) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        const float value = gate[index];
        out[index] = (value / (1.0f + expf(-value))) * up[index];
    }
}

bool probe_available() {
    int count = 0;
    const cudaError_t status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        cudaGetLastError();
        return false;
    }
    check(status, "cudaGetDeviceCount");
    return count > 0;
}

bool ensure_available() {
    return available();
}

} // namespace

bool available() {
    static const bool device_available = probe_available();
    return device_available;
}

bool rmsnorm(float* out, const float* x, const float* weight, int size, float eps) {
    if (!ensure_available() || size <= 0) {
        return false;
    }
    DeviceBuffer<float> dx(static_cast<size_t>(size));
    DeviceBuffer<float> dw(static_cast<size_t>(size));
    DeviceBuffer<float> dout(static_cast<size_t>(size));
    dx.copy_from(x, static_cast<size_t>(size));
    dw.copy_from(weight, static_cast<size_t>(size));
    rmsnorm_kernel<<<1, 256>>>(dout.get(), dx.get(), dw.get(), size, eps);
    finish();
    dout.copy_to(out, static_cast<size_t>(size));
    return true;
}

bool matmul(const float* a, const float* b, float* c, int m, int k, int n) {
    if (!ensure_available() || m <= 0 || k <= 0 || n <= 0) {
        return false;
    }
    const size_t a_size = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t b_size = static_cast<size_t>(k) * static_cast<size_t>(n);
    const size_t c_size = static_cast<size_t>(m) * static_cast<size_t>(n);
    DeviceBuffer<float> da(a_size);
    DeviceBuffer<float> db(b_size);
    DeviceBuffer<float> dc(c_size);
    da.copy_from(a, a_size);
    db.copy_from(b, b_size);
    const int count = m * n;
    matmul_kernel<<<(count + 255) / 256, 256>>>(
        da.get(), db.get(), dc.get(), m, k, n, false
    );
    finish();
    dc.copy_to(c, c_size);
    return true;
}

bool matmul_nt(const float* a, const float* b, float* c,
               int m, int k, int n) {
    if (!ensure_available() || m <= 0 || k <= 0 || n <= 0) {
        return false;
    }
    const size_t a_size = static_cast<size_t>(m) * static_cast<size_t>(k);
    const size_t b_size = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t c_size = static_cast<size_t>(m) * static_cast<size_t>(n);
    DeviceBuffer<float> da(a_size);
    DeviceBuffer<float> db(b_size);
    DeviceBuffer<float> dc(c_size);
    da.copy_from(a, a_size);
    db.copy_from(b, b_size);
    const int count = m * n;
    matmul_kernel<<<(count + 255) / 256, 256>>>(
        da.get(), db.get(), dc.get(), m, k, n, true
    );
    finish();
    dc.copy_to(c, c_size);
    return true;
}

bool layernorm(float* out, const float* x, const float* weight,
               const float* bias, int size, float eps) {
    if (!ensure_available() || size <= 0) {
        return false;
    }
    DeviceBuffer<float> dx(static_cast<size_t>(size));
    DeviceBuffer<float> dw(static_cast<size_t>(size));
    DeviceBuffer<float> db(bias == nullptr ? 0 : static_cast<size_t>(size));
    DeviceBuffer<float> dout(static_cast<size_t>(size));
    dx.copy_from(x, static_cast<size_t>(size));
    dw.copy_from(weight, static_cast<size_t>(size));
    if (bias != nullptr) {
        db.copy_from(bias, static_cast<size_t>(size));
    }
    layernorm_kernel<<<1, 256>>>(
        dout.get(), dx.get(), dw.get(), db.get(), size, eps
    );
    finish();
    dout.copy_to(out, static_cast<size_t>(size));
    return true;
}

bool rope_inplace(float* q, float* k, int pos, int head_dim, float theta) {
    if (!ensure_available() || head_dim < 2) {
        return false;
    }
    DeviceBuffer<float> dq(q == nullptr ? 0 : static_cast<size_t>(head_dim));
    DeviceBuffer<float> dk(k == nullptr ? 0 : static_cast<size_t>(head_dim));
    if (q != nullptr) {
        dq.copy_from(q, static_cast<size_t>(head_dim));
    }
    if (k != nullptr) {
        dk.copy_from(k, static_cast<size_t>(head_dim));
    }
    rope_kernel<<<(head_dim / 2 + 255) / 256, 256>>>(
        dq.get(), dk.get(), pos, head_dim, theta
    );
    finish();
    if (q != nullptr) {
        dq.copy_to(q, static_cast<size_t>(head_dim));
    }
    if (k != nullptr) {
        dk.copy_to(k, static_cast<size_t>(head_dim));
    }
    return true;
}

bool softmax_inplace(float* x, int size) {
    if (!ensure_available() || size <= 0) {
        return false;
    }
    DeviceBuffer<float> dx(static_cast<size_t>(size));
    dx.copy_from(x, static_cast<size_t>(size));
    softmax_kernel<<<1, 256>>>(dx.get(), size);
    finish();
    dx.copy_to(x, static_cast<size_t>(size));
    return true;
}

bool silu_mul(const float* gate, const float* up, float* out, int size) {
    if (!ensure_available() || size <= 0) {
        return false;
    }
    DeviceBuffer<float> dg(static_cast<size_t>(size));
    DeviceBuffer<float> du(static_cast<size_t>(size));
    DeviceBuffer<float> dout(static_cast<size_t>(size));
    dg.copy_from(gate, static_cast<size_t>(size));
    du.copy_from(up, static_cast<size_t>(size));
    silu_mul_kernel<<<(size + 255) / 256, 256>>>(
        dg.get(), du.get(), dout.get(), size
    );
    finish();
    dout.copy_to(out, static_cast<size_t>(size));
    return true;
}

} // namespace llm::cuda_backend
