# 02 — C++ Neural Network, Memory, and Attention Walkthrough

This guide follows one token through the C++ core. Start with the actual public
interfaces and then follow the implementations. Line references refer to the
checked-in source as this guide was written.

## 1. Build shape

[`CMakeLists.txt`](../CMakeLists.txt#L1) sets C++20, warnings, the shared
`llm_core` library, and the `test_core` CTest executable. CUDA is opt-in via
`LLM_ENABLE_CUDA` at [`CMakeLists.txt`](../CMakeLists.txt#L8); when off, the
CPU code is built without depending on the CUDA Toolkit. When on, CMake checks
for a CUDA compiler and adds `cuda_backend.cu`.

The numerical API is declared in
[`ops.hpp`](../cpp_core/include/ops.hpp#L5). Its functions take raw pointers
and dimensions. That makes the functions simple to call, but callers must
provide valid buffers and compatible sizes.

## 2. Tensor metadata and allocator

[`tensor.hpp`](../cpp_core/include/tensor.hpp#L14) defines:

```cpp
struct Tensor {
    float* data;
    int32_t shape[4];
    int32_t strides[4];
    DType dtype;
};
```

`Tensor` is a non-owning view: the struct stores a pointer and metadata, not
the allocation or its lifetime. Shape says how many elements per dimension;
stride says how many elements to advance in memory when an index increments.
The current code does not provide indexing helpers or validate the shape,
strides, or data pointer.

`ArenaAllocator` is declared in
[`tensor.hpp`](../cpp_core/include/tensor.hpp#L21) and implemented in
[`tensor.cpp`](../cpp_core/src/tensor.cpp#L13):

1. Constructor reserves one aligned block (`_aligned_malloc` on Windows,
   `posix_memalign` elsewhere).
2. `allocate(floats)` rounds the current byte offset up to a 64-byte boundary,
   returns a pointer, and advances `used_`.
3. `reset()` sets the cursor to zero; it does not free memory or clear old
   values.
4. Destructor releases the one underlying block.

This is a bump allocator: individual temporary allocations are not freed.
The intended pattern is allocate scratch tensors during a forward pass and
reset the arena after that pass. At present, `LlamaModel::forward_step` uses
`std::vector` temporaries instead of this arena.

**Important edge cases to inspect:** `floats * sizeof(float)` can overflow
`size_t`; rounding `used_` can exceed `capacity_`, after which
`capacity_ - aligned_used` underflows. Lab 6 asks you to harden this.

## 3. Math kernels: definitions and exact storage assumptions

### Matrix multiplication

`matmul` at [`ops.cpp`](../cpp_core/src/ops.cpp#L33) computes:

```text
A[M,K] * B[K,N] = C[M,N]
C[i,j] = sum over p of A[i,p] * B[p,j]
```

The code first zeroes C and then loops `i -> p -> j`. This simple loop reuses
`A[i,p]` across the output columns but is not cache-blocked and does not use
OpenMP. The header advertises an optional OpenMP-capable build, but the
current loop has no OpenMP pragma.

`matmul_nt` at [`ops.cpp`](../cpp_core/src/ops.cpp#L50) is for row-major
weights stored as `[N,K]`:

```text
A[M,K] * B[N,K]^T = C[M,N]
C[i,j] = sum over p of A[i,p] * B[j,p]
```

The transformer uses this for all linear projections. It avoids explicitly
transposing the weight matrix.

### RMSNorm

`rmsnorm` at [`ops.cpp`](../cpp_core/src/ops.cpp#L17) computes the mean square,
adds epsilon, takes a reciprocal square root, then applies the learned scale
per element:

```text
scale = 1 / sqrt(sum(x[i] * x[i]) / size + eps)
out[i] = x[i] * scale * weight[i]
```

There is no mean subtraction. This is the norm used before attention, before
the feed-forward network, and before the output head.

### LayerNorm

`layernorm` at [`ops.cpp`](../cpp_core/src/ops.cpp#L68) computes the mean,
population variance (divide by `size`), normalizes, multiplies by `weight`,
and adds optional `bias`. `bias == nullptr` is handled as zero bias. The
current transformer does not call this variant.

### RoPE

`rope_inplace` at [`ops.cpp`](../cpp_core/src/ops.cpp#L98) treats each
neighboring pair `(x[0],x[1])`, `(x[2],x[3])`, ... as a 2D vector. It computes
an angle from position, `theta`, and pair index, then rotates the pair.
`q` and `k` may independently be null so the caller can rotate one vector
without copying the other.

The loop increments by two and accesses `pair + 1`; callers must use an even
head dimension. The current model validates divisibility of `d_model` by
`n_heads`, but does not separately validate this evenness.

### Stable softmax

`softmax_inplace` at [`ops.cpp`](../cpp_core/src/ops.cpp#L128) finds
`maximum`, replaces each input with `exp(x[i] - maximum)`, sums them, and
divides by that sum. Subtracting the maximum changes no probabilities because
softmax is invariant to adding/subtracting the same constant, but protects
against exponential overflow for ordinary finite inputs.

### SwiGLU activation

`silu_mul` at [`ops.cpp`](../cpp_core/src/ops.cpp#L152) computes:

```text
SiLU(gate[i]) = gate[i] / (1 + exp(-gate[i]))
out[i] = SiLU(gate[i]) * up[i]
```

## 4. CUDA dispatch and kernels

When CMake builds with `LLM_ENABLE_CUDA`, each public op in `ops.cpp` first
tries the corresponding `cuda_backend` function. It returns immediately if a
device computation completed; if no usable device is present, it returns
false and the CPU implementation runs. The dispatch points are at [`rmsnorm`](../cpp_core/src/ops.cpp#L17),
[`matmul`](../cpp_core/src/ops.cpp#L33),
[`matmul_nt`](../cpp_core/src/ops.cpp#L50),
[`layernorm`](../cpp_core/src/ops.cpp#L68),
[`rope_inplace`](../cpp_core/src/ops.cpp#L98),
[`softmax_inplace`](../cpp_core/src/ops.cpp#L128), and
[`silu_mul`](../cpp_core/src/ops.cpp#L152).

The implementation of `cuda_backend::available` caches the result of a CUDA
device probe in [`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L230).
Each wrapper uses `DeviceBuffer` to allocate GPU memory and copy inputs and
outputs; see the helper at [`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L20)
and `matmul_nt` at [`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L288).

Kernel layout:

- RMSNorm: one 256-thread block reduces the sum of squares, then writes output
  ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L64)).
- LayerNorm: one block reduces mean and variance in two passes
  ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L105)).
- Softmax: one block reduces max and denominator, then normalizes
  ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L178)).
- Matmul: one CUDA thread calculates one output element, with a serial loop
  over K ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L86)).
- RoPE: one thread handles one adjacent pair
  ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L152)).
- SiLU multiply: one thread handles one element
  ([`cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L221)).

These are learning/reference kernels, not tiled high-performance GEMMs. Every
operator call copies data across PCIe and synchronizes, which can overwhelm
the compute saved for token-at-a-time inference.

## 5. KV-cache memory layout

[`KVCache`](../cpp_core/include/kv_cache.hpp#L9) owns two flat FP32 arrays:
one for keys and one for values. Its constructor allocates storage for all
slots, layers, positions, KV heads, and head dimensions at
[`kv_cache.cpp`](../cpp_core/src/kv_cache.cpp#L8).

Logical shape:

```text
[slot, layer, position, kv_head, head_dim]
```

The flat offset in [`kv_cache.cpp`](../cpp_core/src/kv_cache.cpp#L64) is:

```text
((((slot * n_layers + layer) * max_seq_len + pos)
     * n_kv_heads + kv_head) * head_dim)
```

`allocate` finds the first unused slot and resets its contents at
[`kv_cache.cpp`](../cpp_core/src/kv_cache.cpp#L23). `free` marks a valid slot
unused and zeroes it at [`kv_cache.cpp`](../cpp_core/src/kv_cache.cpp#L34).
The `key` and `value` accessors return pointers into the flat vectors.

The accessors themselves do not bounds-check layer, position, or head. The
forward path is responsible for making those indices valid. The slot bitmap
and cache are also not protected by a mutex; concurrent allocation/free is
not safe as currently written.

## 6. One complete `LlamaModel::forward_step`

`LlamaModel` stores config, a name-to-pointer map for weights, weight sizes,
the cache, and a `finalized_` flag. Its declaration is at
[`transformer.hpp`](../cpp_core/include/transformer.hpp#L15); construction
computes `head_dim` for the KV cache in
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L11).

### Weight bind and finalize

`bind_weight` records a non-owning pointer and element count at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L22). `finalize` checks
that required tensor names exist at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L32). It does **not**
validate each tensor's element count or shape, even though
`weight_sizes_` stores that count. An incorrectly shaped tensor could
therefore lead to out-of-bounds reads.

### Input validation and temporary vectors

`forward_step` begins at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L61). It checks that the
model is finalized, the sequence slot and token are valid, position is within
`max_seq_len`, and output pointer is non-null. It then checks head-count
divisibility and creates vectors for hidden state, Q/K/V, gates, and
intermediate values. These vectors allocate on each step; the arena is not
used here.

### Embedding and attention projections

The input ID selects one row of `tok_embeddings.weight` at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L93). For each layer:

1. RMSNorm the hidden vector.
2. Project normalized hidden state to Q, K, and V with `matmul_nt`.
3. Apply RoPE independently to each Q head and KV head.
4. Copy current K and V into the cache.

These stages are visible at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L96) and
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L122).

### Causal GQA attention

For each query head, calculate `kv_head = head / (n_heads / n_kv_heads)`.
For every cached position `t <= pos`, compute scaled dot product with its
key, softmax the scores, and use the probabilities to weight cached values.
The exact loops are at [`transformer.cpp`](../cpp_core/src/transformer.cpp#L131).

This is causal because the latest position read is `pos`. The output from all
heads is projected through `wo`, and added to `x` as a residual at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L154).

### Feed-forward block and logits

The code applies the second RMSNorm, computes `w1` (gate) and `w3` (up),
applies `silu_mul`, projects down through `w2`, and adds the second residual.
See [`transformer.cpp`](../cpp_core/src/transformer.cpp#L160). The final
RMSNorm and vocabulary projection follow at
[`transformer.cpp`](../cpp_core/src/transformer.cpp#L171).

`forward_prefill` at [`transformer.cpp`](../cpp_core/src/transformer.cpp#L178)
is a loop over `forward_step`, not a batched matrix operation. It returns the
last step's logits through the same output buffer.

## 7. Sampling and C ABI

`sample_argmax` at [`sampler.cpp`](../cpp_core/src/sampler.cpp#L5) scans
logits and returns the index of the highest value. Ties keep the first index.
The C ABI `llm_sample` currently ignores its temperature/top-k/top-p/seed
parameters and calls this function at
[`llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp#L95).

The C header uses an opaque `llm_model_handle`, POD config, raw pointers,
explicit element counts, and integer status codes:
[`llm_c_api.h`](../cpp_core/include/llm_c_api.h#L20). The implementation
allocates a C++ model behind the opaque pointer in
[`llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp#L22). The Rust side never sees
`std::vector` or `std::string`.

Important ABI learning points:

- `llm_model_bind_weight` stores pointers; the caller must keep weight buffers
  alive until model destruction.
- `llm_forward_step` receives an output pointer but no output length, so the
  caller must allocate at least `vocab_size` floats.
- `llm_model_finalize` checks names but not dimensions.
- CUDA exceptions are caught in `llm_forward_step` and mapped to `-4`, but
  other C ABI entry points do not yet consistently catch all C++ exceptions.
- `llm_gpu_available` returns 0/1, or -1 on a CUDA probe error, at
  [`llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp#L110).

## 8. What the current C++ tests prove

[`test_core.cpp`](../cpp_core/tests/test_core.cpp#L17) contains hand-computed
operator checks. [`test_core.cpp`](../cpp_core/tests/test_core.cpp#L92)
constructs a tiny model, binds the required names, allocates a KV slot, and
executes one forward step.

The tiny forward test sets most matrices to zero. It checks API wiring,
finite output, and a known zero-logit result; it is not a parity test for
nontrivial attention. There is no PyTorch golden checkpoint or measured
`max_abs_err < 1e-4` full-model test yet.

## End-of-module challenge

Draw the data flow for one layer and annotate every vector/matrix shape. Then
pick one implicit precondition (for example, even `head_dim`) and design a
test that would fail if it were violated.

Continue with the Rust path in
[module 03](03_RUST_SERVING_FFI_AND_CONCURRENCY.md).
