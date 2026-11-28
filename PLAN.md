# PLAN.md — End-to-End LLM Inference Engine (C++20 Compute Core + Rust Serving Backend)

## 1. Objective & Architecture Overview

Build a modular, zero-framework Large Language Model (LLM) inference engine split cleanly across two systems languages:
1. **C++20 Core (`cpp_core/`):** High-performance tensor operations, SIMD/OpenMP/CUDA-ready kernels, RMSNorm/LayerNorm, Rotary Position Embeddings (RoPE), Grouped-Query / Multi-Head Causal Self-Attention, SwiGLU MLP, KV-cache management, and top-k/top-p sampling—exposed via a flat, ABI-safe C interface (`extern "C"`).
2. **Rust Serving Backend (`rust_server/`):** Memory-safe weight loader (`mmap` + SafeTensors/GGUF parser), BPE tokenizer, safe FFI wrapper around `libllm_core`, concurrent request scheduler, and an asynchronous HTTP/SSE server implementing `/v1/chat/completions` and `/v1/completions`.

### Target Model Architecture (Llama-style Decoder-Only Transformer)
- **Embeddings:** Token embedding table `[vocab_size, d_model]`
- **Normalization:** Pre-norm RMSNorm (with optional LayerNorm support)
- **Attention:** Multi-Head Attention (MHA) & Grouped-Query Attention (GQA) with RoPE and causal masking
- **Feed-Forward:** SwiGLU (`down_proj(silu(gate_proj(x)) * up_proj(x))`)
- **Output Head:** Final RMSNorm + LM Head projection `[d_model, vocab_size]`

---

## 2. Repository Directory Structure

Create this exact layout before writing implementation code:

```text
llm-engine/
├── PLAN.md
├── CMakeLists.txt
├── cpp_core/
│   ├── include/
│   │   ├── llm_c_api.h           # Flat extern "C" ABI boundary for Rust FFI
│   │   ├── tensor.hpp            # Tensor view, stride/shape, aligned memory arena
│   │   ├── ops.hpp               # MatMul, Softmax, SiLU, RoPE, RMSNorm, LayerNorm
│   │   ├── kv_cache.hpp          # Per-sequence / paged KV-cache buffer manager
│   │   ├── transformer.hpp       # Attention, MLP, TransformerBlock, LlamaModel
│   │   └── sampler.hpp           # Temperature, Top-K, Top-P, greedy argmax
│   ├── src/
│   │   ├── tensor.cpp
│   │   ├── ops.cpp               # AVX2/NEON + OpenMP parallel kernels
│   │   ├── kv_cache.cpp
│   │   ├── transformer.cpp
│   │   ├── sampler.cpp
│   │   └── llm_c_api.cpp
│   └── tests/
│       └── test_core.cpp         # Numerical gradient/reference unit tests
├── rust_server/
│   ├── Cargo.toml
│   ├── build.rs                  # Links libllm_core & generates/verifies bindings
│   └── src/
│       ├── main.rs               # Axum server entrypoint & CLI config
│       ├── ffi.rs                # Safe Rust RAII wrappers over llm_c_api.h
│       ├── loader.rs             # Memory-mapped SafeTensors / binary weight loader
│       ├── tokenizer.rs          # HuggingFace tokenizer.json wrapper
│       ├── scheduler.rs          # Async inference worker & request queue
│       └── api.rs                # OpenAI-compatible JSON & SSE streaming routes
└── scripts/
    └── export_test_weights.py    # Exports a tiny deterministic model + golden outputs
```

---

## 3. Coding Agent Execution Rules

1. **Build & Test After Every Milestone:** Do not proceed to the next milestone until all C++ unit tests (`ctest`) and Rust tests (`cargo test`) pass with zero compiler warnings (`-Wall -Wextra -Werror` in C++, `cargo clippy` in Rust).
2. **ABI Safety:** Never pass C++ STL types (`std::vector`, `std::string`, exceptions) across `llm_c_api.h`. Use opaque pointers (`typedef struct llm_model_t* llm_model_handle;`), POD structs, raw pointers with explicit byte sizes, and integer error codes (`int32_t`).
3. **Numerical Determinism:** Implement FP32 reference paths first and verify against PyTorch golden outputs (`max_abs_err < 1e-4`) before adding SIMD/OpenMP or FP16/INT8 quantization optimizations.
4. **Zero-Copy Weight Binding:** Pass memory-mapped weight pointers from Rust directly into C++ tensor views where alignment permits (`64-byte` alignment check), avoiding duplicate RAM allocation.

---

## 4. Step-by-Step Implementation Plan

### Milestone 1: Project Scaffolding & CMake / Cargo Build System
- [x] Completed
- **Tasks:**
  1. Create `CMakeLists.txt` targeting C++20, building `libllm_core` as a shared/static library with `-O3 -march=native` and optional OpenMP (`find_package(OpenMP)`).
  2. Create `rust_server/Cargo.toml` with dependencies: `tokio`, `axum`, `serde`, `serde_json`, `memmap2`, `safetensors`, `tokenizers`, `anyhow`, `tracing`, `async-stream`, `futures`.
  3. Write `rust_server/build.rs` to instruct `rustc` where to link `libllm_core` and `stdc++`.
- **Acceptance Criteria:** Empty `llm_c_api.h` / `llm_c_api.cpp` compiles via `cmake --build build`, and `cargo check` succeeds inside `rust_server/`.

### Milestone 2: C++ Tensor Arena & Core Math Kernels (`tensor.hpp`, `ops.hpp`)
- [x] Completed
- **Tasks:**
  1. Implement `Tensor` (non-owning view with `data`, `shape[4]`, `strides[4]`, `dtype`) and `ArenaAllocator` (64-byte aligned scratchpad memory for zero-malloc forward passes).
  2. Implement core math primitives in `ops.cpp`:
     - `matmul(A, B, C)`: Cache-blocked / OpenMP-parallelized matrix multiplication (`[M, K] x [K, N] -> [M, N]`, plus transposed weight variant `[M, K] x [N, K]^T`).
     - `rmsnorm(out, x, weight, eps)`: $\text{out}_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}} \cdot w_i$.
     - `layernorm(out, x, weight, bias, eps)`: Standard mean-variance normalization.
     - `rope_inplace(q, k, pos, head_dim, theta)`: Rotary Position Embeddings applied to query and key heads at sequence position `pos`.
     - `softmax_inplace(x, len)`: Numerically stable max-subtracted softmax.
     - `silu_mul(gate, up, out, len)`: $\text{SiLU}(\text{gate}) \odot \text{up}$.
- **Acceptance Criteria:** `test_core.cpp` verifies each operator against hand-computed and PyTorch-generated reference arrays within `1e-5` tolerance.

### Milestone 3: KV Cache, Attention, MLP & Transformer Forward Pass
- [x] Completed
- **Tasks:**
  1. Implement `KVCache` (`kv_cache.hpp/.cpp`): Pre-allocated contiguous buffer `[n_layers, max_seq_len, n_kv_heads, head_dim]` for Keys and Values, supporting multi-slot sequence IDs (`seq_id`) and cache reset/eviction.
  2. Implement `Attention` (`transformer.cpp`):
     - Project input `x` into `Q`, `K`, `V` via `wq`, `wk`, `wv`.
     - Apply `rope_inplace` to `Q` and `K`.
     - Append `K`, `V` to `KVCache` at current token position `pos`.
     - Compute scaled dot-product attention (`scale = 1.0f / sqrt(head_dim)`) across `0..pos` (supporting GQA head replication `n_heads / n_kv_heads`), apply `softmax_inplace`, multiply by cached `V`, and project through `wo`.
  3. Implement `SwiGLUMLP` and `TransformerBlock` (residual connections + pre-norm).
  4. Implement `LlamaModel::forward(token_id, pos, seq_id) -> logits_ptr` (and prefill batch overload `forward_prefill(token_ids, start_pos, seq_id)`).
- **Acceptance Criteria:** Generate a tiny 2-layer Llama checkpoint using `scripts/export_test_weights.py`, run `LlamaModel::forward` on a 10-token prompt in C++, and confirm output logits match PyTorch forward pass (`max_abs_err < 1e-4`).

### Milestone 4: Sampling & Flat C ABI Boundary (`sampler.hpp`, `llm_c_api.h`)
- **Tasks:**
  1. Implement `Sampler` supporting greedy argmax (`temperature == 0`), temperature scaling, Top-K filtering, Top-P (nucleus) filtering, and seeded PRNG (`std::mt19937`).
  2. Define `llm_c_api.h` with explicit C types:
     - `llm_config_t` (`vocab_size`, `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `intermediate_size`, `max_seq_len`, `rope_theta`, `rms_norm_eps`)
     - `llm_model_create(const llm_config_t* cfg, llm_model_handle* out_model)`
     - `llm_model_bind_weight(llm_model_handle model, const char* tensor_name, const float* data, size_t num_elements)`
     - `llm_model_finalize(llm_model_handle model)` (validates all required layer tensors are bound)
     - `llm_kv_alloc(llm_model_handle model, int32_t* out_seq_id)` / `llm_kv_free(llm_model_handle model, int32_t seq_id)`
     - `llm_forward_step(llm_model_handle model, int32_t seq_id, int32_t token_id, int32_t pos, float* out_logits)`
     - `llm_sample(const float* logits, int32_t vocab_size, float temperature, int32_t top_k, float top_p, uint64_t seed)`
     - `llm_model_destroy(llm_model_handle model)`
- **Acceptance Criteria:** Build `libllm_core.so` / `libllm_core.dylib` and verify all symbols are exported cleanly (`nm -D` / `nm -gU`).

### Milestone 5: Rust Safe FFI Wrapper & SafeTensors Weight Loader
- [x] Completed
- **Tasks:**
  1. Implement `rust_server/src/ffi.rs`:
     - Raw `extern "C"` declarations matching `llm_c_api.h`.
     - Safe RAII structs: `LlmEngine` (implements `Drop` calling `llm_model_destroy`, `Send + Sync` safety invariants) and `KvSession` (implements `Drop` calling `llm_kv_free`).
     - Convert C error codes into `anyhow::Result`.
  2. Implement `rust_server/src/loader.rs`:
     - Parse `config.json` into `LlmConfig`.
     - Memory-map `.safetensors` files via `memmap2::Mmap`, parse tensor headers via `safetensors::SafeTensors`, convert BF16/FP16 to aligned FP32 buffer if needed, and bind every tensor via `llm_model_bind_weight`.
  3. Implement `rust_server/src/tokenizer.rs` wrapping HuggingFace `tokenizers::Tokenizer` for `encode` and incremental UTF-8 safe `decode` (handling multi-byte token boundaries cleanly during streaming).
- **Acceptance Criteria:** Rust integration test loads the exported tiny model directory, encodes `"Hello world"`, runs 10 autoregressive steps via `LlmEngine`, and decodes valid text.

### Milestone 6: Async Inference Scheduler & OpenAI-Compatible HTTP/SSE Server
- [x] Completed
- **Tasks:**
  1. Implement `rust_server/src/scheduler.rs`:
     - Dedicated OS worker thread pool (`tokio::task::spawn_blocking` or dedicated std thread) owning compute execution so async Tokio runtime threads are never blocked by matrix multiplications.
     - Bounded `tokio::sync::mpsc` request queue with backpressure (`HTTP 429` when queue is full), per-request cancellation detection (`oneshot` / channel drop frees `KvSession` immediately), and `tokio::sync::mpsc` token stream back to the HTTP handler.
  2. Implement `rust_server/src/api.rs` and `main.rs` using `axum`:
     - `GET /health` -> returns engine status, active KV slots, and model metadata.
     - `POST /v1/completions` and `POST /v1/chat/completions` -> accepts `prompt`/`messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stream`.
     - When `stream: true`, emit `text/event-stream` (`data: {"choices":[{"delta":{"content":"..."}}]}\n\n` and `data: [DONE]\n\n`).
     - When `stream: false`, return standard JSON completion response with token usage counts (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- **Acceptance Criteria:** Start server with `cargo run --release -- --model-dir ./models/tiny-llama`, send concurrent `curl` requests (both streaming and non-streaming), and verify clean shutdown, zero memory leaks (AddressSanitizer / Valgrind clean), and accurate token streaming.

---

## 5. Verification & Benchmarking Checklist

- [ ] **Numerical Parity:** C++ logits match PyTorch FP32 reference within `1e-4`.
- [ ] **Memory Safety:** C++ tests pass under `-fsanitize=address,undefined`; Rust passes `cargo test` and `cargo clippy -- -D warnings`.
- [ ] **Concurrency & Cancellation:** Aborting a streaming client mid-generation immediately releases its `seq_id` slot in `KVCache` without leaking memory or crashing the worker thread.
- [ ] **Performance Telemetry:** Log prompt prefill tokens/sec and autoregressive decode tokens/sec per request in `tracing` logs.