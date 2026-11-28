# SakLLM Learning Roadmap

This curriculum is a guided tour through the code in this repository. It is
designed to help you understand the math, trace a request through both
languages, and then change the implementation yourself.

## What you will be able to do

By the end, you should be able to:

1. Explain how token IDs become logits and how logits become the next token.
2. Derive the tensor shapes used in a Llama-style decoder block.
3. trace one forward step through the C++ implementation and its KV cache.
4. Explain the Rust loader, FFI ownership, worker execution, and SSE response.
5. Add a test first, make a small implementation change, then run the relevant
   C++ and Rust checks.
6. Recognize which parts are working prototypes and which are not implemented
   yet.

## Prerequisites

You do not need to be an ML expert. The lessons introduce the required math.
You should be comfortable with:

- Basic algebra, vectors, matrices, dot products, and square roots.
- Reading loops, structs, pointers, and functions in C++.
- Reading ownership, `Result`, `Arc`, and `async` in Rust.
- Running PowerShell commands from the repository root.

For GPU labs, you also need an NVIDIA GPU and the CUDA Toolkit (`nvcc`). The
repository's optional CUDA target is off by default.

## The system in one picture

```text
HTTP request
  -> Axum handler (rust_server/src/api.rs)
  -> tokenizer.encode(prompt)
  -> bounded Tokio request channel (scheduler.rs)
  -> spawn_blocking generation worker
  -> Rust safe wrapper (ffi.rs)
  -> extern "C" functions (cpp_core/src/llm_c_api.cpp)
  -> LlamaModel::forward_step (transformer.cpp)
       embedding -> RMSNorm -> Q/K/V -> RoPE -> attention
       -> residual -> RMSNorm -> SwiGLU -> residual -> logits
  -> sampler -> token IDs -> tokenizer.decode
  -> JSON response or SSE events
```

The outer serving layer is Rust; the numerical core is C++. The C ABI is the
language boundary. Model weights enter through Rust's SafeTensors loader and
are kept alive by `LlmEngine` while C++ stores non-owning pointers to them.

## Recommended learning order

| Module | Focus | Finish when you can... |
|---|---|---|
| [01: AI and LLM concepts](01_AI_AND_LLM_CONCEPTS.md) | The inference math and vocabulary | Explain the shapes and purpose of every layer |
| [02: C++ neural net and attention](02_CPP_NEURAL_NET_AND_ATTENTION.md) | Memory, operators, transformer, ABI | Trace one token through the C++ core |
| [03: Rust serving, FFI, and concurrency](03_RUST_SERVING_FFI_AND_CONCURRENCY.md) | Loading, ownership, scheduling, HTTP | Trace a request and its cleanup path |
| [04: Hands-on coding labs](04_HANDS_ON_CODING_LABS.md) | Practice and small improvements | Complete each lab with a passing test |

Use the index as a map, not a requirement to read everything in one sitting.
After each module, do its coding task before moving forward.

## Repository map

### C++ compute core

- [`cpp_core/include/tensor.hpp`](../cpp_core/include/tensor.hpp): `Tensor`
  metadata and `ArenaAllocator` interface.
- [`cpp_core/src/tensor.cpp`](../cpp_core/src/tensor.cpp): aligned allocation,
  bump allocation, reset, and deallocation.
- [`cpp_core/include/ops.hpp`](../cpp_core/include/ops.hpp) and
  [`cpp_core/src/ops.cpp`](../cpp_core/src/ops.cpp): FP32 CPU operators and
  optional CUDA dispatch.
- [`cpp_core/include/cuda_backend.hpp`](../cpp_core/include/cuda_backend.hpp)
  and [`cpp_core/src/cuda_backend.cu`](../cpp_core/src/cuda_backend.cu):
  optional NVIDIA device kernels and host/device copy wrappers.
- [`cpp_core/include/kv_cache.hpp`](../cpp_core/include/kv_cache.hpp) and
  [`cpp_core/src/kv_cache.cpp`](../cpp_core/src/kv_cache.cpp): per-request
  key/value storage slots.
- [`cpp_core/include/transformer.hpp`](../cpp_core/include/transformer.hpp)
  and [`cpp_core/src/transformer.cpp`](../cpp_core/src/transformer.cpp):
  weight binding, attention, SwiGLU, residuals, and logits.
- [`cpp_core/include/sampler.hpp`](../cpp_core/include/sampler.hpp) and
  [`cpp_core/src/sampler.cpp`](../cpp_core/src/sampler.cpp): currently only
  argmax sampling.
- [`cpp_core/include/llm_c_api.h`](../cpp_core/include/llm_c_api.h) and
  [`cpp_core/src/llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp): flat C ABI.
- [`cpp_core/tests/test_core.cpp`](../cpp_core/tests/test_core.cpp): hand-sized
  operator checks and a tiny all-zero model forward smoke test.

### Rust serving backend

- [`rust_server/Cargo.toml`](../rust_server/Cargo.toml): Rust package and
  dependencies.
- [`rust_server/build.rs`](../rust_server/build.rs): native library search,
  link directive, and DLL copy for the Debug build.
- [`rust_server/src/main.rs`](../rust_server/src/main.rs): CLI, startup,
  routes, and listener.
- [`rust_server/src/loader.rs`](../rust_server/src/loader.rs): model config,
  memory-mapped SafeTensors parsing, dtype conversion, and weight binding.
- [`rust_server/src/tokenizer.rs`](../rust_server/src/tokenizer.rs):
  HuggingFace tokenizer wrapper.
- [`rust_server/src/ffi.rs`](../rust_server/src/ffi.rs): raw C declarations
  and Rust RAII wrappers.
- [`rust_server/src/scheduler.rs`](../rust_server/src/scheduler.rs): bounded
  request channel and blocking generation work.
- [`rust_server/src/api.rs`](../rust_server/src/api.rs): health page, JSON
  APIs, and SSE response.

### Supporting files

- [`scripts/export_test_weights.py`](../scripts/export_test_weights.py):
  creates deterministic but **untrained** tiny weights and a toy WordLevel
  tokenizer.
- [`CMakeLists.txt`](../CMakeLists.txt): C++20 build, tests, and optional
  `LLM_ENABLE_CUDA` build.
- [`PLAN.md`](../PLAN.md): architecture aspirations and milestone checklist.
- [`README.md`](../README.md): build, model layout, and API commands.

## Honest implementation status

The code is a learning prototype, not yet a production LLM server. The
distinctions below matter when reading the plan:

- The tiny checkpoint's weights are random deterministic values. It cannot
  produce meaningful language.
- The tokenizer in the exporter is a toy `WordLevel` vocabulary, not a trained
  BPE tokenizer. Unknown input becomes the `<unk>` token.
- `llm_sample` accepts temperature, top-k, top-p, and seed, but
  [`llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp#L95) currently ignores them
  and returns argmax.
- CPU matrix multiplication is a simple reference loop, not cache-blocked.
  OpenMP is detected but not used in the operator loops.
- The tensor struct is metadata only; model forward currently allocates many
  `std::vector`s rather than using `ArenaAllocator`.
- Weight size metadata is recorded but not validated against expected shapes.
- The Rust loader maps the file, then converts/copies tensor contents to owned
  `Vec<f32>`; this is not zero-copy weight binding.
- The attention loop is causal because it visits `t <= pos`, and it maps
  grouped query heads to KV heads. There is no batched prefill kernel.
- The health response reports `active_kv_slots: 0` as a placeholder.
- The scheduler has a bounded input channel, but immediately starts a
  `spawn_blocking` task per dequeued request. This is not a fixed-size worker
  pool, and the shared C++ KV slot allocator is not synchronized for
  concurrent calls. Treat concurrency as a lab area, not as a guarantee.
- CUDA kernels are opt-in. The initial implementation copies operator inputs
  to the GPU and results back on every call; it is a correctness prototype,
  not a high-throughput persistent GPU execution engine.
- There is no training loop, backpropagation, optimizer, dataset pipeline, or
  PyTorch golden-logit integration test in this repository.

Use these gaps to ask better engineering questions. Do not infer implemented
behavior from a plan bullet or an endpoint accepting a parameter.

## Hands-on workflow

From the repository root:

```powershell
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure

cd rust_server
cargo test
cargo clippy --all-targets -- -D warnings
```

For a tiny local model, Python needs NumPy, SafeTensors, and HuggingFace
Tokenizers installed. Generate the files from the repository root:

```powershell
python scripts/export_test_weights.py
```

Then run the server from `rust_server`:

```powershell
cargo run -- --model-dir ../models/tiny-llama --host 127.0.0.1 --port 3000
```

Check `http://localhost:3000/health`, then use the PowerShell request examples
in the README. Expect arbitrary output: the model is deliberately untrained.

## Tutoring contract

When we work through these materials, we will do one coding challenge at a
time. You write the change, share the diff or test output, and I will review
correctness and edge cases. I will ask a short check-for-understanding
question before advancing to the next lab.

**Start here:** open [Lab 1](04_HANDS_ON_CODING_LABS.md#lab-1--test-layernorm-null-bias-and-shift-invariance)
and add the test yourself before changing implementation code.
