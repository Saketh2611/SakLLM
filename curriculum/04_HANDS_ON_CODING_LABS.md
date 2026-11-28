# 04 — Hands-On Coding Labs

These are progressive exercises. The goal is for you to make the changes,
not copy a completed patch. Each lab gives a target, a check, and a hint but
does not provide the implementation.

## How to work a lab

1. Read the relevant source and write down the current behavior.
2. Add or adjust a test before changing implementation code where practical.
3. Make the smallest change that satisfies the task.
4. Run the stated targeted check, then the broader suite.
5. Send me your diff or test output. We will review it and discuss one edge
   case before starting the next lab.

Run C++ checks from the repository root:

```powershell
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

Run Rust checks from `rust_server`:

```powershell
cargo test
cargo clippy --all-targets -- -D warnings
```

## Lab 1 — Test LayerNorm null bias and shift invariance

**Goal:** Add a test first; do not change the LayerNorm implementation.

**Read:** `layernorm` in
[`cpp_core/src/ops.cpp`](../cpp_core/src/ops.cpp#L68) and the existing
`test_layernorm` in [`cpp_core/tests/test_core.cpp`](../cpp_core/tests/test_core.cpp#L50).

**Task:** Add a focused test that:

1. Uses `x = [1, 2, 4]` and unit weights.
2. Calls LayerNorm with `bias == nullptr`.
3. Calls it again with `[11, 12, 14]` and `bias == nullptr`.
4. Checks that both output vectors match element by element.
5. Checks the first output against `[-4/sqrt(14), -1/sqrt(14), 5/sqrt(14)]`
   with the existing `near` helper.

Use `eps = 0` for this small arithmetic exercise. Confirm your hand calculation
of the population variance before running the test.

**Checkpoint:** CTest passes and your test would fail if null bias were
incorrectly read or if LayerNorm forgot to subtract the mean.

**Hint, not a solution:** adding the same constant to every input changes the
mean by that constant but leaves each centered value unchanged.

## Lab 2 — Prove softmax stability and probability invariants

**Read:** `softmax_inplace` in
[`cpp_core/src/ops.cpp`](../cpp_core/src/ops.cpp#L128) and its current test in
[`cpp_core/tests/test_core.cpp`](../cpp_core/tests/test_core.cpp#L61).

**Task:** Add a test using large, finite logits such as `[1000, 1001, 1002]`.
Check every output is finite, each is nonnegative, and the sum is approximately
one. Also check that softmax of those logits matches softmax of
`[0, 1, 2]`.

**Checkpoint:** The test fails if the max-subtraction is removed, but passes
with the current stable formulation.

**Hint:** softmax does not change if the same constant is added to every logit.

## Lab 3 — Test KV slot reuse and isolation

**Read:** `KVCache::allocate`, `free`, `reset`, and `offset` in
[`cpp_core/src/kv_cache.cpp`](../cpp_core/src/kv_cache.cpp#L23). The public
class is in [`cpp_core/include/kv_cache.hpp`](../cpp_core/include/kv_cache.hpp#L9).

**Task:** Add a direct `KVCache` test with at least two slots. Allocate both,
write different key/value data into one slot, verify the second slot starts
zeroed, free/reallocate the first, and verify it was reset.

**Checkpoint:** Reuse must return a valid slot with no old sequence data
visible. Exhaustion should return `-1`.

**Hint:** the accessors return pointers to a `head_dim`-length contiguous
segment; use that layout in your assertions.

## Lab 4 — Validate weight sizes at finalize time

**Read:** `bind_weight` and `finalize` in
[`cpp_core/src/transformer.cpp`](../cpp_core/src/transformer.cpp#L22), and
the tiny fixture in [`cpp_core/tests/test_core.cpp`](../cpp_core/tests/test_core.cpp#L92).

**Task:** Add expected element-count validation for the required tensors.
Start with `tok_embeddings.weight`, `norm.weight`, and `output.weight`; then
extend the rule to one transformer layer. Add a negative test that binds one
tensor with the wrong number of elements and expects finalize to fail.

**Checkpoint:** Valid fixture remains accepted; undersized and oversized
tensors are rejected before `forward_step`.

**Hint:** For the embedding matrix the expected number is
`vocab_size * d_model`. Decide how you want to represent the dimensions of
each projection before writing a long chain of ad hoc comparisons.

## Lab 5 — Implement real top-k sampling

**Read:** `sample_argmax` in
[`cpp_core/src/sampler.cpp`](../cpp_core/src/sampler.cpp#L5), the C API
`llm_sample` in [`cpp_core/src/llm_c_api.cpp`](../cpp_core/src/llm_c_api.cpp#L95),
and Rust's `LlmEngine::sample` in
[`rust_server/src/ffi.rs`](../rust_server/src/ffi.rs#L142).

**Task:** Add a sampler implementation for `temperature == 0` (greedy) and
`top_k > 0`. Keep the initial version deterministic by selecting the highest
logit among the retained candidates; then design a follow-up that samples
from the filtered probabilities with a seeded PRNG.

**Checkpoint:** Greedy returns the largest logit. Top-k filtering never
selects an index outside the k highest logits. Ties have documented behavior.

**Hint:** Keep original token indices while sorting or partially selecting
candidate `(logit, token_id)` pairs.

## Lab 6 — Make `KvSession` unable to outlive its engine

**Read:** `LlmEngine` and `KvSession` in
[`rust_server/src/ffi.rs`](../rust_server/src/ffi.rs#L68) and
[`rust_server/src/ffi.rs`](../rust_server/src/ffi.rs#L176).

**Task:** Redesign the safe wrapper so a session retains a valid engine
ownership relationship for its entire lifetime. Choose either a borrowed
session with a Rust lifetime or shared ownership. Add a compile-time or unit
test demonstrating the supported usage and make `forward_step` reject a
session associated with a different engine if your design permits that case.

**Checkpoint:** Safe Rust code cannot drop the native model before session
cleanup.

**Hint:** The raw pointer itself does not encode ownership. Look at which Rust
owner must remain alive until `KvSession::drop`.

## Lab 7 — Bound active inference workers

**Read:** `Scheduler::new` and `try_submit` in
[`rust_server/src/scheduler.rs`](../rust_server/src/scheduler.rs#L36).

**Task:** Replace “spawn one blocking task for each dequeued request” with an
explicit maximum number of active workers. Preserve bounded-queue behavior
and return HTTP 429 when the queue cannot accept work. Add a test or small
instrumented run showing that active jobs never exceed the configured limit.

**Checkpoint:** Queue capacity and active-worker capacity are separate,
explicit limits.

**Hint:** A semaphore around `spawn_blocking` can cap concurrency, but think
through where permit acquisition occurs: before dequeuing or after.

## Lab 8 — Propagate worker failures through SSE

**Read:** `stream_completion` in
[`rust_server/src/api.rs`](../rust_server/src/api.rs#L246) and
`run_generation` in
[`rust_server/src/scheduler.rs`](../rust_server/src/scheduler.rs#L73).

**Task:** Make a failed generation visible to the streaming client instead of
always ending with `[DONE]`. Define an error event shape and test the event
order for success and failure. Keep cancellation separate from an internal
inference error.

**Checkpoint:** Successful streams end with `[DONE]`; failed streams report an
error and do not claim a normal successful completion.

**Hint:** The stream currently discards the oneshot receiver. Consider how to
select between token chunks and the generation result without blocking the
async runtime.

## Lab 9 — CUDA parity and transfer accounting

**Prerequisite:** CUDA Toolkit and a usable NVIDIA GPU. Configure with
`cmake -S . -B build -DLLM_ENABLE_CUDA=ON`.

**Read:** CUDA wrappers and kernels in
[`cpp_core/src/cuda_backend.cu`](../cpp_core/src/cuda_backend.cu#L20), plus
CPU dispatch in [`cpp_core/src/ops.cpp`](../cpp_core/src/ops.cpp#L17).

**Task:** Add an operator parity test that compares CUDA output against an
independently computed CPU reference for a larger input. Add timing or transfer
counters before attempting optimization.

**Checkpoint:** Results meet a documented FP32 error tolerance and the health
endpoint reports whether CUDA was compiled and a device is available.

**Hint:** A kernel-only speed comparison is misleading if you omit host/device
copies and synchronization.

## After the labs

Once these gaps are addressed, good next projects are:

- A PyTorch-generated tiny checkpoint and full-model numerical parity test.
- A persistent device-side weight/cache representation to avoid per-op copies.
- Batched prefill and cache-friendly/tiled GEMM.
- Correct incremental tokenizer decoding.
- Model-specific chat templates and OpenAI-compatible response semantics.
- Request telemetry for prefill/decode tokens per second.

## Start now

Do **Lab 1 only**. Make the test change, run CTest, then share your diff and
result. Before Lab 2, be ready to answer: why does adding a constant to all
elements leave LayerNorm output unchanged, but generally change RMSNorm output?
