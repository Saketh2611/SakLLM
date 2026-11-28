# 03 — Rust Serving, FFI, and Concurrency

This module follows a request from process startup to HTTP response and back
through cleanup. It also distinguishes Rust's safety guarantees from the
unsafe contracts the current FFI layer must uphold.

## 1. Crate and native build

[`Cargo.toml`](../rust_server/Cargo.toml#L1) declares a Rust 2021 binary. Key
dependencies:

- `tokio`: async runtime and channels.
- `axum`: HTTP router, JSON extraction, and SSE.
- `serde` / `serde_json`: JSON input and output.
- `memmap2` / `safetensors`: model file mapping and parsing.
- `tokenizers`: tokenizer JSON loading.
- `anyhow`: contextual error propagation.
- `tracing` / `tracing-subscriber`: startup and diagnostic logging.
- `async-stream`: build the SSE event stream.

[`build.rs`](../rust_server/build.rs#L4) tells Cargo when to rerun, adds
native search paths for `build`, `build/Debug`, and `build/Release`, links
`llm_core`, and copies the Debug DLL beside the Rust executable. It does not
compile the C++ library; run CMake first. It also only copies the Debug DLL,
which is a build integration limitation to remember when making a Release
deployment.

## 2. Process startup and CLI

`Cli::parse` in [`main.rs`](../rust_server/src/main.rs#L21) reads
`--model-dir`, `--host`, and `--port`; defaults are a tiny model path,
`127.0.0.1`, and port 3000. `main` initializes tracing, validates the model
directory, calls `loader::load_engine`, optionally loads `tokenizer.json`,
constructs the scheduler and shared API state, and binds an Axum listener.
See [`main.rs`](../rust_server/src/main.rs#L48).

Paths are interpreted relative to the process's current working directory.
The README runs Cargo from `rust_server`, so `../models/tiny-llama` resolves
from there. A path that works from the repository root may not work from a
different working directory.

## 3. Config and SafeTensors loading

`ModelConfig` in [`loader.rs`](../rust_server/src/loader.rs#L10) deserializes
the Llama-like config fields. `llm_config()` maps those Rust names into the C
ABI's `LlMConfig` names at [`loader.rs`](../rust_server/src/loader.rs#L29).
Optional values use defaults (`n_kv_heads = n_heads`,
`max_seq_len = 4096`, `rope_theta = 10000`, `rms_norm_eps = 1e-6`).

`load_engine` at [`loader.rs`](../rust_server/src/loader.rs#L96) does this:

1. Read and parse `config.json`.
2. Create the C++ model using `LlmEngine::create`.
3. Find files with the `.safetensors` extension.
4. Open each file and create an `Mmap` through an unsafe OS mapping call.
5. Parse tensor metadata with `SafeTensors::deserialize`.
6. Convert each tensor's byte view to an owned FP32 vector.
7. Bind the converted data pointer into the C++ model.
8. Call `finalize()` after all files have been visited.

`tensor_to_f32` at [`loader.rs`](../rust_server/src/loader.rs#L70) supports
F32, F16, and BF16. F16 and BF16 conversion helpers are at
[`loader.rs`](../rust_server/src/loader.rs#L44) and
[`loader.rs`](../rust_server/src/loader.rs#L66).

### Mapping is not the same as zero-copy

`Mmap::map` maps the file into the process address space, but this code then
decodes each tensor into `Vec<f32>`. C++ receives pointers to those vectors,
not directly to the mapped bytes. The outer `LlmEngine` retains
`weight_storage: Vec<Vec<f32>>` so the backing allocations survive as long as
the C++ model. The current path therefore uses a mapping plus a conversion
copy; it is not zero-copy.

The loader uses `filter_map(|entry| entry.ok())`, which drops directory-entry
errors instead of reporting them, and does not check tensor sizes against
model shapes. Those are worthwhile reliability exercises.

## 4. FFI: what `unsafe` means here

`LlMConfig` uses `#[repr(C)]` in
[`ffi.rs`](../rust_server/src/ffi.rs#L8), so Rust lays out fields in a
C-compatible way. `LlmModelOpaque` is opaque to Rust, and `LlmModelHandle` is
a raw pointer at [`ffi.rs`](../rust_server/src/ffi.rs#L21). The `extern "C"`
declarations at [`ffi.rs`](../rust_server/src/ffi.rs#L27) must exactly match
the C signatures in [`llm_c_api.h`](../cpp_core/include/llm_c_api.h#L35).

The `check` helper at [`ffi.rs`](../rust_server/src/ffi.rs#L59) turns nonzero
C status codes into Rust errors. `LlmEngine` owns the native handle and its
weight vectors at [`ffi.rs`](../rust_server/src/ffi.rs#L68). Its methods call
native functions inside `unsafe` blocks. `Drop` calls
`llm_model_destroy` at [`ffi.rs`](../rust_server/src/ffi.rs#L170).

### Pointer lifetime contract

`bind_weight` passes a pointer from a Rust `Vec<f32>` to C++ and then keeps
the vector in `weight_storage`. That is essential: C++ stores the pointer,
does not copy it, and will read it in future forward calls. If the vector were
dropped or reallocated, C++ would hold a dangling pointer.

`KvSession` owns a sequence slot and its `Drop` calls `llm_kv_free`; see
[`ffi.rs`](../rust_server/src/ffi.rs#L176). It currently stores a raw model
pointer without a Rust lifetime or an owning `Arc`. The safe wrapper therefore
allows a caller to drop `LlmEngine` before `KvSession`; that would make the
session's `Drop` call through a dangling pointer. The scheduler happens to
keep an `Arc<LlmEngine>` alive while it generates, but the wrapper's public
API does not enforce that invariant. Lab 6 asks you to design a safer API.

The manual `unsafe impl Send + Sync for LlmEngine` at
[`ffi.rs`](../rust_server/src/ffi.rs#L167) is a promise by the author, not a
proof. It asserts cross-thread access is sound. The C++ model's KV slot
allocator mutates shared state without a lock, so concurrent calls need
careful review before that `Sync` promise can be trusted.

## 5. Tokenizer and text chunks

`LlMTokenizer::from_file`, `encode`, and `decode` are in
[`tokenizer.rs`](../rust_server/src/tokenizer.rs#L8). Encoding returns IDs;
decoding token IDs to a Rust `String` guarantees valid UTF-8 output.

The streaming path decodes the entire prompt-plus-generated-ID list on each
step and sends only the suffix after the previous decoded string; see
[`scheduler.rs`](../rust_server/src/scheduler.rs#L113). This is safe from
splitting a UTF-8 code point because each decoded value is a complete String,
but it repeatedly decodes the full prefix and is not a true incremental
tokenizer decoder. If the new decoded string does not start with the old
string, the implementation sends the entire result as the new suffix.

When there is no tokenizer, `fallback_encode` maps UTF-8 bytes directly to
IDs at [`scheduler.rs`](../rust_server/src/scheduler.rs#L69). Fallback
decoding casts each token to one byte through `String::from_utf8_lossy`; this
is a demo fallback, not a correct general text tokenizer.

## 6. Request queue and blocking inference

`GenerationRequest` carries the prompt IDs, sampling settings, cancellation
flag, result oneshot sender, and optional token sender. It is defined in
[`scheduler.rs`](../rust_server/src/scheduler.rs#L8).

`Scheduler::new` creates a bounded Tokio MPSC channel at
[`scheduler.rs`](../rust_server/src/scheduler.rs#L36). A receiver task takes
each request and calls `tokio::task::spawn_blocking` so synchronous C++ math
does not run directly on a Tokio async worker. The request sender uses
`try_send` at [`scheduler.rs`](../rust_server/src/scheduler.rs#L62); a full
channel becomes an error that the HTTP layer maps to HTTP 429.

### Important distinction: bounded queue versus bounded workers

The receiver immediately removes a message and starts a new
`spawn_blocking` task. That means the channel only limits the short-lived
waiting queue; it does not cap the number of active blocking generation tasks.
Tokio's blocking pool may queue or grow work independently. This is not yet a
fixed-size inference worker pool.

Also, each request calls `llm_kv_alloc` against the same `LlamaModel`. The C++
slot allocator's `occupied_` vector has no mutex. With multiple simultaneous
requests, slot allocation/free can race. A production scheduler should bound
active inference workers and synchronize ownership of KV slots or give each
worker an isolated engine/cache.

## 7. KV lifecycle and cancellation

`generate` creates `KvSession` before prompt processing and keeps it in a
local variable at [`scheduler.rs`](../rust_server/src/scheduler.rs#L82). When
that function returns or errors, Rust drops the session and calls C++
`llm_kv_free`. This RAII scope is the cleanup path.

The worker checks `cancelled` between prompt tokens and generated tokens.
`CancellationGuard::drop` sets the atomic flag at
[`api.rs`](../rust_server/src/api.rs#L161), and the SSE stream owns that guard
at [`api.rs`](../rust_server/src/api.rs#L246). If a client disconnects and
drops the stream, the guard signals the worker; after the worker notices, its
local `KvSession` drops.

Cancellation is cooperative, not preemptive: a currently executing C++
forward step must return before the next check runs. The non-streaming request
path does not install this guard. The streaming worker's result oneshot
receiver is also immediately dropped, so worker errors are not currently
forwarded to the SSE client. These are important end-to-end behavior gaps.

## 8. HTTP request and response path

`CompletionRequest` and `ChatMessage` are Serde input structs at
[`api.rs`](../rust_server/src/api.rs#L35). `prompt_text` either takes a plain
prompt or joins chat messages as `"role: content"` lines at
[`api.rs`](../rust_server/src/api.rs#L98). This is a minimal prompt format,
not a model-specific chat template.

`completions` branches to the streaming route when `stream` is true at
[`api.rs`](../rust_server/src/api.rs#L210). Otherwise, `submit` encodes the
prompt, queues a request, waits on a oneshot, and returns generated IDs; see
[`api.rs`](../rust_server/src/api.rs#L167). The JSON response includes a
choice and prompt/completion/total token counts.

`stream_completion` creates a token MPSC channel and wraps its receiver in
`async_stream::stream!` at [`api.rs`](../rust_server/src/api.rs#L246). Axum's
`Sse` turns each `Event::data(...)` into the wire format:

```text
data: {"choices":[{"delta":{"content":"..."}}]}

data: [DONE]
```

The `[DONE]` event is emitted once the token channel closes. The handler
currently does not await or inspect the worker's result channel, so a failed
generation can look like a normally completed stream. The named
`_result_rx` binding stays alive until the handler returns, then is dropped
without observing its result.

`chat_completions` delegates to the same completion handler at
[`api.rs`](../rust_server/src/api.rs#L290). This gives a chat route, but the
response shape is still a text-completion shape rather than full OpenAI
ChatCompletion semantics.

`health` returns model dimensions and `gpu_available`; however,
`active_kv_slots` is hard-coded to zero at
[`api.rs`](../rust_server/src/api.rs#L114).

## 9. A complete request trace

Try tracing a non-streaming request:

1. Axum deserializes JSON into `CompletionRequest`.
2. `prompt_text` obtains a string.
3. `encode_fallback_or` calls the tokenizer or byte fallback.
4. `Scheduler::try_submit` puts a `GenerationRequest` on the queue.
5. The receiver launches blocking `generate`.
6. `generate` allocates `KvSession`, prefills token IDs, samples and decodes
   generated IDs.
7. The result oneshot sends IDs to `submit`.
8. The handler builds JSON and calculates token usage.
9. `KvSession::drop` releases the slot.

For the streaming case, token strings travel on a second MPSC channel and
become SSE events. The result oneshot is not consumed in the current
streaming handler.

## End-of-module practice

Draw two timelines: one for a successful streaming request and one where the
browser disconnects after the first token. Mark who owns the KV slot at every
point, which channel closes, when the atomic flag changes, and when `Drop`
runs. Then identify which current behavior is not guaranteed by the code.

**Coding task:** continue to Lab 6 (safe engine/session lifetime) or Lab 7
(bounded workers) in [module 04](04_HANDS_ON_CODING_LABS.md).
