# SakLLM

SakLLM is an end-to-end LLM inference project with a C++20 compute core and a
Rust Axum serving backend.

For a guided, hands-on walkthrough of the math and implementation, start at
[curriculum/00_INDEX_AND_ROADMAP.md](curriculum/00_INDEX_AND_ROADMAP.md).

## Prerequisites

- Windows with Visual Studio 2022 Build Tools or another C++20 toolchain
- CMake 3.20+
- Rust 1.85+
- Python 3.10+ for weight export scripts

## Build the C++ core

```powershell
cd C:\Users\v.saketh\Desktop\SakLLM
cmake -S . -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
```

The shared library is emitted at `build/Debug/llm_core.dll`.

### Optional NVIDIA CUDA backend

Install an NVIDIA GPU driver and CUDA Toolkit (including `nvcc`), then configure
and build the core with CUDA enabled. On Visual Studio, select the matching
CUDA toolset explicitly. These commands target an RTX 3050 (`sm_86`) with CUDA
13.5; adjust the toolkit path, Visual Studio generator/toolset, and architecture
for your machine:

```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
$env:CUDA_PATH_V13_5 = $env:CUDA_PATH
$env:Path = "$env:CUDA_PATH\bin;$env:Path"

cmake -S . -B build-cuda-vs `
  -G "Visual Studio 18 2026" `
  -T cuda=13.5 `
  -DLLM_ENABLE_CUDA=ON `
  -DCMAKE_CUDA_ARCHITECTURES=86-real `
  "-DCMAKE_CUDA_COMPILER=$env:CUDA_PATH\bin\nvcc.exe"
cmake --build build-cuda-vs --config Debug
ctest --test-dir build-cuda-vs -C Debug --output-on-failure
```

Stop any already running SakLLM server before rebuilding/restarting it. Cargo's
build script prefers the CUDA DLL in `build-cuda-vs/Debug` and copies it beside
the Rust executable. Then run the Rust server normally. The `/health` response reports
`gpu_available: true` when CUDA support was compiled in and a CUDA device is
available. Without CUDA or a usable device, the engine uses the CPU kernels.

The initial CUDA backend prioritizes FP32 correctness and is not yet optimized
for inference throughput: each operation copies its inputs to the GPU and
copies its result back. Keeping weights and the KV cache resident on-device is
a future performance improvement.

The host-side `build` directory must be configured with
`-DLLM_ENABLE_CUDA=ON` before building the server for CUDA; rebuilding the Rust
crate alone does not enable GPU kernels. The current kernels are a prototype,
so use a small model and monitor VRAM usage on GPUs with limited memory.

## Build and check the Rust server

```powershell
cd C:\Users\v.saketh\Desktop\SakLLM\rust_server
cargo check
cargo test
cargo clippy --all-targets -- -D warnings
```

## Model directory

For a ready-to-run local smoke test, export the included deterministic tiny model:

```powershell
python scripts/export_test_weights.py
```

This creates `models/tiny-llama/config.json`, `model.safetensors`, and
`tokenizer.json`.

Place model files in one directory, for example:

```text
models/tiny-llama/
├── config.json
├── tokenizer.json
└── model.safetensors
```

`config.json` should use HuggingFace-style Llama fields:

```json
{
  "vocab_size": 128,
  "hidden_size": 32,
  "intermediate_size": 64,
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 4,
  "max_position_embeddings": 128,
  "rope_theta": 10000.0,
  "rms_norm_eps": 1e-6
}
```

Safetensors tensors must use names compatible with the C++ engine:

```text
tok_embeddings.weight
norm.weight
output.weight
layers.<n>.attention_norm.weight
layers.<n>.attention.wq.weight
layers.<n>.attention.wk.weight
layers.<n>.attention.wv.weight
layers.<n>.attention.wo.weight
layers.<n>.ffn_norm.weight
layers.<n>.feed_forward.w1.weight
layers.<n>.feed_forward.w2.weight
layers.<n>.feed_forward.w3.weight
```

## Run the server

```powershell
cd C:\Users\v.saketh\Desktop\SakLLM\rust_server
cargo run -- --model-dir ../models/tiny-llama --host 127.0.0.1 --port 3000
```

For an optimized server build:

```powershell
cargo run --release -- --model-dir ../models/tiny-llama --host 127.0.0.1 --port 3000
```

Copy `llm_core.dll` beside the Rust executable if running it outside Cargo:

```powershell
Copy-Item ..\build\Debug\llm_core.dll .\target\debug\
```

## API

Open `http://127.0.0.1:3000/` for a simple server status page.

Health check:

```powershell
curl http://127.0.0.1:3000/health
```

Text completion:

```powershell
$body = @{
    prompt = "Hello world"
    max_tokens = 16
    temperature = 0.8
    top_p = 0.95
    top_k = 40
    stream = $false
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:3000/v1/completions" `
  -ContentType "application/json" `
  -Body $body
```

Streaming completion:

```powershell
$body = @{
    prompt = "Hello world"
    max_tokens = 16
    stream = $true
} | ConvertTo-Json -Compress

$body | curl.exe --no-buffer -X POST `
  "http://127.0.0.1:3000/v1/completions" `
  -H "Content-Type: application/json" `
  --data-binary "@-"
```

Chat completion:

```powershell
$body = @{
    messages = @(
        @{ role = "user"; content = "Hello world" }
    )
    max_tokens = 16
    stream = $false
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:3000/v1/chat/completions" `
  -ContentType "application/json" `
  -Body $body
```

Streaming responses use Server-Sent Events:

```text
data: {"choices":[{"delta":{"content":"..."},"index":0}]}

data: [DONE]
```
