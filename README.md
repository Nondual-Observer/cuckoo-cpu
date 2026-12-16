# Cuckoo CPU & Mobile Metal (Qwen3.5-4B · 2.51 GB Engine for CPU, iPhone, iPad & Mac)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Hugging Face Weights (2.51 GB)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Weights:** [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) (`qwen35-Cuckoo-cpu-mini.sph` + `tokenizer.json`)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

Cuckoo combines a standalone, zero-dependency C++17 and pure-C11 embeddable CPU engine (Windows 11, Linux, macOS x86_64 AVX2 and ARM64 NEON SDOT) with a native Swift Package for Apple Metal GPU on iPhone, iPad (iOS 17+), and Mac (macOS 14+), both running the exact same single 2.51 GB container `qwen35-Cuckoo-cpu-mini.sph` (507 MB smaller than standard 3.01 GB Q4_K_M GGUF while embedding the native Multi-Token Prediction draft module inside). Full architectural forensics, two-contour loop de-resonance, and protocols are detailed in the [release article](article/ARTICLE_EN.md).

![Model Specifications: Qwen3.5-4B Cuckoo CPU](cards/01_specs_en.png)

*Qwen3.5-4B shrinks 3.72x from 9.32 GB in 16-bit BF16 to a single 2.51 GB `.sph` v4 file combining FWHT-64 + ALS-4 rotated down-projections, 32 protected 8-bit output projections, an embedded MTP draft head, and two-contour KV + SSM loop protection.*

- **Pure-CPU Runtime Memory (Intel Xeon x86_64 and 8-Core ARM64):** without a GPU, Cuckoo cuts peak host RAM 3.63x on Intel Xeon (2.89 GB vs. 10.49 GB) and 4.00x on 8-core ARM64 (3.02 GB vs. 12.05 GB at 8K context; 3.60 GB at full 32,768 tokens).

![Pure-CPU Runtime Memory](cards/02_memory_cpu_en.png)

- **Pure-CPU Speed on x86_64 AVX2 (1 Physical Intel Xeon Core, 2 Threads):** standalone C++17 AVX2 accelerates decode 3.79x over 16-bit (3.26 tok/s on C11 code and 3.48 tok/s on math reasoning vs. 0.86 tok/s) and accelerates prefill 4.64x (6.92 vs. 1.49 tok/s).

![Pure-CPU Speed on Intel Xeon x86_64 AVX2](cards/03_speed_cpu_x86_en.png)

- **Pure-CPU Speed on ARM64 NEON with SDOT (8 Cores, 0% GPU):** zero-unpack SDOT + bit-exact MTP reaches 58.8 tok/s decode (2.61x faster than llama.cpp Q4_K_M at 22.6 tok/s and 9.23x faster than 16-bit PyTorch) while sustaining 168.5 tok/s prefill at 32,768 tokens.

![Pure-CPU Speed on 8-Core ARM64 NEON with SDOT](cards/03b_speed_cpu_arm_en.png)

*Why ARM64 CPU matters and why the gap is so wide: our C++17 ARM64 engine targets GPU-less ARM cloud servers (AWS Graviton, Ampere), edge boards like Raspberry Pi 5, smartphones, and Windows-on-ARM laptops, using Apple M1 Max strictly as an 8-core ARM64 CPU stand with Metal disabled (0% GPU). ARM64 offers 32 vector registers and native single-instruction INT8 dot products (`vdotq_s32` SDOT), beating Apple Accelerate FP32 BLAS unpacking by +39.4% while PyTorch CPU lacks native BF16 matrix instructions on M1.*

- **Mobile & Desktop Apple Metal GPU (`apple_metal/`, iOS 17+ & macOS 14+):** 18 custom Metal GPU v3 kernels (128-byte coalesced Q4_LUT16 GEMV, hardware `simdgroup_matrix` Tensor-Core GEMM, fused GQA FlashAttn256, strict FP32 24-layer GatedDeltaNet, pre-allocated Slab-KV, and speculative MTP + Lookup) stream-load the same 2.51 GB container in 1.75 s at 2.58 GB peak Metal memory (2.79 GB total footprint, fitting inside 8 GB RAM iPhones), reaching 491.0 tok/s prefill (461.8 tok/s at 4,567 tokens with 100% NIAH recall, 2.9x faster than 8-core ARM64 CPU) and 30.5 to 37.3 tok/s decode with 78.2% MTP acceptance. Weight-free kernel unit tests (`cuckoo-metal --self-test`) pass on Apple Silicon at 495.8 GB/s effective Q4 GEMV bandwidth and compile cleanly for iOS arm64.

- **Full-Split 32,768-Token Benchmarks (0% Artificial Thinking Cutoffs):** across 1,270 full-split problems at a 32,768-token ceiling, Cuckoo scores 91.00% on MATH-500, 68.69% on GPQA Diamond, 56.33% strict (59.00% loose) on IFBench-300, 89.63% on HumanEval-164, and 63.33% on AIME 2025 (69.84% 4-split mean vs. 68.45% 16-bit reference), with 0 duplicate `</think>` tags and 0 loops on the 15-task blind 32K holdout test.

![Full-Split 32K Benchmarks](cards/04_benchmarks_32k_en.png)

## Full-Split 32K Benchmark Summary (32,768 Ceiling, 0 Thinking Budget Cap)

| Benchmark (100% Split) | 16-bit BF16 Ref ↑ | **Cuckoo 4-bit SPH ↑** | Closed `</think>` |
| :--- | :---: | :---: | :---: |
| MATH-500 (500) | 84.5% | **91.00%** | 98.4% |
| GPQA Diamond (198) | 67.6% | **68.69%** | 85.9% |
| IFBench Strict (300) | 59.2% | **56.33%** | 90.7% |
| AIME 2025 (30, 32K) | 62.5% | **63.33%** | 66.7% |
| **4-Split Mean (1,028)** | **68.45%** | **69.84%** | **0 multi-`</think>`** |
| HumanEval (164) | n/a | **89.63%** | 100.0% |
| AIME 2026 (30, 32K) | n/a | **70.00%** | 76.7% |
| CodeCheck-48 (4 langs) | n/a | **81.25%** | 100.0% |

*Evaluated at 100% split coverage under a 32,768-token context and generation ceiling (temperature 0.75, top-p 0.95, top-k 20, presence penalty 0.75) with zero thinking budget cutoffs. Machine-readable certificates live in [`benchmarks/`](benchmarks/).*

## Weight Container

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-Cuckoo-cpu-mini.sph` | 4-bit/8-bit text-only weights + embedded MTP (`SPH4CPU v4`) | 2.51 GB (2,506,083,968 bytes) | `ae1add5a6a8df5ce07343937bfefb6bfd68a16ba08ced883d3956f70c26e0240` |
| `tokenizer.json` | Standard Qwen3.5-4B BPE vocabulary | 12.81 MB (12,807,982 bytes) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |

## Build and Quickstart (Zero External Dependencies)

```bash
# 1. Build native C++17 / C11 engine (Windows 11 MSVC, Linux GCC/Clang AVX2, or macOS/Linux ARM64)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cuckoo_build --config Release --parallel
ctest --test-dir /tmp/cuckoo_build -C Release --output-on-failure

# 2. Download 2.51 GB .sph weights and tokenizer.json from Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU   qwen35-Cuckoo-cpu-mini.sph tokenizer.json --local-dir ./weights

# 3. Instant non-thinking CLI generation or 32K long-context analysis
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4   --no-think -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."

/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 8   -c 32768 --fast-prefill 1 --think -n 32768 -p "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 4. Start local OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4   -c 8192 --low-priority -s @configs/system_prompt_c11_dx12.txt --serve 8080

# 5. Reproduce full-split 32K benchmarks
python3 eval.py --model ./weights/qwen35-Cuckoo-cpu-mini.sph --tokenizer ./weights/tokenizer.json   --binary /tmp/cuckoo_build/cuckoo --dataset ./prompts.jsonl --out ./traces_32k.jsonl --threads 8
```

### Pure C11 / Win32 / DirectX 12 Embedding (`include/cuckoo_api.h`)

```c
#include "cuckoo_api.h"

CuckooEngine *eng = cuckoo_load("qwen35-Cuckoo-cpu-mini.sph", "tokenizer.json", 4, 8192);
cuckoo_set_low_priority(eng, 1); /* keep 60 FPS render thread jitter-free */
cuckoo_set_fast_prefill(eng, 1); /* 0 = dense, 1 = CAT(0) 1-Pole Q8, 2 = Turbo */
cuckoo_set_system_prompt(eng, "You are an embedded game command assistant.");

CuckooGenParams gp = cuckoo_default_params(0); /* 0 = instant no_think, 1 = 32K think */
cuckoo_generate(eng, "Spawn guard_01 at (12.5, 0, -4)", 0, &gp, my_stream_cb, NULL, NULL, 0, &stats);
cuckoo_free(eng);
```

### Native Apple Metal GPU for iOS 17+ (iPhone / iPad) and macOS 14+ (`apple_metal/`)

Add `apple_metal/` as a Swift Package in Xcode (`File -> Add Package Dependencies...`) for iOS 17+ / macOS 14+ apps (enable `com.apple.developer.kernel.increased-memory-limit` on 8 GB RAM iPhones), or build and verify the standalone macOS Apple Silicon CLI and weight-free GPU kernel tests from the terminal:

```bash
# Build Release Metal CLI & verify all 6 custom Metal GPU kernel suites (no 2.51 GB .sph needed)
cd apple_metal
xcodebuild -scheme cuckoo-metal -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/cuckoo_metal_dd build
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# Run inference on Apple Metal GPU using the exact same 2.51 GB .sph container
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal \
  -m ../weights/qwen35-Cuckoo-cpu-mini.sph -k ../weights/tokenizer.json \
  -n 256 -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."
```

See [apple_metal/README.md](apple_metal/README.md) for SwiftUI streaming integration and iOS deployment notes.

## Repository Layout

- `apple_metal/`: standalone Swift Package (`Cuckoo4BMetal` library + `cuckoo-metal` CLI + weight-free GPU `XCTest` suite) for iPhone, iPad (iOS 17+), and macOS Apple Silicon Metal GPU.

- `article/`: main release article ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)).
- `include/`: pure-C11 embeddable header (`cuckoo_api.h`).
- `src/`: zero-dependency C++17 engine (`cuckoo_simd.hpp`, `cuckoo_model.hpp`, `cuckoo_api.cpp`).
- `tests/` and `eval.py`: standalone `-Werror` SIMD/ABI/MTP test suite and 32,768-ceiling JSONL benchmark harness.
- `examples/` and `configs/`: Win32 C11 embedding demo (`win32_c_embed_demo.c`) and pinned C11 / DirectX 12 system contract.
- `cards/`, `benchmarks/`, `verification/`: bilingual PNG cards and machine-readable benchmark certificates.

## Supporting the Research

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

Released under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)) for non-commercial research, academic, and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Upstream base model Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) is attributed under Apache License 2.0, Section 4.
