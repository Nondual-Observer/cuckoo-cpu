# Cuckoo CPU & Mobile Metal (Qwen3.5-4B · 2.51 GB Engine for CPU, iPhone, iPad, and Mac)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Hugging Face Weights (2.51 GB)](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Weights:** [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) (`qwen35-Cuckoo-cpu-mini.sph` + `tokenizer.json`)  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

Cuckoo pairs a standalone C++17 and pure-C11 CPU inference engine (Windows 11, Linux, and macOS on x86_64 and ARM64) with a native Swift Package for Apple Metal GPUs on iPhone, iPad (iOS 17+), and Mac (macOS 14+). Both engines read the same 2.51 GB weight container `qwen35-Cuckoo-cpu-mini.sph`, which is 235 – 507 MB smaller than standard 2.74 – 3.01 GB 4-bit GGUF files while keeping the native Multi-Token Prediction draft module inside the same file. Full architectural details, benchmarks, and limitations are documented in the [release article](article/ARTICLE_EN.md).

![Model Specifications: Qwen3.5-4B Cuckoo](cards/01_specs_en.png)

*Weight size drops 3.7x from 9.32 GB in 16-bit BF16 to a single 2.51 GB container combining Walsh-Hadamard rotated feed-forward blocks, 32 protected 8-bit output projections, an embedded draft module, and two-contour loop control.*

## Key Results

### Runtime Memory Without GPU

On pure CPU at an 8,192-token context, Cuckoo cuts peak host RAM by 4.3x on Intel Xeon x86 (3.0 GB vs. 12.8 GB in 16-bit PyTorch and 6.2 GB in 4-bit GGUF) and by 4.0x on 8-core ARM64 (3.0 GB vs. 12.1 GB). Even at a full 32,768-token window, peak host RAM stays at 3.6 GB, fitting inside standard 8 GB and 16 GB laptops without swapping.

![Pure-CPU Runtime Memory](cards/02_memory_cpu_en.png)

### Pure-CPU Speed on x86_64 and ARM64

On an Intel Xeon Platinum 8488C host without GPU (2 physical cores, AVX-512 VNNI), native 512-bit integer kernels paired with bit-exact embedded Multi-Token Prediction accelerate decoding to 8.1 tok/s on code (1.7x vs. 4.9 tok/s in 4-bit GGUF), 10.0 tok/s at an 8K context (2.1x vs. 4.7 tok/s GGUF and 7.7x vs. 1.3 tok/s in 16-bit PyTorch), and 11.0 tok/s on math (2.2x vs. GGUF), while cutting 8K peak RAM from 6.2 GB to 3.0 GB. On a 4-core (8-thread) AMD EPYC 7B12 AVX2 host, decoding reaches 13.7 – 14.1 tok/s on code, 15.1 – 17.9 tok/s at 8K context (1.7x vs. 10.8 tok/s GGUF at 8 threads), and 19.8 tok/s on math (`benchmarks/xeon8488c_avx512_3way_verified.json`, `benchmarks/epyc_4core_avx2_v12_verified.json`).

![Pure-CPU Decode Speed on Intel Xeon x86_64 AVX-512 VNNI](cards/03_speed_cpu_x86_en.png)

*On x86_64 long contexts from 512 to 7,346 tokens, Cuckoo holds flat prompt prefill (25 – 27 tok/s on 2-core Xeon 8488C and 37 – 40 tok/s on 4-core EPYC) with 100% 2-hop needle recall; on Sapphire Rapids AMX hardware, repacked GGUF GEMM (37 – 43 tok/s) and oneDNN AMX BF16 (38 – 60 tok/s) remain faster on pure prefill.*

On 8 ARM64 cores with Metal GPU completely disabled (0% GPU) and using the exact same 51-token prompt across all three engines, direct INT8 dot-product kernels with bit-exact speculative drafting double both decode (48 vs. 23 tok/s) and prompt processing (174 vs. 82 tok/s) relative to standard 4-bit GGUF, while running 7.5x faster on decode than 16-bit PyTorch.

![Pure-CPU Speed on 8-Core ARM64 NEON](cards/03b_speed_cpu_arm_en.png)

*The ARM64 CPU backend targets GPU-less ARM cloud servers (AWS Graviton, Ampere), edge boards such as Raspberry Pi 5, and Windows-on-ARM laptops, using Apple M1 Max strictly as an 8-core ARM64 CPU test stand with Metal disabled. On long contexts up to 32,768 tokens, Cuckoo sustains 169 tok/s prompt processing and 38 to 59 tok/s decode with 100% 2-hop needle recall (`benchmarks/arm64_cpu_1k_32k_verified.json`).*

### Mobile and Desktop Apple Metal GPU (`apple_metal/`)

For iPhone (8 GB RAM or higher), iPad, and Apple Silicon Mac, the `apple_metal/` Swift Package runs the same 2.51 GB container directly on Apple Metal GPU. On an Apple Silicon test stand with zero swap growth, the container loads in 1.8 s at 2.58 GB peak Metal memory (2.79 GB total process memory), processes prompts at 491 tok/s at 1.2K tokens and 462 tok/s at 4.6K tokens (2.9x faster than 8-core ARM64 CPU, 100% needle recall), and decodes at 30.5 tok/s on code and 37.3 tok/s on math with 78% draft acceptance.

### Full-Split 32K Reasoning Benchmarks (Identical Grader)

Each benchmark below is scored under one identical grader and one three-way cutoff auditor (ceiling hits, repetition loops, and duplicate `</think>` tags) at a 32,768-token ceiling across 820 public tasks. Standard 4-bit GGUF Q4_K_M measurements on the exact same 820 tasks at 32K are currently in progress and will be added as the third bar on all five charts once completed.

![MATH-500 L4-L5 32K](cards/04_b01_math500_32k_en.png)

On the hardest levels 4 – 5 of MATH-500, Cuckoo stays on par with 16-bit in accuracy, completed reasoning length, and low cutoff rate (reaching 91.0% on the full 500-problem split). Standard 4-bit GGUF 32K evaluation is currently in progress.

![GPQA Diamond 32K](cards/04_b02_gpqa_diamond_32k_en.png)

On graduate-level science problems in GPQA Diamond, Cuckoo generates longer reasoning chains than 16-bit and hits the 32K ceiling more often, which explains the accuracy gap visible directly in the cutoff bar. Standard 4-bit GGUF 32K evaluation is currently in progress.

![AllenAI IFBench 32K](cards/04_b03_ifbench_32k_en.png)

Under the official AllenAI Prompt Strict grader at the same 32K ceiling across all 300 tasks, both builds match in accuracy while Cuckoo cuts the total cutoff rate relative to 16-bit. Standard 4-bit GGUF 32K evaluation is currently in progress.

![AIME 2025 32K](cards/04_b04_aime2025_32k_en.png)

On AIME 2025, both models exhaust the 32K window on roughly a third of the exam, with Cuckoo holding statistical parity in accuracy and slightly fewer ceiling hits. Standard 4-bit GGUF 32K evaluation is currently in progress.

![AIME 2026 32K](cards/04_b05_aime2026_32k_en.png)

On AIME 2026, Cuckoo finishes more Olympiad chains inside the 32K ceiling at comparable token length; on a 30-problem exam, a gap of two problems lies inside single-run variance. Standard 4-bit GGUF 32K evaluation is currently in progress. Machine-readable certificates live in [`benchmarks/identical_grader_32k_audit.json`](benchmarks/identical_grader_32k_audit.json).

## Weight Containers and Prebuilt Binary SDK

| File | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-4b-cuckoo-v4-q5q6.sph` | Unified v4 5-bit/6-bit weights + embedded MTP (Metal, CUDA, CPU) | 3.30 GB (3,300,123,584 bytes) | `5139e11f0359d9086cf50b86049c2fdca3200d2b401eb8f3867933c3facb09ea` |
| `qwen35-Cuckoo-cpu-mini.sph` | Compact 4-bit/8-bit CPU & iOS weights + embedded MTP | 2.51 GB (2,506,083,968 bytes) | `ae1add5a6a8df5ce07343937bfefb6bfd68a16ba08ced883d3956f70c26e0240` |
| `tokenizer.json` | Standard Qwen3.5-4B BPE vocabulary | 12.81 MB (12,807,982 bytes) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| cuckoo-engine-bin-macos-arm64-metal.tar.gz | Prebuilt macOS Apple Silicon binary SDK (Metal + NEON) | 1.22 MB (1,218,144 bytes) | `176a3002e3e075f685266c7f9b559d5900d337b3df22b239378ef6cb25021fcb` |
| cuckoo-engine-bin-linux-x86_64-cuda.tar.gz | Prebuilt Linux x86_64 binary SDK (NVIDIA CUDA + AVX2) | 8.35 MB (8,352,848 bytes) | `b34fdcbc53b25b6acc68acb7db515315c5f1f805ca9a46f73bb2d6982b62d486` |
| cuckoo-engine-bin-linux-x86_64-cpu.tar.gz | Prebuilt Linux x86_64 binary SDK (Pure CPU AVX2) | 1.17 MB (1,171,423 bytes) | `aee308041b9266fab2791509e2771a25002aa7713bdfe4b12f62111c831c6127` |

## Build and Quickstart

### Prebuilt Unified Binary SDK (Apple Metal, NVIDIA CUDA, CPU, and Python)

```bash
# 1. Download unified v4 weights, tokenizer, and prebuilt binary bundle
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-4b-cuckoo-v4-q5q6.sph tokenizer.json --local-dir ./weights

tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz

# 2. Run 32K thinking or instant direct mode via cuckoo_llm (auto-reads embedded passport)
./cuckoo-engine-bin-macos-arm64-metal/bin/cuckoo_llm \
  --model ./weights/qwen35-4b-cuckoo-v4-q5q6.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mtp on \
  --prompt "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 3. Zero-dependency Python ctypes SDK (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel("./weights/qwen35-4b-cuckoo-v4-q5q6.sph", lib_path="./cuckoo-engine-bin-macos-arm64-metal/lib/libsph_shared.dylib") as m:
    print("Arch:", m.arch_id, "| Passport max_new_tokens:", m.passport.max_new_tokens)
'
```

### Standalone C++17 / C11 CPU Engine (Windows 11, Linux, macOS)

```bash
# 1. Build native CPU engine (auto-detects AVX-512 VNNI, AVX-VNNI, AVX2, or ARM64 NEON)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/cuckoo_build --config Release --parallel
ctest --test-dir /tmp/cuckoo_build -C Release --output-on-failure

# 2. Download 2.51 GB weights, tokenizer, and config from Hugging Face
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-Cuckoo-cpu-mini.sph tokenizer.json config.json --local-dir ./weights

# 3. Direct answer mode or 32K thinking mode
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4 \
  --no-think -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."

/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 8 \
  -c 32768 --fast-prefill 1 --think -n 32768 -p "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 4. Local OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)
/tmp/cuckoo_build/cuckoo -m ./weights/qwen35-Cuckoo-cpu-mini.sph -k ./weights/tokenizer.json -t 4 \
  -c 8192 --low-priority -s @configs/system_prompt_c11_dx12.txt --serve 8080

# 5. Reproduce full-split 32K benchmarks
python3 eval.py --model ./weights/qwen35-Cuckoo-cpu-mini.sph --tokenizer ./weights/tokenizer.json \
  --binary /tmp/cuckoo_build/cuckoo --dataset ./prompts.jsonl --out ./traces_32k.jsonl --threads 8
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

### Native Apple Metal GPU for iOS 17+ and macOS 14+ (`apple_metal/`)

Add `apple_metal/` as a Swift Package in Xcode (`File -> Add Package Dependencies...`) for iPhone, iPad, or Mac apps (enable the `com.apple.developer.kernel.increased-memory-limit` entitlement on 8 GB RAM iPhones), or build and test the macOS Apple Silicon CLI from the terminal:

```bash
# Build Release Metal CLI and run all 6 weight-free GPU kernel tests (no 2.51 GB file needed)
cd apple_metal
xcodebuild -scheme cuckoo-metal -configuration Release -destination 'platform=macOS,arch=arm64' -derivedDataPath /tmp/cuckoo_metal_dd build
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# Run Metal GPU inference using the same 2.51 GB .sph container
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal \
  -m ../weights/qwen35-Cuckoo-cpu-mini.sph -k ../weights/tokenizer.json \
  -n 256 -p "Write a lock-free SPSC ring buffer in pure C11 stdatomic.h."
```

See [apple_metal/README.md](apple_metal/README.md) for SwiftUI streaming integration and iOS deployment notes.

## Repository Layout

- `apple_metal/`: standalone Swift Package (`Cuckoo4BMetal` library, `cuckoo-metal` CLI, and weight-free Metal GPU tests) for iOS 17+ and macOS 14+.
- `article/`: main release article ([EN](article/ARTICLE_EN.md), [RU](article/ARTICLE_RU.md)).
- `include/` and `python/`: frozen C11 runtime headers (`include/sph/*.h`), standalone CPU header (`cuckoo_api.h`), and zero-dependency Python ctypes SDK (`python/cuckoo_engine.py`).
- `src/`: standalone C++17 CPU engine (`cuckoo_simd.hpp`, `cuckoo_model.hpp`, `cuckoo_api.cpp`).
- `tests/` and `eval.py`: SIMD/ABI/MTP unit tests and 32K JSONL benchmark harness.
- `examples/` and `configs/`: Win32 C11 embedding demo (`win32_c_embed_demo.c`, `run_fireapi_win11.bat`) and pinned system prompt contract.
- `cards/`, `benchmarks/`, `verification/`: bilingual charts, JSON benchmark certificates, and integrity checker.

## Supporting the Research

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

Released under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)) for non-commercial research, academic, and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Upstream base model Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) is attributed under Apache License 2.0, Section 4.
