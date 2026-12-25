# Cuckoo on Qwen3.5-4B (2.55 GB Container for CUDA, Metal, and CPU)

[![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v0.2.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v0.2.0) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[Русский README](README_RU.md)** · **[Release Article (EN)](article/ARTICLE_EN.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Cuckoo Runtime v0.2.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v0.2.0)** · **[Cuckoo Collection](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)**

> **Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Base model:** [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0)  
> **Inference Runtime (CUDA, Metal, CPU):** [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) · **Weights:** `qwen35-4b-cuckoo-v2-s63.sph` + `tokenizer.json`  
> **Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

This release packages the hybrid reasoning model Qwen3.5-4B into a single 2.55 GB spherical 4-bit container (`qwen35-4b-cuckoo-v2-s63.sph`) built with zero external calibration corpora and zero fine-tuning. The file bundles an embedded 15-tensor Multi-Token Prediction (MTP) draft module, protected 8-bit critical projections, FP32 recurrent gates, and 4-bit spherical KV cache support up to 262,144 tokens under [Cuckoo Runtime v0.2.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v0.2.0) across NVIDIA CUDA, Apple Silicon Metal, and x86_64/ARM64 CPUs. Architecture, methodology, and limitations are covered in the [release article](article/ARTICLE_EN.md).

![Qwen3.5-4B Cuckoo Model Specifications](cards/01_specs_en.png)

*Weight storage shrinks 3.7x from 9.32 GB (16-bit BF16) to a single 2.55 GB container with embedded MTP drafting, 4-bit spherical context cache, and built-in loop control.*

## Key Results

### Logit Fidelity, Memory Footprint, and GPU Throughput

Across 56 benchmark prompts (15,815 tokens), distribution divergence against 16-bit BF16 measures 0.0274 KLD with 95.7% Top-1 token agreement and a 0.9993 perplexity ratio (`benchmarks/c4_beacon56_v2_s63_verified.json`). In deterministic verification tests inside Cuckoo Runtime, default kernels match strict FP32 token-for-token across all 128/128 positions on Tesla T4, while MTP and CPU paths match the base Metal path 128/128 on Apple M1 Max.

![Pure-CPU Runtime Memory on ARM64](cards/02_memory_cpu_en.png)

On the same 8-core ARM64 CPU stand without GPU (0% GPU), peak host memory drops to 2.92 GB vs. 12.05 GB in 16-bit PyTorch (4.1x smaller) and 6.09 GB in 4-bit GGUF (`benchmarks/arm64_cpu_v2_s63_verified.json`). At a 262,144-token window on Apple Metal, the 4-bit spherical KV cache trims cache size from 8.59 GB to 3.09 GB (saving 5.50 GB VRAM) with 6.05 GB minimum VRAM and passes 12/12 Pi coding-agent scenarios (`benchmarks/live_4b_metal_pi12_report.json`).

![GPU Decode Speed](cards/03_speed_gpu_en.png)

On NVIDIA Tesla T4, generation throughput hits 41.3 tok/s single-step and 49.5 tok/s with embedded MTP K=1 (reaching 54.9 tok/s in short CLI runs, with 512-token prefill at 913.5 tok/s). On Apple M1 Max Metal, prefill hits 339.4 tok/s while decode scales from 53.0 tok/s single-step to 62.4 tok/s with MTP (up to 64.7 tok/s in CLI runs; `benchmarks/t4_5model_turbo_report.json`, `benchmarks/mac_metal_llm_report.json`).

### 32K and 80K Reasoning Benchmarks and 260K Context

At an artificial 32,768-token cap, compact reasoning models frequently hit the length limit on long chains before closing `</think>`. Opening generation to the native 80K ceiling eliminates nearly all premature cutoffs, while public 16-bit BF16 traces exist only at 32K (at an equal 32K cap, Cuckoo reasons longer and hits the length limit more often).

![MATH-500 L4-L5 at 32K and 80K](cards/04_b01_math500_en.png)

On MATH-500 levels 4 – 5, expanding the window from 32K to 80K drops unclosed cutoffs from 10.3% (26 healthy cuts and 1 loop) to 0.4% (1 healthy cut and 0 loops) and raises accuracy to 88.9% vs. 87.2% for 16-bit at 32K; full 500-problem MATH-500 rises from 86.4% to 91.0%.

![GPQA Diamond at 32K and 80K](cards/04_b02_gpqa_diamond_en.png)

On PhD-level GPQA Diamond science tasks, setting the 80K ceiling eliminates all unclosed chains (0% cuts, 0 loops) and raises solved accuracy from 58.6% to 72.7% vs. the 16-bit 32K baseline (73.9%).

![AllenAI IFBench at 32K](cards/04_b03_ifbench_en.png)

Across all 300 AllenAI IFBench strict instruction-following tasks, Cuckoo scores 197/300 (65.7% strict, 68.3% loose), ahead of 16-bit BF16 (169/300, 56.3%) by +9.3 pp while lowering cutoffs from 14.3% to 0.3% (1 healthy cut, 0 unclosed loops).

![AIME 2025 at 32K and 80K](cards/04_b04_aime2025_en.png)

On AIME 2025, moving to 80K cuts healthy truncation from 46.7% to 10.0% with zero loops and raises accuracy from 50.0% to 70.0% vs. 62.5% for 16-bit at 32K.

![AIME 2026 at 32K and 80K](cards/04_b05_aime2026_en.png)

On AIME 2026 at 80K, only a single task hits the limit (3.3% healthy cut, zero loops), and accuracy rises from 43.3% to 80.0% vs. 61.7% for 16-bit at 32K.

| Benchmark | Tasks | 16-bit, 32K | Cuckoo, 32K | **Cuckoo, 80K** |
| :--- | :---: | :---: | :---: | :---: |
| AllenAI IFBench | 300 | 56.3 | **65.7** | N/A |
| GSM8K | 200 of 1,319 | N/A | **95.5** | N/A |
| ARC-Challenge | 200 of 1,172 | N/A | **95.5** | N/A |
| MMLU-Pro | 140 of 12,032 | N/A | **72.9** | N/A |
| HumanEval | 164 | N/A | **87.8** | N/A |
| CodeCheck | 48 | N/A | **75.0** | N/A |
| MATH-500 | 500 | N/A | 86.4 | **91.0** |
| MATH-500 L4-L5 | 262 | 87.2 | 81.7 | **88.9** |
| GPQA Diamond | 198 | **73.9** | 58.6 | 72.7 |
| AIME 2025 | 30 | 62.5 | 50.0 | **70.0** |
| AIME 2026 | 30 | 61.7 | 43.3 | **80.0** |

*Accuracy percentages. On 6 NIAH checks across 32K, 131K, and 260K on NVIDIA Tesla T4, 6/6 pass in both greedy and passport sampling modes (5 of 6 traces print both keys and their sum before reaching the token cap with `closed: false`); at 259,927 prompt tokens, VRAM usage measures 11.36 GB at 5.8 – 5.9 tok/s (`benchmarks/v2_4b_32k_80k_audit.json`).*

## Model Weights and Prebuilt Runtime Packages (v0.2.0)

| File / Archive | Role | Exact Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `qwen35-4b-cuckoo-v2-s63.sph` | Unified spherical 4-bit container + 15-tensor MTP (CUDA, Metal, CPU) | 2.55 GB (2,547,443,328 B) | `dc8230951837c5981d770c26979b28e0eac405d3d0ef04d7e0365d38b7d4d76e` |
| `tokenizer.json` | Standard Qwen3.5-4B BPE vocabulary | 12.81 MB (12,807,982 B) | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v0.2.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Prebuilt Linux x86_64 SDK, CUDA 13.0 static (T4, A100, L4, H100) | 18.47 MB (18,471,570 B) | `eccbecb4ff6ff6548b0d71b520a37685b1f129a9adb75b4091cd9a2125bb72f1` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v0.2.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Prebuilt macOS arm64 SDK, Apple Metal & NEON CPU | 1.44 MB (1,435,129 B) | `1c1c7377cf56f50592127aeb9a134c388b0772a2a8d71a531320404109aa7a72` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v0.2.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Prebuilt Linux x86_64 CPU SDK (AVX-512 VNNI, AVX2, scalar fallback) | 1.42 MB (1,424,351 B) | `dc050ce16d0e6fd337d892189531891cdc4d9ccea11b1007874d6d9e2e8f2ad1` |

## Quickstart (CLI, Python, and OpenAI HTTP Server)

```bash
# 1. Download weights (2.55 GB), tokenizer, and Cuckoo Runtime v0.2.0
huggingface-cli download Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU \
  qwen35-4b-cuckoo-v2-s63.sph tokenizer.json --local-dir ./weights

curl -fsSL -O https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v0.2.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz
mkdir -p ./cuckoo_sdk && tar -xzf cuckoo-engine-bin-linux-x86_64-cuda.tar.gz --strip-components=1 -C ./cuckoo_sdk

# 2. Direct CLI reasoning generation (turbo kernels and MTP active by default)
./cuckoo_sdk/bin/cuckoo_llm \
  --model ./weights/qwen35-4b-cuckoo-v2-s63.sph \
  --tokenizer ./weights/tokenizer.json \
  --backend auto --mode thinking \
  --prompt "Find all positive integers n such that n^2 + 19n + 92 is a square."

# 3. OpenAI-compatible HTTP server up to 262,144 tokens with 4-bit spherical KV cache
python3 ./cuckoo_sdk/python/serve_cuckoo.py \
  --model ./weights/qwen35-4b-cuckoo-v2-s63.sph \
  --tokenizer ./weights/tokenizer.json \
  --lib ./cuckoo_sdk/lib/libsph_shared.so \
  --kv-codec turbo --max-seq 262144 --port 8080
```

## Repository Contents and Relationship to Cuckoo Runtime

Production inference of the unified 2.55 GB `qwen35-4b-cuckoo-v2-s63.sph` (`SPH4F64`) container across NVIDIA CUDA 13.0, Apple Metal, and x86_64/ARM64 CPUs uses [Nondual-Observer/cuckoo-runtime](https://github.com/Nondual-Observer/cuckoo-runtime) (`v0.2.0`). This repository hosts the model-specific source and verification companion for Qwen3.5-4B:

- `python/` and `scripts/`: lightweight `cuckoo_engine.py` SDK, zero-framework OpenAI-compatible HTTP server (`serve_cuckoo.py`), and Harbor launcher script (`serve_cuckoo.sh`) synced with `cuckoo-runtime v0.2.0`.
- `include/sph/` and `include/cuckoo_api.h`: frozen C11 ABI (`v1.6`) and single-engine embeddable header.
- `src/`, `tests/`, `CMakeLists.txt`, `Makefile`, `examples/`: standalone pure-C++17/C11 CPU inference code (`SPH4CPU`), C11 Win32 integration samples, and reproducible evaluation script `eval.py`.
- `apple_metal/`: archival SwiftPM Apple Metal package (current 2.55 GB weights run on Apple Metal via `cuckoo-runtime v0.2.0`).
- `article/`, `benchmarks/`, `cards/`: release whitepapers, raw verified JSON benchmark logs, and 16 chart cards.
- `verification/verify_repo_integrity.py` and `SHA256SUMS.txt`: offline SHA-256 checksum, broken-link, and license verifier.

## Limitations

- **Text-only execution:** the vision encoder from Qwen3.5-4B is omitted during compression to keep storage and memory minimal.
- **Dedicated runtime format:** `.sph` files run through `cuckoo-runtime` (`cuckoo_llm`, Python SDK, or the OpenAI HTTP server) and are not loaded directly by standard PyTorch or vLLM stacks.
- **Sensitivity to 32K capping:** difficult science and competition math chains require the native 80K ceiling to finish cleanly (16-bit reference runs exist only at 32K, where Cuckoo truncates longer chains and trails on 4 of 5 math/science sets).

## Supporting the Research

| Currency | Network | Address |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## License and Patent Notice

The `.sph` weights, C11 ABI headers, and prebuilt runtime packages are distributed under the **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) for personal, academic, and non-commercial research only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Upstream Qwen/Qwen3.5-4B weights (Copyright Alibaba Cloud) are attributed in [`NOTICE`](NOTICE) and [`THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt`](THIRD_PARTY_LICENSES/APACHE-2.0-UPSTREAM.txt).
