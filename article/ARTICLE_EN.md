# Cuckoo CPU (Qwen3.5-4B): A 2.51 GB Pure-CPU Reasoning Engine with Sublinear 32K Attention and Embedded MTP

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Publication Date:** December 13, 2026  
**Document:** Main release article for Cuckoo CPU (2.51 GB spherical 4-bit build of Qwen3.5-4B, feed-forward outlier rotation, two-contour hybrid KV and recurrent state de-resonance, sublinear 32K long-context CPU indexing, and full-split 32K verification)  
**Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub Engine](https://github.com/Nondual-Observer/cuckoo-cpu) · [Hugging Face Weights](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/abs/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/abs/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Russian Patent Applications (FIPS):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

---

## 1. Introduction

Qwen3.5-4B combines 24 GatedDeltaNet linear-attention layers with 8 Gated Attention layers and a native Multi-Token Prediction draft head, offering strong mathematical reasoning and code generation in a compact parameter budget. Running the raw 16-bit model on a desktop or server processor without a graphics card, however, requires 9.32 GB of disk weights, consumes over 10 GB of host memory, and drops below 1 token per second on entry-level x86 cores. In addition, standard uniform 4-bit quantization amplifies extreme feed-forward activation spikes in layers 2, 3, and 31, triggering premature chain-of-thought collapse or repetitive pre-answer loops on hard reasoning tasks.

This release introduces Cuckoo CPU: a standalone, zero-dependency C++17 and pure-C11 inference engine paired with a 2.51 GB weight container `qwen35-Cuckoo-cpu-mini.sph`. One binary file packs text-only 4-bit and 8-bit weights alongside the embedded speculative draft module, weighing 507 MB less than standard 3.01 GB 4-bit files that omit the draft head, and runs natively across Windows 11, Linux, and macOS processors without Python, CUDA, or external shared libraries.

We evaluated three builds head-to-head across two pure-CPU environments: Intel Xeon 2.0 GHz x86_64 AVX2 with 2 threads and 8-core ARM64 NEON with SDOT without GPU acceleration, plus all 7 full-split 32,768-token reasoning, instruction, and coding benchmarks:

- **16-bit:** original unquantized Qwen/Qwen3.5-4B (9.32 GB safetensors) evaluated in PyTorch on CPU and verified 32K BF16 reference suites;
- **4-bit:** standard Qwen3.5-4B Q4_K_M GGUF (3.01 GB) evaluated in llama.cpp on pure CPU (`-ngl 0`);
- **Cuckoo:** standalone 2.51 GB `qwen35-Cuckoo-cpu-mini.sph` container with embedded MTP draft head, FWHT-64 rotated down-projections, and sublinear CAT(0) 1-Pole Q8 attention.

**Summary of verified results:**

1. **Compact disk and RAM footprint on pure CPU.** Cuckoo shrinks disk weights 3.72x from 9.32 GB to 2.51 GB, saving 507 MB against standard 3.01 GB 4-bit, while cutting peak host RAM 3.63x on Intel Xeon (2.89 GB vs. 10.49 GB) and 4.00x on 8-core ARM64 (3.02 GB vs. 12.05 GB).
2. **Faster CPU decode and sublinear 32K prefill without GPU.** On Intel Xeon AVX2 with 2 threads, Cuckoo accelerates code decode 3.79x to 3.26 tok/s against 0.86 tok/s in 16-bit, reaching 3.48 tok/s on math reasoning and 4.64x faster prefill (6.92 vs. 1.49 tok/s). On 8-core ARM64 with SDOT, Cuckoo reaches 58.8 tok/s decode, outrunning standard 4-bit by 2.61x, and sustains 168.5 tok/s prefill at 32,768 tokens with 100% 2-hop needle retrieval.
3. **Near-lossless logit fidelity and eliminated premature closure.** On a 56-chunk 14,312-token logit beacon against 16-bit BF16, healed Cuckoo weights hold perplexity shift to +0.0189 (3.0504 vs. 3.0316) with 95.23% top-1 token agreement and lower premature `</think>` bifurcation bias 20.7x, dropping from 16.95x down to 0.82x.
4. **Full-split 32,768-token reasoning accuracy without artificial thinking caps.** Across 1,270 full-split problems at a 32,768-token ceiling with zero thinking budget cutoffs, Cuckoo scores 91.00% on MATH-500, 68.69% on GPQA Diamond, 56.33% strict on IFBench-300, 89.63% on HumanEval-164, and 63.33% on AIME 2025. Its 4-split mean reaches 69.84% against 68.45% for 16-bit, with 0 duplicate `</think>` tags and 0 loops on the 15-task blind 32K holdout test.

---

## 2. Architecture, Weight Forensics, and Two-Contour De-Resonance

![Model Specifications: Qwen3.5-4B Cuckoo CPU](../cards/01_specs_en.png)

*Figure 1. Architectural comparison of 16-bit, standard 4-bit (3.01 GB), and Cuckoo 4-bit SPH (2.51 GB with embedded MTP draft head and sublinear 32K indexing).*

### 2.1 Why Standard 4-Bit Quantization Triggers Loops and Premature Closure on Qwen3.5-4B

A full 32-layer connectome scan of Qwen3.5-4B across all 373 tensors exposed two distinct quantization failure modes:

1. **SwiGLU down-projection super-outliers.** While attention and gate projections exhibit smooth weight distributions, feed-forward `w_down` input channels carry extreme activation peaks in early layers 2 and 3 and in the final layer 31 with crest factors above 45. Under unrotated block-64 quantization, a single spike stretches the entire 64-weight group scale and injects structured quantization noise directly into the residual stream.
2. **Bifurcation tilt on `</think>` closure.** Static post-hoc row tilting on late MLP neurons inflates the probability of emitting `</think>` at intermediate reasoning forks by 16.95x relative to 16-bit BF16, causing the model either to abort multi-step derivations early or to oscillate near the reasoning boundary.

### 2.2 Four Structural Mechanisms in Cuckoo CPU

1. **FWHT-64 orthogonal rotation and ALS-4 scale optimization on `w_down`.** Every feed-forward down-projection (including `mtp.w_down`) is rotated offline in block-64 groups by the normalized Walsh-Hadamard transform and paired with 4-iteration alternating least-squares scale fitting and 12,000-token direct block-64 Hessian compensation, while runtime fuses the matching 64-point transform directly into the L1-tiled SwiGLU output buffer at zero extra DRAM traffic. All 32 attention and linear-attention output projections remain protected in 8-bit (`Q8_0_G64`).
2. **Two-contour hybrid KV and recurrent state de-resonance.** Because Qwen3.5-4B stores short-range state in 24 GatedDeltaNet FP32 recurrent matrices alongside 8 full-attention KV caches, penalizing token logits alone cannot erase an established recurrent limit cycle. Our online `ObserverWindow` monitors hidden-state return cosine, period stability, and token entropy strictly beyond the prompt floor; upon detecting a sustained periodic cycle, it applies a synchronized 1-tick recurrent state damping factor of 0.72 across all 24 DeltaNet matrices together with soft attention shadowing and a 4-tick linearly decaying orthogonal perturbation, while enforcing a hard single-`</think>` latch.
3. **Embedded bit-exact Multi-Token Prediction (`K` from 1 to 3).** The native 1-layer MTP module drafts up to 3 tokens using a two-tier indexed vocabulary and zero-cost 3-gram suffix consensus, verified in a single batched pass of 2 to 4 tokens. Greedy output matches single-token decoding bit-for-bit (`0 ULP`), including across active `ObserverWindow` interventions, while an adaptive confidence threshold prevents wasted compute on 1-core and 2-thread AVX2 hosts.
4. **Sublinear CAT(0) 1-Pole Q8 long-context indexing from 1K to 32K.** Each 64-token KV block in the 8 full-attention layers is indexed by a hyperbolic Poincaré-ball midpoint quantized to 204 bytes and scored across all 4 GQA query heads in one SIMD pass (`kv_dot_q8_192_4heads`), keeping short contexts bit-exact below 1,536 tokens while accelerating 32K pure-CPU prefill and decode without accuracy loss.

---

## 3. Full-Split 32K Reasoning, Coding, and Loop Verification

All 7 evaluation suites were executed at 100% split coverage under a full 32,768-token context and generation ceiling with temperature 0.75, top-p 0.95, top-k 20, presence penalty 0.75, and zero artificial thinking budget truncation.

![Full-Split 32K Benchmarks: Qwen3.5-4B vs. Cuckoo 4-bit SPH](../cards/04_benchmarks_32k_en.png)

*Figure 2. Full-split 32,768-token accuracy across MATH-500, GPQA Diamond, IFBench-300, and AIME 2025 (1,028 problems total, zero thinking budget cutoffs).*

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

*External 16-bit BF16 Thinking references at 32K ceiling follow RedHatAI (MATH-500 84.5%, GPQA Diamond 67.6%), official Qwen3.5-4B model card (IFBench 59.2%; occ-ai 5-seed vLLM BF16 reports 56.7%), and grey-cat verified 32K BF16 traces (AIME 2025 62.5%). On IFBench-300, Cuckoo also reaches 59.00% loose prompt accuracy. Across all 1,270 full-split traces, duplicate `</think>` count is 0; on the separate 15-task blind 32K holdout loop stress test, Cuckoo records 0 degenerate loops. On the 14-task Fire-Gem 2 native C11 / Win32 / DirectX 12 and JSON tool suite with pinned system contract, Cuckoo passes 6 of 14 tasks with zero `<think>` tag leaks in instant non-thinking mode.*

---

## 4. Pure-CPU Memory and Speed on x86_64 and ARM64

![Runtime Memory on Pure CPU](../cards/02_memory_cpu_en.png)

*Figure 3. Disk weight size and peak host RAM during 8,192-context CPU generation without GPU across Intel Xeon x86_64 and 8-core ARM64.*

Because 24 of 32 layers use a fixed 53 MB FP32 recurrent DeltaNet state and only 8 layers allocate trimmed Head-Major Q8 KV cache at 17 KB per token, Cuckoo keeps peak host RAM at 2.89 GB on Intel Xeon and 3.02 GB at 8K on 8-core ARM64. Even at full 32,768-token context, total RAM stays at 3.60 GB, fitting inside standard 8 GB and 16 GB laptops without swap.

![Pure-CPU Speed on Intel Xeon x86_64 AVX2](../cards/03_speed_cpu_x86_en.png)

*Figure 4. Pure-CPU decode and prefill throughput on a 1-core / 2-thread Intel Xeon 2.0 GHz x86_64 AVX2 host without GPU.*

![Pure-CPU Speed on 8-Core ARM64 NEON with SDOT](../cards/03b_speed_cpu_arm_en.png)

*Figure 5. Pure-CPU decode (8K context) and sublinear CAT(0) 32K prefill throughput on 8-core ARM64 NEON with SDOT without GPU.*

*Why ARM64 CPU matters and why the gap is so wide: our C++17 ARM64 backend targets GPU-less ARM cloud servers (AWS Graviton, Ampere), edge boards such as Raspberry Pi 5, mobile devices, and Windows-on-ARM laptops, using the 8 performance cores of Apple M1 Max strictly as an ARM64 CPU benchmark stand with Metal GPU completely disabled (0% GPU). ARM64 provides 32 vector registers and single-instruction 4-way INT8 dot products (`vdotq_s32` SDOT), which our zero-unpack kernels feed directly from 34-byte LUT16 blocks (+39.4% faster than unpacking into Apple Accelerate FP32 BLAS), whereas PyTorch CPU lacks native BF16 matrix kernels on M1 and falls back to software conversion.*

| Pure-CPU Platform | 16-bit ↑ | 4-bit ↑ | **Cuckoo 4-bit SPH ↑** |
| :--- | :---: | :---: | :---: |
| Xeon AVX2 (2 thr.) Decode | 0.86 tok/s | 2.86 tok/s | **3.26 – 3.48 tok/s** |
| Xeon AVX2 (2 thr.) Prefill | 1.49 tok/s | 7.22 tok/s | **6.92 tok/s** |
| ARM64 SDOT (8 cores) Decode | 6.37 tok/s | 22.56 tok/s | **58.82 tok/s** |
| ARM64 SDOT (8 cores) Prefill | 5.20 tok/s | 81.63 tok/s | **168.5 tok/s (32K)** |

### Sublinear 1,024 – 32,768 Token Pure-CPU Long-Context Scaling (8-Core ARM64 SDOT, 0% GPU)

| Context Length | Prefill ↑ | Decode ↑ | Peak RAM ↓ |
| :--- | :---: | :---: | :---: |
| 1,024 tokens (`fp=1`, bit-exact) | 174.4 tok/s | 53.83 tok/s | 3.00 GB |
| 4,096 tokens (`fp=1`, NIAH PASS) | 157.8 tok/s | 53.34 tok/s | 3.09 GB |
| 8,192 tokens (`fp=2`, NIAH PASS) | 160.6 tok/s | 58.82 tok/s | 3.17 GB |
| 16,384 tokens (`fp=1`, NIAH PASS) | 169.8 tok/s | 36.52 tok/s | 3.30 GB |
| 32,768 tokens (`fp=1`, NIAH PASS) | 163.0 tok/s | 34.52 tok/s | 3.60 GB |
| 32,768 tokens (`fp=2`, NIAH PASS) | 168.5 tok/s | 37.62 tok/s | 3.60 GB |

*2-hop Needle-in-a-Haystack retrieval (vault code 847291) passed 100% across all context points from 1,024 to 32,768 tokens on pure CPU (0% GPU), and also passed at 1K and 4K on Linux Intel Xeon AVX2.*

---

## 5. Mobile and Desktop Apple Metal GPU (iOS 17+ and macOS 14+), Embedding, and License

Alongside the pure-CPU C++17 engine, the repository ships a standalone Swift Package in `apple_metal/` (library Cuckoo4BMetal and macOS CLI `cuckoo-metal`) that executes the exact same 2.51 GB `qwen35-Cuckoo-cpu-mini.sph` container natively on Apple Metal GPUs across iPhone (8 GB+ RAM devices with the increased-memory-limit entitlement), iPad, and Apple Silicon Mac. The package implements 18 custom Metal GPU v3 kernels: 128-byte cache-line coalesced 4-bit GEMV, hardware Tensor-Core matrix tiles for batched verification and prefill, fused GQA FlashAttn256, strict 32-bit floating-point recurrence across all 24 GatedDeltaNet layers, pre-allocated Slab-KV buffers, and speculative MTP plus prompt-suffix lookup with lazy zero-matmul rollback.

On an Apple Silicon Metal stand with 0 MB swap growth, streaming the 2.51 GB container completes in 1.75 s at 2.58 GB peak Metal memory and 2.79 GB total process footprint. Prompt prefill reaches 491.0 tok/s at 1,227 tokens and 461.8 tok/s at 4,567 tokens, running 2.9x faster than 8-core ARM64 CPU with 100% hidden vault-code retrieval. Speculative decode runs at 30.5 tok/s on code and 37.3 tok/s in thinking mode with 78.2% MTP draft acceptance. Weight-free unit tests covering all 6 kernel groups (`cuckoo-metal --self-test` and XCTest, requiring zero weight downloads) pass in 1.2 s at 477 to 496 GB/s effective Q4 GEMV bandwidth, and the library compiles cleanly against the iOS 17+ arm64 SDK.

The C++17 and C11 CPU engine compiles with zero warnings under `-Wall -Wextra -Wpedantic -Werror` across Clang and GCC on both ARM64 and x86_64 AVX2, passing AddressSanitizer, UndefinedBehaviorSanitizer, and ThreadSanitizer without errors or data races. Game and desktop applications link `include/cuckoo_api.h` directly in pure C11 (`cuckoo_set_low_priority` keeps 60 FPS Win32 and DirectX 12 render threads jitter-free) or launch the built-in OpenAI-compatible server via `--serve 8080`.

Released under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Base model Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) is attributed under Apache License 2.0, Section 4.
