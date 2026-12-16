# Cuckoo CPU & Mobile Metal (Qwen3.5-4B): A 2.51 GB Reasoning Engine for Desktop CPU, iPhone, iPad, and Mac

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Publication Date:** December 16, 2026  
**Document:** Main release article for Cuckoo (2.51 GB 4-bit build of Qwen3.5-4B with standalone C++17/C11 CPU and native Apple Metal GPU engines, feed-forward outlier rotation, two-contour hybrid loop control, sublinear 32K long-context indexing, and full-split 32K evaluation)  
**Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories:** [GitHub Engine](https://github.com/Nondual-Observer/cuckoo-cpu) · [Hugging Face Weights](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Russian Patent Applications (FIPS):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

---

## 1. Introduction

Qwen3.5-4B pairs 24 GatedDeltaNet linear-attention layers with 8 full-attention layers and a built-in Multi-Token Prediction draft module, delivering strong math and coding accuracy inside a compact parameter budget. Running the 16-bit original on a processor without a graphics card, however, requires 9.32 GB on disk, exceeds 10 GB of host memory, and falls below one token per second on entry-level x86 cores. Standard uniform 4-bit quantization shrinks the file, yet sharp activation peaks in the feed-forward layers of blocks 2, 3, and 31 distort the residual stream and make the model either cut its chain of thought short or repeat itself on harder tasks.

This release brings together a single 2.51 GB weight file (`qwen35-Cuckoo-cpu-mini.sph`) and two native runtimes: a standalone C++17 and pure-C11 engine for desktop and server processors (Windows 11, Linux, and macOS across x86_64 and ARM64) and a Swift Package for Apple Metal GPUs on iPhone, iPad, and Mac. The container packs 4-bit and 8-bit text weights alongside the native speculative draft module in one binary file that weighs 235 – 507 MB less than standard 2.74 – 3.01 GB 4-bit files without a draft head.

We compare three builds head-to-head on pure-CPU stands without GPU: an Intel Xeon Platinum 8488C host (2 physical cores, AVX-512 VNNI and AMX), a 4-core (8-thread) AMD EPYC 7B12 AVX2 host, and an 8-core ARM64 NEON host with GPU disabled. We also benchmark the Apple Metal GPU engine on Apple Silicon and evaluate full-split 32K accuracy across 1,270 public benchmark tasks:

- **16-bit:** original unquantized Qwen/Qwen3.5-4B (9.32 GB safetensors) run in PyTorch BF16 on CPU (with native Sapphire Rapids oneDNN acceleration on Xeon) and verified 32K BF16 reference suites;
- **4-bit:** standard Qwen3.5-4B Q4_K_M GGUF (2.74 – 3.01 GB) compiled natively in llama.cpp on pure CPU without GPU offload;
- **Cuckoo:** standalone 2.51 GB `qwen35-Cuckoo-cpu-mini.sph` container with embedded draft module, Walsh-Hadamard rotated feed-forward blocks, and hyperbolic 32K indexing.

**Main findings:**

1. **Smaller footprint on disk and in RAM.** Cuckoo reduces disk size 3.7x against 16-bit (2.51 GB vs. 9.32 GB) and cuts peak pure-CPU memory at 8K context 4.3x on Intel Xeon (3.0 GB vs. 12.8 GB) and 4.0x on 8-core ARM64, staying at 3.6 GB even at a full 32K window.
2. **Higher pure-CPU decode and mobile Metal throughput.** On 2-core Intel Xeon 8488C with AVX-512 VNNI, Cuckoo decodes up to 2.2x faster than 4-bit and 7.7x faster than 16-bit, reaching 8.1 to 11.0 tok/s across code, 8K context, and math. On 4-core AMD EPYC 7B12 with AVX2, decoding reaches 13.7 to 17.9 tok/s on code and 19.8 tok/s on math, outpacing 4-bit by up to 1.8x. On 8 ARM64 cores with the exact same prompt, Cuckoo more than doubles both decode speed (48 vs. 23 tok/s) and prompt speed (174 vs. 82 tok/s) over 4-bit, while the Apple Metal GPU engine reaches 491 tok/s prompt processing in 2.6 GB of GPU memory.
3. **Preserved next-token probabilities.** On a 56-chunk logit beacon (14,312 tokens), perplexity shifts by only +0.019 relative to 16-bit (3.050 vs. 3.032) with 95.2% top-1 token agreement, while premature `</think>` bias at reasoning forks drops 21x.
4. **Parity on full-split 32K benchmarks.** Across 1,028 problems in four canonical suites with a 32,768-token ceiling and no thinking truncation, Cuckoo averages 69.8% against the 68.5% 16-bit reference, with zero duplicate `</think>` tags across all 1,270 evaluated traces.

---

## 2. Architecture, Weight Forensics, and Loop Control

![Model Specifications: Qwen3.5-4B Cuckoo](../cards/01_specs_en.png)

*Figure 1. Structural comparison of 16-bit, standard 4-bit (2.74 – 3.01 GB), and Cuckoo (2.51 GB with embedded draft head and sublinear 32K indexing).*

### 2.1 Failure Modes of Uniform 4-Bit Compression on Qwen3.5-4B

Scanning all 32 layers and 373 tensors of Qwen3.5-4B exposed two concrete failure modes behind quantization regressions:

1. **Feed-forward activation spikes.** Attention weights distribute smoothly, whereas the compression matrices of the SwiGLU feed-forward blocks in layers 2, 3, and 31 carry isolated input channels with crest factors above 45. Under unrotated 64-weight block quantization, one large channel stretches the scale of the whole block and injects structured noise into the residual stream.
2. **Premature closure bias on `</think>`.** Static row distortion in upper feed-forward layers inflates the probability of emitting `</think>` at intermediate reasoning forks by 17x relative to 16-bit, pushing the model to abort multi-step derivations early or stall at the closure boundary.

### 2.2 Four Structural Mechanisms in Cuckoo

1. **Walsh-Hadamard block rotation and 8-bit protection of output projections.** Each feed-forward compression matrix (including the draft module) is orthogonally rotated offline in 64-element blocks using the normalized Walsh-Hadamard transform, refined with 4 iterations of alternating least-squares scale fitting and block-wise Hessian error compensation over 12,000 calibration tokens. At inference time, the matching 64-point transform runs inside the L1 cache tile with zero extra memory traffic. All 32 attention and linear-attention output projections stay protected in 8-bit precision.
2. **Two-contour loop damping across KV cache and recurrent state.** Because 24 of 32 layers store short-range memory in 32-bit recurrent GatedDeltaNet matrices rather than an attention cache, penalizing output logits alone cannot erase an active recurrent cycle. An online monitor tracks hidden-state similarity, cycle stability, and token entropy strictly beyond the user prompt; once a sustained periodic loop forms, it damps all 24 recurrent matrices by 0.72 for one step, softens attention over the repeated span, applies a small 4-step decaying orthogonal nudge, and enforces a single-`</think>` latch.
3. **Embedded bit-exact speculative drafting (1 to 3 tokens).** The native single-layer draft module proposes up to three candidate tokens via a two-tier vocabulary table combined with suffix pattern matching, verified in a single batched pass of 2 to 4 tokens. Greedy decoding matches single-token generation bit-for-bit, while an adaptive confidence gate skips speculative work on narrow 1-core and 2-thread processors whenever draft acceptance would not pay for verification.
4. **Sublinear hyperbolic indexing from 1K to 32K tokens.** In the 8 full-attention layers, each 64-token cache block carries a compact 204-byte midpoint summary in the Poincaré ball scored jointly across four query heads in one vector pass. Short contexts under 1,536 tokens stay bit-exact dense attention, while longer prompts scale smoothly up to 32,768 tokens on pure CPU.

---

## 3. Full-Split 32K Reasoning and Coding Verification

Across four canonical public splits totaling 1,028 problems, Cuckoo matches or exceeds the 16-bit reference on math and science while trailing by 2.9 percentage points on strict instruction constraints in IFBench. All 1,270 evaluated traces across seven suites produced zero duplicate `</think>` tags.

![Full-Split 32K Benchmarks: Qwen3.5-4B vs. Cuckoo](../cards/04_benchmarks_32k_en.png)

*Figure 2. Accuracy on 100% of each official split at a 32,768-token ceiling with no thinking budget truncation.*

| Benchmark | 16-bit BF16 Ref, % ↑ | **Cuckoo 4-bit SPH, % ↑** |
| :--- | :---: | :---: |
| MATH-500 | 84.5 | **91.0** |
| GPQA Diamond | 67.6 | **68.7** |
| IFBench Strict | 59.2 | **56.3** |
| AIME 2025 | 62.5 | **63.3** |
| **4-Split Mean** | **68.5** | **69.8** |
| HumanEval | n/a | **89.6** |
| AIME 2026 | n/a | **70.0** |
| CodeCheck-48 | n/a | **81.3** |

*Protocol: 100% split coverage (MATH-500: 500, GPQA Diamond: 198, IFBench: 300, AIME 2025: 30, HumanEval: 164, AIME 2026: 30, CodeCheck-48: 48), 32,768-token context and generation ceiling, temperature 0.75, top-p 0.95, top-k 20, presence penalty 0.75, zero thinking truncation. External 16-bit BF16 references follow RedHatAI (MATH-500 84.5%, GPQA Diamond 67.6%), the Qwen3.5-4B model card (IFBench 59.2%; 5-seed vLLM BF16 runs report 56.7%), and verified 32K traces (AIME 2025 62.5%). Loose prompt accuracy on IFBench reaches 59.0%. Share of traces closing the thinking block within 32K: HumanEval 100%, CodeCheck-48 100%, MATH-500 98.4%, IFBench 90.7%, GPQA 85.9%, AIME 2026 76.7%, AIME 2025 66.7%. On a separate 15-task blind holdout of loop-prone prompts, 11 of 15 closed cleanly with zero duplicate closing tags and zero post-answer loops (8 clean completions, 3 productive limit hits, 4 pre-think loops). On the 14-task Fire-Gem 2 C11/Win32/DirectX 12 suite in non-thinking mode, Cuckoo passes 6 of 14 tasks with zero leaked reasoning tags.*

---

## 4. Pure-CPU Memory and Speed on x86_64 and ARM64

Because 24 of 32 layers maintain a fixed 53 MB recurrent state and only 8 layers allocate an 8-bit attention cache at 17 KB per token, peak memory stays close to the weight file size on both architectures. At 8,192 tokens, Cuckoo runs in 3.0 GB on both Intel Xeon x86 and ARM64, shrinking peak RAM by 4.0x to 4.3x compared with 16-bit (12.1 – 12.8 GB) and by 2.0x to 2.1x compared with standard 4-bit (6.1 – 6.2 GB).

![Runtime Memory on Pure CPU](../cards/02_memory_cpu_en.png)

*Figure 3. Weight size on disk and peak process RAM at 8,192-token context without GPU on Intel Xeon x86_64 and 8-core ARM64.*

On an Intel Xeon Platinum 8488C host with two physical cores and AVX-512 VNNI, 512-bit integer kernels with 4-row batched verification for the embedded draft module reach 8.1 tok/s on code, 10.0 tok/s at an 8K context, and 11.0 tok/s on math. That delivers 1.7x to 2.2x higher decode speed than 4-bit and 5.7x to 7.7x over 16-bit while matching single-token greedy output bit-for-bit. Prompt prefill stays flat at 24.7 to 26.7 tok/s from 50 to 7,346 tokens with 100% 2-hop needle recall, gaining 48% over the non-VNNI AVX2 path at 18.1 tok/s; on AMX-equipped Xeon cores, repacked 4-bit GEMM and oneDNN AMX BF16 remain faster on pure prefill. On a 4-core AMD EPYC 7B12 AVX2 host, Cuckoo reaches 13.7 to 14.1 tok/s on code, 15.1 to 17.9 tok/s at 8K context, and 19.8 tok/s on math, outpacing 4-bit by up to 1.8x while keeping 8K prefill flat at 37.4 to 40.1 tok/s in 3.0 GB RAM instead of 4.7 GB.

![Pure-CPU Decode Speed on Intel Xeon x86_64 AVX-512 VNNI](../cards/03_speed_cpu_x86_en.png)

*Figure 4. Pure-CPU decode throughput with bit-exact embedded MTP on Intel Xeon Platinum 8488C (2 cores, AVX-512 VNNI, 0% GPU).*

On 8 ARM64 cores with Metal GPU disabled (0% GPU) and on the exact same 51-token prompt for all three builds, direct INT8 dot-product kernels with bit-exact speculative drafting double both generation (48 vs. 23 tok/s) and prompt processing (174 vs. 82 tok/s) over 4-bit, while beating 16-bit by 7.5x on decode and 33.5x on prompt processing.

![Pure-CPU Speed on 8-Core ARM64 NEON](../cards/03b_speed_cpu_arm_en.png)

*Figure 5. Same-prompt pure-CPU decode and prefill throughput on 8 ARM64 cores with GPU disabled (0% GPU).*

*Why ARM64 CPU matters: the C++17 ARM64 engine targets GPU-less ARM cloud servers (AWS Graviton, Ampere), single-board computers such as Raspberry Pi 5, and Windows-on-ARM laptops, using Apple M1 Max here solely as an 8-core ARM64 CPU stand with Metal disabled. Direct 4-bit lookup into hardware INT8 dot-product instructions outperforms unpacking weights into FP32 BLAS by 39%, whereas 16-bit PyTorch lacks native BF16 matrix instructions on M1 CPU.*

| Pure-CPU Platform | 16-bit, tok/s ↑ | 4-bit, tok/s ↑ | **Cuckoo, tok/s ↑** |
| :--- | :---: | :---: | :---: |
| Xeon 8488C (2 cores) Code Decode | 1.4 | 4.9 | **8.1** |
| Xeon 8488C (2 cores) 8K Decode | 1.3 | 4.7 | **10.0** |
| Xeon 8488C (2 cores) Math Decode | 1.4 | 4.9 | **11.0** |
| Xeon 8488C (2 cores) 8K Prefill | 53.3 | 43.4 | **26.7** |
| EPYC 7B12 (4 cores) 8K Decode | n/a | 11.5 | **15.1** |
| EPYC 7B12 (4 cores) Math Decode | n/a | 11.5 | **19.8** |
| ARM64 NEON (8 cores) Decode | 6.4 | 22.6 | **47.5** |
| ARM64 NEON (8 cores) Prefill | 5.2 | 81.6 | **174.1** |

*Pure-CPU summary (`T = 0`, 0% GPU). On Xeon 8488C, 16-bit uses Sapphire Rapids oneDNN BF16/AMX; on 8-thread EPYC 7B12, Cuckoo reaches 17.9 tok/s at 8K context and 40.1 tok/s 8K prefill (vs. 10.8 and 41.8 tok/s in 4-bit). In thinking mode on math, Cuckoo reaches 61.6 tok/s on 8-core ARM64. Certificates live in `benchmarks/xeon8488c_avx512_3way_verified.json`, `benchmarks/epyc_4core_avx2_v12_verified.json`, and `benchmarks/arm64_cpu_1k_32k_verified.json`.*

### Long-Context Pure-CPU Scaling from 1K to 32K (8-Core ARM64, 0% GPU)

With hyperbolic indexing active, prompt processing stays flat between 158 and 174 tok/s all the way from 1,024 to 32,768 tokens, while total host RAM grows smoothly from 3.0 GB to 3.6 GB.

| Context Length, tokens | Prefill, tok/s ↑ | Decode, tok/s ↑ | Peak RAM, GB ↓ |
| :--- | :---: | :---: | :---: |
| 1,024 | 174 | 54 | 3.0 |
| 4,096 | 158 | 53 | 3.1 |
| 8,192 | 161 | 59 | 3.2 |
| 16,384 | 170 | 37 | 3.3 |
| 32,768 | 169 | 38 | 3.6 |

*8-core ARM64 CPU with Metal disabled (0% GPU). A 2-hop hidden vault-code retrieval test passed 100% at every point from 1,024 to 32,768 tokens on ARM64 and across 512, 1K, 4K, and 8K on both Linux Intel Xeon 8488C AVX-512 VNNI and AMD EPYC 7B12 AVX2 (`benchmarks/arm64_cpu_1k_32k_verified.json`, `benchmarks/xeon8488c_avx512_3way_verified.json`, `benchmarks/epyc_4core_avx2_v12_verified.json`).*

---

## 5. Mobile and Desktop Apple Metal GPU (iOS 17+ and macOS 14+)

To run the same 2.51 GB weight file on iPhone, iPad, and Apple Silicon Mac without duplicating weights, the repository includes a standalone Swift Package in `apple_metal/`. Eighteen custom Metal shaders evaluate the 4-bit weights directly on GPU without expanding them to 16-bit buffers, keep all 24 recurrent GatedDeltaNet layers in full 32-bit precision, use pre-allocated attention cache slabs to avoid runtime allocation spikes, and pair the embedded draft module with prompt-suffix lookup.

On an Apple Silicon Metal stand with zero swap growth, streaming the container finishes in 1.8 s at 2.58 GB peak Metal memory and 2.79 GB total process memory, fitting inside 8 GB RAM iPhones with the extended memory entitlement enabled. Prompt processing reaches 491 tok/s at 1,227 tokens and 462 tok/s at 4,567 tokens (2.9x faster than 8-core ARM64 CPU) with 100% hidden-code recall. Speculative decoding runs at 30.5 tok/s on code and 37.3 tok/s in thinking mode with 78% draft acceptance. Weight-free GPU kernel tests pass in 1.2 s at 477 to 496 GB/s effective 4-bit memory bandwidth, and the library compiles cleanly against the iOS 17+ arm64 SDK.

Both engines are built for direct embedding: native C and C++ applications link the single-header C11 interface (`include/cuckoo_api.h`) with optional low-priority worker threads so interactive 60 FPS game and desktop loops stay responsive, while iOS and macOS apps add `apple_metal/` as a standard Swift Package. Build instructions, CLI flags, and C11/Swift integration examples are in the [README](../README.md) and [apple_metal/README.md](../apple_metal/README.md).

---

## 6. Limitations

Five explicit constraints bound these results:

1. **Single-run variance on small splits.** Benchmarks were executed once per split, so differences of 1 to 2 tasks on 30-problem Olympiad sets (AIME 2025 and AIME 2026) or 48-task suites reflect statistical parity rather than a guaranteed lead over 16-bit.
2. **Ceiling hits and residual pre-think loops on hard tasks.** On the most demanding 32K Olympiad and PhD tasks, a compact 4B thinking model can exhaust the 32,768-token window before closing `</think>` (33% unclosed on AIME 2025, 14% on GPQA Diamond). Residual pre-think loops also occur on multi-constraint formatting tasks (IFBench) and adversarial loop-prone holdout prompts (4 of 15 tasks), even though duplicate `</think>` tags and post-`</think>` loops are eliminated.
3. **Text-only container.** The vision encoder of Qwen3.5-4B was removed during packaging to minimize disk and memory footprint.
4. **Custom `.sph` format.** Standard 4-bit loaders and vLLM cannot load `.sph` directly; inference runs through the standalone C++17/C11 and Apple Metal Swift engines in this repository.
5. **Mobile RAM floor.** Because resident weights plus working buffers require 2.8 GB, iOS deployment targets iPhones and iPads with 8 GB RAM or more using the increased-memory-limit entitlement; 6 GB devices leave insufficient headroom under iOS Jetsam limits.

---

## 7. Verification, License, and References

All C++17 and C11 sources pass clean strict compilation plus AddressSanitizer, UndefinedBehaviorSanitizer, and ThreadSanitizer checks; checksums and repository certificates can be verified offline with `python3 verification/verify_repo_integrity.py`. Released under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)) for non-commercial research and personal evaluation only. **No patent license is granted for commercial use.** Covered by pending Russian Patent Applications No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, and No. 2026138397 (FIPS). Base model Qwen/Qwen3.5-4B (Copyright Alibaba Cloud) is attributed under Apache License 2.0, Section 4.

### References

1. Qwen Team (2026). *Qwen3.5-4B Model Card and Weights*. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0, Hugging Face).
2. Zhuk, I. M. (2026). *Distinction Observable Theory (DOT), Parts I and II*. [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
3. Yang, S., Kautz, J., and Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
4. Tseng, A. et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML 2024. [arXiv:2402.04396](https://arxiv.org/abs/2402.04396).
5. Ashkboos, S. et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS 2024. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456).
6. Gloeckle, F. et al. (2024). *Better & Faster Large Language Models via Multi-Token Prediction*. ICML 2024. [arXiv:2404.19737](https://arxiv.org/abs/2404.19737).
7. Gerganov, G. and contributors. *llama.cpp: LLM Inference in C/C++*. [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
8. Hendrycks, D. et al. (2021) and Lightman, H. et al. (2023). *Measuring Mathematical Problem Solving With the MATH Dataset (MATH-500)*. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874) · [arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
9. Rein, D. et al. (2023). *GPQA: A Graduate-Level Google-Proof Q&A Benchmark*. [arXiv:2311.12022](https://arxiv.org/abs/2311.12022).
10. Pyatkin, V. et al. (AllenAI, 2025). *Generalizing Verifiable Instruction Following (IFBench)*. NeurIPS 2025. [arXiv:2507.02833](https://arxiv.org/abs/2507.02833).
11. Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code (HumanEval)*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
