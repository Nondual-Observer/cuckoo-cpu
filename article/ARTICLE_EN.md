# Cuckoo 4-8-4 (4.7 bpw) on Qwen3.5-4B: 2.55 GB Spherical Engine for CUDA, Metal, and CPU

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 27, 2026  
**Russian version:** [ARTICLE_RU.md](ARTICLE_RU.md) · **Repositories:** [Cuckoo Runtime v0.2.3](https://github.com/Nondual-Observer/cuckoo-runtime) · [Hugging Face](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU) · [GitHub](https://github.com/Nondual-Observer/cuckoo-cpu)  
**Theory (DOT):** [Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
**License:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.**  
**Patent Pending (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007, No. 2026138397.

---

## 1. Introduction

The hybrid Qwen3.5-4B architecture combines 24 GatedDeltaNet linear-attention layers, 8 full-attention layers, and an integrated multi-token prediction (MTP) draft module. The unquantized 16-bit checkpoint occupies 9.32 GB on disk, exceeds 12 GB host RAM during CPU inference, and runs into VRAM limits quickly at long context lengths. Standard uniform 4-bit quantization shrinks disk size, but coordinate outliers distort next-token probability distributions and increase premature truncation or stalled reasoning chains.

The goal of this release is to pack Qwen3.5-4B into a single 2.55 GB spherical container using the Cuckoo 4-8-4 scheme at 4.71 bpw total with zero external calibration texts and zero fine-tuning, match 16-bit reasoning fidelity, and run natively across NVIDIA CUDA, Apple Silicon Metal, and x86_64/ARM64 CPUs under Cuckoo Runtime v0.2.3 (snapshot `6ccfdc6`), shipping C11 ABI v1.7 with 213 exported symbols.

All evaluations are organized across three comparison baselines:
- **16-bit:** original unquantized Qwen/Qwen3.5-4B weights (9.32 GB BF16) from public 32K reference traces and PyTorch BF16 on ARM64 CPU;
- **4-bit:** standard 4-bit Q4_K_M weights (2.74 – 3.01 GB without embedded draft head) for disk footprint and pure-CPU RAM comparison;
- **Cuckoo 4-8-4 (4.7 bpw):** unified 2.55 GB container `qwen35-4b-cuckoo-v2-s63.sph` (4.71 bpw total) with an embedded 15-tensor MTP draft module and 4-bit spherical KV cache.

---

## 2. Container Design and Distribution Fidelity

![Qwen3.5-4B Model Specifications](../cards/01_specs_en.png)

*Architectural specifications of 16-bit BF16, standard 4-bit, and the 2.55 GB Cuckoo spherical container.*

The container `qwen35-4b-cuckoo-v2-s63.sph` is built without external calibration corpora around four engineering choices:
1. **Orthogonal spherical weight alignment.** Before quantization, weight matrices undergo fast orthogonal rotation so outlier energy distributes smoothly over the hypersphere without external calibration corpora such as WikiText or C4.
2. **Mixed-precision protection for sensitive gates.** Full-attention key/value/output projections, sensitive upper-layer outputs, and all layer norms plus GatedDeltaNet recurrent gates stay in 8-bit or full 32-bit precision so numerical error does not accumulate across long contexts.
3. **Embedded 15-tensor MTP draft module.** Multi-token speculative drafting resides inside the same 2.55 GB container, accelerating single-stream GPU decode while keeping greedy token output bit-exact.
4. **4-bit spherical KV cache and loop control.** Positional rotary channels in keys are handled separately from semantic channels, keeping 262,144-token context within a 3.09 GB 4-bit KV cache while built-in loop guarding prevents repetitive stalls without distorting logits.

Across the 56 multilingual prompts of c4_beacon56 (15,815 tokens), Kullback-Leibler divergence (KLD) against 16-bit BF16 measures 0.0274 with 95.7% Top-1 token agreement and a 0.9993 perplexity ratio (the -0.07% offset lies within numerical noise; `benchmarks/c4_beacon56_v2_s63_verified.json`). In deterministic v0.2.3 verification checks on Tesla T4, single-step auto1sl, MTP K=1 to K=3, and 4,195-token DeltaNet WY prefill all match strict FP32 inside the container across all 128/128 positions (`benchmarks/t4_v023_roofline_report.json`).

---

## 3. Memory, Speed, and Long Context up to 260K

On an 8-core ARM64 CPU without GPU, Cuckoo lowers peak process memory from 12.05 GB in 16-bit PyTorch and 6.09 GB in standard 4-bit down to 2.92 GB alongside a 2.55 GB disk container, fitting easily inside standard laptop RAM without swapping.

![Pure-CPU Runtime Memory on ARM64](../cards/02_memory_cpu_en.png)

*On the same 8-core ARM64 host without GPU, Cuckoo lowers peak process RAM 4.1x vs. 16-bit and 2.1x vs. 4-bit (`benchmarks/arm64_cpu_v2_s63_verified.json`).*

Under Cuckoo Runtime v0.2.3 (`6ccfdc6`), CUDA Roofline Recovery strips cuBLAS from hot loops with 0 B register spills and lifts Tesla T4 single-step decode from 17.87 tok/s (strict FP32) to 58.29 tok/s (148.6 GB/s effective bandwidth), outpacing `llama.cpp Q4_K_M` (55.50 tok/s, 2.73 GB) without speculation. Enabling embedded MTP raises Tesla T4 decode to 83.94 tok/s at K=1 and 91.56 tok/s at K=2 (233.5 GB/s effective), while 475-token prefill reaches 1,296.7 tok/s and 4,195-token WY prefill hits 1,053.9 tok/s (2.50x faster). On Apple M1 Max Metal, decode reaches 59.4 tok/s on prose (K=1) and 64.0 tok/s on code (K=2, 163.2 GB/s effective), with 430.8 tok/s 512-token prefill and 181.1 tok/s 16K prefill. On 8-core ARM64 CPU (0% GPU), decode accelerates from 10.48 tok/s (strict) to 24.08 tok/s at K=0 and 29.10 tok/s at K=2 (74.2 GB/s effective) with 150.8 tok/s prefill.

![Cuckoo GPU and CPU Decode Speed](../cards/03_speed_gpu_en.png)

*Cuckoo Runtime v0.2.3 decode throughput across NVIDIA Tesla T4 (58.29 -> 91.56 tok/s), Apple M1 Max Metal (55.1 -> 64.0 tok/s on code), and ARM64 CPU 8T (24.08 -> 29.10 tok/s) with 128/128 bit-exact T4 parity against strict FP32 (`benchmarks/t4_v023_roofline_report.json`, `benchmarks/mac_v023_metal_cpu_report.json`).*

| Workload and Context | Backend | KV Cache, GB | Min. Memory / VRAM, GB | Result |
| :--- | :--- | ---: | ---: | :--- |
| Agent Tool Calls 262K | Apple Metal (4-bit KV) | 3.09 | 6.05 | 12/12 pass |
| NIAH Key Search 32K / 131K | Tesla T4 CUDA | N/A | 3.75 / 6.97 | 4/4 pass |
| NIAH Key Search 260K | Tesla T4 CUDA | N/A | 11.36 | 2/2 pass |

*At 262,144 tokens, the 4-bit spherical KV cache shrinks memory from 8.59 GB (16-bit reference) to 3.09 GB, saving 5.50 GB (`benchmarks/live_4b_metal_pi12_report.json`). On 259,927-token NIAH prompts on a single 16 GB Tesla T4, both keys and their sum are recovered in both greedy and passport sampling modes using 11.36 GB VRAM at 5.8 – 5.9 tok/s (`benchmarks/v2_4b_32k_80k_audit.json`). Five of six NIAH traces reach the token cap after printing both keys and their sum (`closed: false`), while the 131K passport run closes `</think>` cleanly.*

---

## 4. Reasoning Benchmarks at 32K and 80K Ceilings

A hard 32,768-token generation ceiling cuts off valid multi-step reasoning traces before completion on compact 4B reasoning models. All 820 core tasks below (262 MATH-500 L4-L5, 198 GPQA Diamond, 300 IFBench, 30 AIME 2025, and 30 AIME 2026) are evaluated under one unified grader at both the 32K cap and the native 80K ceiling. Public 16-bit BF16 traces exist only at 32K, so Cuckoo 80K vs. 16-bit 32K compares different generation budgets; at an equal 32K ceiling, Cuckoo generates longer reasoning chains and trails 16-bit on 4 of 5 math and science sets while leading cleanly on IFBench. In the charts below, a healthy cutoff hits the token limit without repeating, whereas a stall flags a repetition loop.

![MATH-500 L4-L5 at 32K and 80K](../cards/04_b01_math500_en.png)

On the difficult MATH-500 levels 4 – 5 subset, lifting the artificial 32K cap cuts unclosed traces from 10.3% (26 healthy cuts and 1 loop) down to 0.4%, leaving only one healthy cut and zero loops. Solved accuracy climbs from 81.7% to 88.9% against the 87.2% 16-bit 32K reference, while full 500-problem accuracy rises from 86.4% to 91.0%.

![GPQA Diamond at 32K and 80K](../cards/04_b02_gpqa_diamond_en.png)

On PhD-level GPQA Diamond science problems, the 32K cap hits 26.8% healthy cutoffs with zero loops; raising the limit to 80K drops unclosed chains to zero and recovers accuracy from 58.6% to 72.7% against the 73.9% 16-bit 32K mark.

![AllenAI IFBench at 32K](../cards/04_b03_ifbench_en.png)

On AllenAI IFBench strict instruction following, Cuckoo achieves 197/300 (65.7%) vs. 169/300 (56.3%) in 16-bit BF16, a gain of +28 tasks (+9.3 percentage points), with 68.3% loose accuracy while cutting unclosed cutoffs from 14.3% down to 0.3% with 1 healthy cut, zero unclosed loops, and 3 completed traces flagged by the loop detector.

![AIME 2025 at 32K and 80K](../cards/04_b04_aime2025_en.png)

On AIME 2025, opening the window to 80K cuts healthy cutoffs from 46.7% to 10.0% with zero loops and raises solved accuracy from 50.0% to 70.0% against the 62.5% 16-bit mark at 32K.

![AIME 2026 at 32K and 80K](../cards/04_b05_aime2026_en.png)

On AIME 2026 at 80K, healthy cutoffs drop from 56.7% to 3.3% (one problem with zero loops) while accuracy jumps from 43.3% to 80.0% against the 61.7% 16-bit mark at 32K.

| Benchmark | Tasks | 16-bit, 32K | Cuckoo, 32K | **Cuckoo, 80K** |
| :--- | :---: | :---: | :---: | :---: |
| AllenAI IFBench | 300 | 56.3 | **65.7** | N/A |
| MATH-500 | 500 | N/A | 86.4 | **91.0** |
| MATH-500 L4-L5 | 262 | 87.2 | 81.7 | **88.9** |
| GPQA Diamond | 198 | **73.9** | 58.6 | 72.7 |
| AIME 2025 | 30 | 62.5 | 50.0 | **70.0** |
| AIME 2026 | 30 | 61.7 | 43.3 | **80.0** |

*Values are percentages. Additional 32K full and partial evaluations record 87.8% on HumanEval (164), 95.5% on GSM8K (200), 95.5% on ARC-Challenge (200), 72.9% on MMLU-Pro (140), and 75.0% on CodeCheck (48). Full audit counters and VRAM records live in `benchmarks/v2_4b_32k_80k_audit.json`.*

---

## 5. Limitations and Conclusion

The unified 4-bit Cuckoo container for Qwen3.5-4B weighs 2.55 GB on disk, preserves 0.0274 KLD vs. 16-bit BF16 without external calibration corpora, runs up to 262,144 tokens inside a 4-bit KV cache, and approaches or surpasses the 16-bit 32K baseline when run at its native 80K ceiling.

**Limitations:**
1. **Unequal 32K vs. 80K ceilings:** 16-bit BF16 scores come from public 32K reference traces and were not evaluated at 80K; at an equal 32K ceiling, Cuckoo truncates more long derivations and trails 16-bit on 4 of 5 reasoning sets.
2. **Sensitivity to artificial 32K truncation:** capping generation at 32,768 tokens prematurely truncates valid multi-step derivations on GPQA Diamond and competition math; full reasoning accuracy requires the 80K ceiling.
3. **Single-run variance on small exams:** AIME 2025 and AIME 2026 contain 30 problems each, so a gap of 1 – 2 problems reflects single-run variance.
4. **Text-only container:** the vision encoder of Qwen3.5-4B is removed during packing to minimize disk and runtime memory footprints.
5. **Dedicated runtime required:** `.sph` containers run through `cuckoo-runtime` v0.2.0 (`cuckoo_llm` or the OpenAI HTTP server) and are not loaded directly by standard PyTorch or vLLM loaders.

---

## 6. References

1. Qwen Team (2026). *Qwen3.5-4B Model Card and Weights*. [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0).
2. Zhuk, I. M. (2026). *Theory of Observed Distinction (DOT), Volumes I and II*. [Hexagon Vol. I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Vol. II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
3. Tseng, A. et al. (2024). *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML 2024. [arXiv:2402.04396](https://arxiv.org/abs/2402.04396).
4. Ashkboos, S. et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS 2024. [arXiv:2404.00456](https://arxiv.org/abs/2404.00456).
5. Yang, S., Kautz, J., Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
6. Hendrycks, D. et al. (2021), Lightman, H. et al. (2023). *Measuring Mathematical Problem Solving With the MATH Dataset (MATH-500)*. [arXiv:2103.03874](https://arxiv.org/abs/2103.03874) · [arXiv:2305.20050](https://arxiv.org/abs/2305.20050).
7. Rein, D. et al. (2023). *GPQA: A Graduate-Level Google-Proof Q&A Benchmark*. [arXiv:2311.12022](https://arxiv.org/abs/2311.12022).
8. Pyatkin, V. et al. (AllenAI, 2025). *Generalizing Verifiable Instruction Following (IFBench)*. NeurIPS 2025. [arXiv:2507.02833](https://arxiv.org/abs/2507.02833).
