# Cuckoo4BMetal (iOS 17+ & macOS 14+ Apple Metal GPU v3)

Standalone Swift Package running the exact same 2.51 GB `qwen35-Cuckoo-cpu-mini.sph` container directly on Apple Metal GPUs across iPhone (8 GB+ RAM, A17 Pro / A18 / A19), iPad (M-series), and macOS Apple Silicon (M1 / M2 / M3 / M4).

## Architecture Highlights

- **18 Custom Metal GPU v3 Kernels:** 128-byte coalesced Q4_LUT16 GEMV, hardware `simdgroup_matrix` Tensor-Core GEMM (M8/M16/M32/M64), fused SwiGLU + FWHT-64 rotation, and fused GQA FlashAttn256.
- **Strict FP32 Gated DeltaNet Recurrence:** all 24 linear-attention layers keep their recurrent state in 32-bit floating point to prevent numerical drift over long multi-thousand-token conversations and documents.
- **Pre-Allocated Slab-KV + Native Speculative Decoding:** bit-exact Multi-Token Prediction (MTP) + adaptive prompt-suffix lookup with lazy zero-matmul state rollback.
- **Mobile Memory Discipline:** stream-loads `qwen35-Cuckoo-cpu-mini.sph` in bounded chunks with explicit `Memory.clearCache()` passes so peak allocation stays compact inside iOS Jetsam limits.

## Adding to an iOS / iPadOS / macOS App (Xcode SwiftPM)

1. In Xcode, choose **File -> Add Package Dependencies...** and point to this repository's `apple_metal` package (or add it as a local Swift Package).
2. Add the `Cuckoo4BMetal` library product to your iOS or macOS app target.
3. For physical iPhone deployment (8 GB RAM devices such as iPhone 15 Pro / 16 Pro / 17 Pro), enable the **Increased Memory Limit** capability (`com.apple.developer.kernel.increased-memory-limit = true`) in your app's entitlements so iOS grants > 3.5 GB working headroom.
4. Bundle or download `qwen35-Cuckoo-cpu-mini.sph` (2.51 GB) and `tokenizer.json` (12.8 MB) from [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU).

```swift
import Foundation
import Cuckoo4BMetal

let engine = try Cuckoo4BMetalEngine(
    sphURL: modelDir.appendingPathComponent("qwen35-Cuckoo-cpu-mini.sph"),
    tokenizerURL: modelDir.appendingPathComponent("tokenizer.json")
)

let config = CuckooMetalGenerationConfig(
    systemPrompt: "You are a concise on-device assistant.",
    maxNewTokens: 512,
    enableThinking: false,
    useMTP: true
)

let result = engine.generate(prompt: "Explain why 4-bit rotation reduces outliers in 3 sentences.", config: config) { update in
    if update.stage == .decode {
        print(String(format: "%.1f tok/s | %d tokens", update.decodeTokPerSec, update.decodeTokens))
    }
}
print(result.finalText)
```

## Verified Apple Metal GPU v3 Measurements

Measured on Apple M1 Max (macOS arm64, 0 MB swap growth) with the exact same 2.51 GB `qwen35-Cuckoo-cpu-mini.sph` container (`benchmarks/apple_metal_gpu_verified.json`), plus clean arm64 cross-compilation against the iOS 17+ SDK (`iPhoneOS`):

| Workload | Prefill (tok/s) ↑ | Decode (tok/s) ↑ | Peak Metal Memory ↓ |
| :--- | :---: | :---: | :---: |
| C11 Code (no-think, 1-tok) | 118.2 | 25.8 | 2.66 GB |
| C11 Code (no-think, MTP 60.4%) | 280.7 | 30.5 | 2.58 GB |
| Math Reasoning (think, MTP 78.2%) | 310.8 | 37.3 | 2.60 GB |
| 1,227-Token NIAH (PASS) | 491.0 | 28.4 | 2.78 GB |
| 4,567-Token NIAH (PASS) | 461.8 | 29.1 | 2.90 GB |

*Weight-free GPU kernel tests (`cuckoo-metal --self-test` and `XCTest`) pass all 6 kernel groups (`deltanet_fp32` max error 5.24e-5, `flashattn256` max error 1.85e-4, `q4_gemv` max error 2.27e-3) at 477 - 496 GB/s effective Q4 GEMV bandwidth.*

## macOS Build, Weight-Free Kernel Tests & CLI

Requires full Xcode (`mlx-swift` compiles Metal shaders via Xcode's `metal` toolchain):

```bash
# 1. Build Release CLI and Metal shaders on Apple Silicon macOS
xcodebuild -scheme cuckoo-metal -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/cuckoo_metal_dd build

# 2. Run weight-free Metal GPU kernel unit tests (no 2.51 GB .sph required)
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# 3. Run full XCTest suite on Apple Silicon macOS
xcodebuild -scheme Cuckoo4BMetal-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/cuckoo_metal_dd test

# 4. Run inference on macOS Apple Silicon Metal GPU
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal \
  -m ../weights/qwen35-Cuckoo-cpu-mini.sph \
  -k ../weights/tokenizer.json \
  -n 256 -p "Write a lock-free ring buffer in C11."
```

## License

Licensed under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.**
