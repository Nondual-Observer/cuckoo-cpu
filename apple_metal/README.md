# Cuckoo4BMetal (Legacy Apple Metal SwiftPM Package)

> **v0.2.3 Update:** The unified 2.55 GB `qwen35-4b-cuckoo-v2-s63.sph` (Cuckoo 4-8-4, 4.71 bpw) container runs directly on Apple Metal GPUs (430.8 tok/s 512-token prefill, 59.4 tok/s prose MTP K=1 and 64.0 tok/s code MTP K=2 decode, and 262,144-token 4-bit spherical KV cache at 6.05 GB min VRAM) via [Cuckoo Runtime v0.2.3](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v0.2.3) (CLI, library, or HTTP server; see `mac_v023_metal_cpu_report.json` and `live_4b_metal_pi12_report.json` in benchmarks). This directory preserves the standalone `Cuckoo4BMetal` SwiftPM kernel source for archival reference.

## Architecture Highlights

- **18 Custom Metal GPU v3 Kernels:** 128-byte coalesced Q4_LUT16 GEMV, hardware `simdgroup_matrix` Tensor-Core GEMM (M8/M16/M32/M64), fused SwiGLU + FWHT-64 rotation, and fused GQA FlashAttn256.
- **Strict FP32 Gated DeltaNet Recurrence:** all 24 linear-attention layers keep their recurrent state in 32-bit floating point to prevent numerical drift over long multi-thousand-token conversations and documents.
- **Pre-Allocated Slab-KV + Native Speculative Decoding:** bit-exact Multi-Token Prediction (MTP) + adaptive prompt-suffix lookup with lazy zero-matmul state rollback.
- **Mobile Memory Discipline:** stream-loads `.sph` weights in bounded chunks with explicit `Memory.clearCache()` passes so peak allocation stays compact inside iOS Jetsam limits.

## Adding to an iOS / iPadOS / macOS App (Xcode SwiftPM)

1. In Xcode, choose **File -> Add Package Dependencies...** and point to this repository's `apple_metal` package (or add it as a local Swift Package).
2. Add the `Cuckoo4BMetal` library product to your iOS or macOS app target.
3. For physical iPhone deployment (8 GB RAM devices such as iPhone 15 Pro / 16 Pro / 17 Pro), enable the **Increased Memory Limit** capability (`com.apple.developer.kernel.increased-memory-limit = true`) in your app's entitlements so iOS grants > 3.5 GB working headroom.
4. For the current 2.55 GB unified weights (`qwen35-4b-cuckoo-v2-s63.sph`, [Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU](https://huggingface.co/Nondual-Observer/Qwen3.5-4B-DOT-Cuckoo-CPU)), use [Cuckoo Runtime v0.2.3](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v0.2.3) (`libsph_shared.dylib`).

```swift
import Foundation
import Cuckoo4BMetal

let engine = try Cuckoo4BMetalEngine(
    sphURL: modelDir.appendingPathComponent("model.sph"),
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

## Current Apple Metal GPU Measurements (Cuckoo Runtime v0.2.3)

Verified measurements for `qwen35-4b-cuckoo-v2-s63.sph` (2.55 GB) on Apple M1 Max Metal live in [`../benchmarks/mac_v023_metal_cpu_report.json`](../benchmarks/mac_v023_metal_cpu_report.json) (430.8 tok/s 512-token prefill, 181.1 tok/s 16K prefill, 59.4 tok/s prose MTP K=1 decode, 64.0 tok/s code MTP K=2 decode) and [`../benchmarks/live_4b_metal_pi12_report.json`](../benchmarks/live_4b_metal_pi12_report.json) (12/12 Pi scenarios up to 262,144 tokens, 6.05 GB min VRAM).

## macOS Build and Weight-Free Kernel Tests

Requires full Xcode (mlx-swift compiles Metal shaders via Xcode's `metal` toolchain):

```bash
# 1. Build Release CLI and Metal shaders on Apple Silicon macOS
xcodebuild -scheme cuckoo-metal -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/cuckoo_metal_dd build

# 2. Run weight-free Metal GPU kernel unit tests (no .sph weights required)
/tmp/cuckoo_metal_dd/Build/Products/Release/cuckoo-metal --self-test

# 3. Run full XCTest suite on Apple Silicon macOS
xcodebuild -scheme Cuckoo4BMetal-Package -configuration Release \
  -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath /tmp/cuckoo_metal_dd test
```

## License

Licensed under the Cuckoo Non-Commercial Research License v1.0 ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.**
