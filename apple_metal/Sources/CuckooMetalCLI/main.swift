// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../../LICENSE).
// No patent license is granted for commercial use.

import Foundation
import Cuckoo4BMetal

func printUsage() {
    print("""
    cuckoo-metal - Native Apple Metal GPU v3 CLI for Qwen3.5-4B (.sph v4)

    Usage:
      cuckoo-metal --self-test
      cuckoo-metal -m <path/to/qwen35-Cuckoo-cpu-mini.sph> -k <path/to/tokenizer.json> -p "<prompt>" [options]

    Options:
      -m, --model <path>        Path to qwen35-Cuckoo-cpu-mini.sph (2.51 GB)
      -k, --tokenizer <path>    Path to tokenizer.json
      -p, --prompt <text>       User prompt text
      -s, --system <text>       System prompt (default: helpful concise assistant)
      -n, --max-tokens <int>    Maximum generated tokens (default: 512)
      --think                   Enable <think> reasoning mode (default: instant no-think)
      --no-mtp                  Disable native MTP speculative decoding
      --no-lookup               Disable prompt suffix lookup speculative decoding
      --profile                 Run 1/8/16/32-token Metal GPU step latency profiler
      --bench-json <path>       Write machine-readable benchmark JSON metrics
      --self-test               Run weight-free Metal GPU kernel accuracy & bandwidth tests (no .sph needed)
      -h, --help                Show this help
    """)
}

let args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty || args.contains("-h") || args.contains("--help") {
    printUsage()
    exit(0)
}

if args.contains("--self-test") {
    let rep = Cuckoo4BMetalEngine.runWeightFreeKernelSelfTest()
    print(rep.summary)
    exit(rep.passed ? 0 : 1)
}

var modelPath = ""
var tokPath = ""
var prompt = ""
var systemPrompt = "You are a helpful, concise assistant."
var maxTokens = 512
var enableThinking = false
var useMTP = true
var useLookup = true
var runProfile = false
var benchJSONPath = ""

var i = 0
while i < args.count {
    let a = args[i]
    switch a {
    case "-m", "--model":
        i += 1; if i < args.count { modelPath = args[i] }
    case "-k", "--tokenizer":
        i += 1; if i < args.count { tokPath = args[i] }
    case "-p", "--prompt":
        i += 1; if i < args.count { prompt = args[i] }
    case "-s", "--system":
        i += 1; if i < args.count { systemPrompt = args[i] }
    case "-n", "--max-tokens":
        i += 1; if i < args.count { maxTokens = Int(args[i]) ?? maxTokens }
    case "--think":
        enableThinking = true
    case "--no-mtp":
        useMTP = false
    case "--no-lookup":
        useLookup = false
    case "--profile":
        runProfile = true
    case "--bench-json":
        i += 1; if i < args.count { benchJSONPath = args[i] }
    default:
        break
    }
    i += 1
}

guard !modelPath.isEmpty else {
    fputs("Error: --model <path/to/qwen35-Cuckoo-cpu-mini.sph> is required (or pass --self-test).\n", stderr)
    exit(2)
}

let sphURL = URL(fileURLWithPath: modelPath)
let tokURL: URL
if tokPath.isEmpty {
    tokURL = sphURL.deletingLastPathComponent().appendingPathComponent("tokenizer.json")
} else {
    tokURL = URL(fileURLWithPath: tokPath)
}

do {
    let engine = try Cuckoo4BMetalEngine(sphURL: sphURL, tokenizerURL: tokURL)
    fputs(String(format: "[Cuckoo4BMetal] Loaded %@ (%.2f GB) in %.2f s (hasMTP=%@)\n",
                 sphURL.lastPathComponent,
                 Double(engine.residentWeightsBytes) / 1e9,
                 engine.loadMs / 1000.0,
                 engine.hasMTP ? "true" : "false"), stderr)

    if runProfile {
        engine.profileDecodeStep()
    }

    if !prompt.isEmpty {
        let cfg = CuckooMetalGenerationConfig(
            systemPrompt: systemPrompt,
            maxNewTokens: maxTokens,
            enableThinking: enableThinking,
            useMTP: useMTP,
            usePromptLookup: useLookup
        )
        let res = engine.generate(prompt: prompt, config: cfg)
        if enableThinking && !res.thinkingText.isEmpty {
            print("<think>\n\(res.thinkingText)\n</think>\n")
        }
        print(res.finalText)
        fputs(String(
            format: "\n[Cuckoo4BMetal STATS] backend=%@ | prompt=%d tok (%.1f tok/s, %.1f ms) | decode=%d tok (%.1f tok/s, %.1f ms) | MTP=%d/%d (%.1f%%) Lookup=%d/%d (%.1f%%) | peakMetal=%.1f MB footprint=%.1f MB\n",
            res.backend,
            res.promptTokens, res.prefillTokPerSec, res.prefillMs,
            res.generatedTokens, res.decodeTokPerSec, res.decodeMs,
            res.mtpAccepted, res.mtpDrafted, res.mtpAcceptPct,
            res.lookupAccepted, res.lookupDrafted, res.lookupAcceptPct,
            res.peakMetalMB, res.processFootprintMB
        ), stderr)

        if !benchJSONPath.isEmpty {
            let payload: [String: Any] = [
                "backend": res.backend,
                "load_ms": round(res.loadMs * 10) / 10,
                "model_bytes_loaded": res.modelBytesLoaded,
                "prompt_tokens": res.promptTokens,
                "generated_tokens": res.generatedTokens,
                "prefill_ms": round(res.prefillMs * 10) / 10,
                "prefill_tok_per_sec": round(res.prefillTokPerSec * 10) / 10,
                "decode_ms": round(res.decodeMs * 10) / 10,
                "decode_tok_per_sec": round(res.decodeTokPerSec * 10) / 10,
                "mtp_accepted": res.mtpAccepted,
                "mtp_drafted": res.mtpDrafted,
                "mtp_accept_pct": round(res.mtpAcceptPct * 10) / 10,
                "lookup_accepted": res.lookupAccepted,
                "lookup_drafted": res.lookupDrafted,
                "lookup_accept_pct": round(res.lookupAcceptPct * 10) / 10,
                "peak_metal_mb": round(res.peakMetalMB * 10) / 10,
                "process_footprint_mb": round(res.processFootprintMB * 10) / 10,
                "final_text": res.finalText,
            ]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: benchJSONPath))
        }
    }
} catch {
    fputs("Fatal error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
