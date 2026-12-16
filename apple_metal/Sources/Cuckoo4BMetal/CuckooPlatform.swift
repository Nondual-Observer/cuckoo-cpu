// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../../LICENSE).
// No patent license is granted for commercial use.

import Foundation
import Darwin
import MLX

#if os(iOS)
@_silgen_name("os_proc_available_memory")
private func cuckoo_os_proc_available_memory() -> Int
#endif

// MARK: - Platform-Aware Compute DType (Native BF16 on Apple Silicon / iPhone, FP32 on iOS Simulator)

#if targetEnvironment(simulator)
public let cuckooComputeDType: DType = .float32
public let cuckooMetalComputeScalarName: String = "float"
#else
public let cuckooComputeDType: DType = .bfloat16
public let cuckooMetalComputeScalarName: String = "bfloat"
#endif

// MARK: - Errors & Cancellation

public enum CuckooMetalError: LocalizedError {
    case missingFiles(String)
    case invalidHeader(String)
    case corruptedPayload(String)
    case unsupportedTensor(String)

    public var errorDescription: String? {
        switch self {
        case .missingFiles(let msg): return "Missing model files: \(msg)"
        case .invalidHeader(let msg): return "Invalid SPH4CPU v4 header: \(msg)"
        case .corruptedPayload(let msg): return "Failed to read .sph payload: \(msg)"
        case .unsupportedTensor(let msg): return "Unsupported tensor metadata: \(msg)"
        }
    }
}

public final class CuckooCancellationToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled: Bool = false

    public init() {}

    public func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    public func reset() {
        lock.lock()
        cancelled = false
        lock.unlock()
    }

    public var isCancelled: Bool {
        lock.lock()
        let v = cancelled
        lock.unlock()
        return v
    }
}

// MARK: - Generation Config, Stream Updates & Result

public struct CuckooMetalGenerationConfig: Sendable {
    public var systemPrompt: String
    public var maxNewTokens: Int
    public var enableThinking: Bool
    public var useMTP: Bool
    public var usePromptLookup: Bool
    public var initialLookupMaxDraft: Int

    public init(
        systemPrompt: String = "You are a helpful, concise assistant.",
        maxNewTokens: Int = 2048,
        enableThinking: Bool = false,
        useMTP: Bool = true,
        usePromptLookup: Bool = true,
        initialLookupMaxDraft: Int = 7
    ) {
        self.systemPrompt = systemPrompt
        self.maxNewTokens = maxNewTokens
        self.enableThinking = enableThinking
        self.useMTP = useMTP
        self.usePromptLookup = usePromptLookup
        self.initialLookupMaxDraft = initialLookupMaxDraft
    }
}

public struct CuckooMetalStreamUpdate: Sendable {
    public enum Stage: String, Sendable {
        case prefill
        case decode
    }

    public var stage: Stage
    public var prefillDoneTokens: Int = 0
    public var prefillTotalTokens: Int = 0
    public var prefillTokPerSec: Double = 0
    public var decodeTokens: Int = 0
    public var decodeTokPerSec: Double = 0
    public var partialText: String = ""

    public init(stage: Stage) {
        self.stage = stage
    }
}

public struct CuckooMetalGenerationResult: Sendable {
    public let backend: String
    public let thinkingText: String
    public let finalText: String
    public let loadMs: Double
    public let modelBytesLoaded: Int64
    public let promptTokens: Int
    public let generatedTokens: Int
    public let hitTokenLimit: Bool
    public let wasCancelled: Bool
    public let prefillMs: Double
    public let prefillTokPerSec: Double
    public let decodeMs: Double
    public let decodeTokPerSec: Double
    public let mtpAccepted: Int
    public let mtpDrafted: Int
    public let mtpAcceptPct: Double
    public let lookupAccepted: Int
    public let lookupDrafted: Int
    public let lookupAcceptPct: Double
    public let peakMetalMB: Double
    public let processFootprintMB: Double
    public let iosHeadroomMB: Double?
    public let totalWallSec: Double
}

public struct CuckooKernelSelfTestReport: Sendable {
    public let passed: Bool
    public let q4GemvMaxErr: Float
    public let q4GemmM16MaxErr: Float
    public let q8LinearMaxErr: Float
    public let fwhtSwiGLUMaxErr: Float
    public let deltaNetFP32MaxErr: Float
    public let flashAttn256MaxErr: Float
    public let q4GemvEffectiveGBs: Double
    public let summary: String
}

// MARK: - Memory Telemetry (macOS & iOS Jetsam Headroom)

public enum CuckooMemoryTelemetry {
    public static func readProcessFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr: kern_return_t = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / (1024.0 * 1024.0)
    }

    public static func readIOSAvailableMemoryMB() -> Double? {
        #if os(iOS)
        let bytes = cuckoo_os_proc_available_memory()
        if bytes > 0 {
            return Double(bytes) / (1024.0 * 1024.0)
        }
        return nil
        #else
        return nil
        #endif
    }
}
