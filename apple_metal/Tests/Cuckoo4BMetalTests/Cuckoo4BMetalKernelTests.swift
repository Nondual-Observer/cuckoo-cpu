// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../../LICENSE).
// No patent license is granted for commercial use.

import XCTest
import Cuckoo4BMetal

final class Cuckoo4BMetalKernelTests: XCTestCase {
    func testWeightFreeMetalKernelsAndBandwidth() {
        let report = Cuckoo4BMetalEngine.runWeightFreeKernelSelfTest()
        print(report.summary)
        XCTAssertLessThan(report.q4GemvMaxErr, 0.05, "Q4_LUT16 GEMV error too high")
        XCTAssertLessThan(report.q4GemmM16MaxErr, 0.05, "Q4_LUT16 SimdMatrix GEMM M=16 error too high")
        XCTAssertLessThan(report.q8LinearMaxErr, 0.05, "Q8_0_G64 linear error too high")
        XCTAssertLessThan(report.fwhtSwiGLUMaxErr, 0.05, "Fused SwiGLU + FWHT-64 error too high")
        XCTAssertLessThan(report.deltaNetFP32MaxErr, 0.01, "Strict-FP32 Gated DeltaNet error too high")
        XCTAssertLessThan(report.flashAttn256MaxErr, 0.02, "Fused GQA FlashAttn256 error too high")
        XCTAssertGreaterThan(report.q4GemvEffectiveGBs, 40.0, "Q4_LUT16 GEMV bandwidth below floor")
        XCTAssertTrue(report.passed, "Weight-free Metal kernel self-test failed: \(report.summary)")
    }
}
