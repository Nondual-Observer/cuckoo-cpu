// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../../LICENSE).
// No patent license is granted for commercial use.

import Foundation
import Darwin
import MLX
import MLXFast
import MLXNN

// MARK: - Layer Cache for Qwen3.5-4B Metal GPU v3 (24 Strict-FP32 Gated DeltaNet + 8 Pre-Allocated Slab-KV FullAttn)

private final class Cuckoo4BMetalLayerCache {
    let isFull: Bool
    var convState: MLXArray? = nil   // [1, 3, 8192] cuckooComputeDType
    var ssmState: MLXArray? = nil    // [1, 32, 128, 128] Float32 (zero drift over 32K context)

    // Pre-allocated slab KV cache (zero O(T^2) per-chunk copies!)
    var keysBuf: MLXArray? = nil     // [1, 4, cap, 256] cuckooComputeDType
    var valuesBuf: MLXArray? = nil   // [1, 4, cap, 256] cuckooComputeDType
    var kvCap: Int = 0
    var offset: Int = 0

    // Speculative verify snapshot (zero-matmul lazy rollback!)
    var snapConvState: MLXArray? = nil
    var snapSSMState: MLXArray? = nil
    var snapMixedQKV: MLXArray? = nil
    var snapK: MLXArray? = nil
    var snapV: MLXArray? = nil
    var snapG: MLXArray? = nil
    var snapBeta: MLXArray? = nil
    var snapOffset: Int = 0

    init(isFull: Bool) {
        self.isFull = isFull
    }

    /// Pre-reserves slab capacity upfront (eliminates repeated KV reallocations over long context)
    func reserveKV(capacity: Int, nKV: Int, headDim: Int, dtype: DType) {
        guard isFull else { return }
        let alignedCap = max(512, ((capacity + 255) / 256) * 256)
        if keysBuf == nil || alignedCap > kvCap {
            let allocK = MLXArray.zeros([1, nKV, alignedCap, headDim], dtype: dtype)
            let allocV = MLXArray.zeros([1, nKV, alignedCap, headDim], dtype: dtype)
            if let oldK = keysBuf, let oldV = valuesBuf, offset > 0 {
                allocK[0..., 0..., 0..<offset, 0...] = oldK[0..., 0..., 0..<offset, 0...]
                allocV[0..., 0..., 0..<offset, 0...] = oldV[0..., 0..., 0..<offset, 0...]
            }
            keysBuf = allocK
            valuesBuf = allocV
            kvCap = alignedCap
        }
    }

    /// Appends newK/newV into contiguous slab buffers and returns (keysBuf, valuesBuf, totalKV, kvCap) with ZERO slice copies!
    func appendKVSlab(newK: MLXArray, newV: MLXArray) -> (MLXArray, MLXArray, Int, Int) {
        let S = newK.dim(2)
        let needed = offset + S
        if keysBuf == nil || needed > kvCap {
            // Grow generously (>= 2048 steps or 1.5x) to avoid repeated KV copies during long decode!
            let growTarget = max(needed + 2048, (kvCap * 3) / 2)
            let newCap = max(512, ((growTarget + 255) / 256) * 256)
            let B = newK.dim(0)
            let nKV = newK.dim(1)
            let hd = newK.dim(3)
            let allocK = MLXArray.zeros([B, nKV, newCap, hd], dtype: newK.dtype)
            let allocV = MLXArray.zeros([B, nKV, newCap, hd], dtype: newV.dtype)
            if let oldK = keysBuf, let oldV = valuesBuf, offset > 0 {
                allocK[0..., 0..., 0..<offset, 0...] = oldK[0..., 0..., 0..<offset, 0...]
                allocV[0..., 0..., 0..<offset, 0...] = oldV[0..., 0..., 0..<offset, 0...]
            }
            keysBuf = allocK
            valuesBuf = allocV
            kvCap = newCap
        }
        keysBuf![0..., 0..., offset..<needed, 0...] = newK
        valuesBuf![0..., 0..., offset..<needed, 0...] = newV
        offset = needed
        return (keysBuf!, valuesBuf!, offset, kvCap)
    }

    func clearSpecSnapshots() {
        snapConvState = nil
        snapSSMState = nil
        snapMixedQKV = nil
        snapK = nil
        snapV = nil
        snapG = nil
        snapBeta = nil
    }
}

private struct SphTensorMeta {
    let name: String
    let dtype: String
    let rows: Int
    let cols: Int
    let offset: UInt64
    let nbytes: Int
}

private struct PlanarQMat {
    let words: MLXArray   // Q4: [N, K/8] UInt32
    let scales: MLXArray  // [N, K/64] Float16
    let rows: Int
    let cols: Int
}

private struct MLXQ8Mat {
    let words: MLXArray   // [N, K/4] UInt32 (int8 ^ 0x80 -> uint8)
    let scales: MLXArray  // [N, K/64] cuckooComputeDType
    let biases: MLXArray  // [N, K/64] cuckooComputeDType (-128.0 * scales)
    let rows: Int
    let cols: Int
}

private struct Cuckoo4BMetalLayer {
    let isFull: Bool
    var wqkvFull: PlanarQMat? = nil  // [10240, 2560] = [wq(8192); wk(1024); wv(1024)]
    var wo: MLXQ8Mat? = nil
    var qNorm: MLXArray? = nil
    var kNorm: MLXArray? = nil

    var wqkvz: PlanarQMat? = nil     // [12288, 2560] = [wqkv(8192); wz(4096)]
    var wabT: MLXArray? = nil        // [2560, 64] = [waT(32), wbT(32)]
    var wout: MLXQ8Mat? = nil
    var convW: MLXArray? = nil       // [8192, 4] cuckooComputeDType
    var negExpAF32: MLXArray? = nil  // [32] Float32
    var dtBiasF32: MLXArray? = nil   // [32] Float32
    var laNorm: MLXArray? = nil      // [128] cuckooComputeDType

    var wGateUp: PlanarQMat!         // [18432, 2560] = [wGate(9216); wUp(9216)]
    var wDown: PlanarQMat!
}

private struct Cuckoo4BMetalMTP {
    let fc: PlanarQMat
    let wkvOnly: PlanarQMat          // [2048, 2560] = [wk(1024); wv(1024)]
    let layer: Cuckoo4BMetalLayer
    let normProjT: MLXArray
}

// MARK: - Native 128B-Coalesced Tensor-Core + Fused GQA FlashAttn256 Metal GPU Runtime v3 (`SPH4CPU` v4)

public final class Cuckoo4BMetalEngine {
    public let sphURL: URL
    public let numLayers: Int
    public let hiddenSize: Int
    public let intermediateSize: Int
    public let nHeads: Int
    public let nKVHeads: Int
    public let headDim: Int
    public let rotaryDim: Int
    public let ropeBase: Float
    public let rmsEps: Float
    public let vocabSize: Int
    public let wDownFWHT64: Bool
    public let residentWeightsBytes: Int
    public let loadMs: Double
    public let hasMTP: Bool

    public let tokenizer: CuckooBPETokenizer
    private let lut16F32: MLXArray       // [16] Float32
    private let onesD: MLXArray          // [D] cuckooComputeDType

    private let embedTokensQ4: PlanarQMat
    private let finalProjT: MLXArray
    private let layers: [Cuckoo4BMetalLayer]
    private let mtp: Cuckoo4BMetalMTP?
    private let mtpBaseVocabIDs: [Int]
    private var dims3Cache: [UInt64: MLXArray] = [:]
    private var dims2Cache: [UInt64: MLXArray] = [:]
    private var dims1Cache: [Int: MLXArray] = [:]

    private static let computeVec4Name: String = (cuckooMetalComputeScalarName == "float") ? "float4" : "bfloat4"

    #if !targetEnvironment(simulator)
    private static let simdMatrixHeader: String = "#include <metal_simdgroup_matrix>\n"
    #endif

    // MARK: - Load-Time Planar Split Kernels

    private static let kernSplitQ4: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_split_q4_k",
        inputNames: ["raw_u8", "dims"],
        outputNames: ["w_u32", "w_sc"],
        source: """
            uint N = dims[0];
            uint nb = dims[1];
            uint b = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            if (b >= nb || row >= N) return;

            const device uint8_t* bp = raw_u8 + (size_t(row) * size_t(nb) + size_t(b)) * 34ul;
            device uint* dst_w = w_u32 + (size_t(row) * size_t(nb) + size_t(b)) * 8ul;
            #pragma unroll
            for (uint w = 0; w < 8; ++w) {
                uint o = w << 2;
                dst_w[w] = uint(bp[o]) | (uint(bp[o + 1u]) << 8u) | (uint(bp[o + 2u]) << 16u) | (uint(bp[o + 3u]) << 24u);
            }
            uint16_t sc_bits = uint16_t(bp[32]) | (uint16_t(bp[33]) << 8u);
            w_sc[size_t(row) * size_t(nb) + size_t(b)] = as_type<half>(sc_bits);
        """
    )

    private static let kernSplitQ8ToMLX: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_split_q8_mlx_k",
        inputNames: ["raw_u8", "dims"],
        outputNames: ["w_u32", "w_sc", "w_bi"],
        source: """
            uint N = dims[0];
            uint nb = dims[1];
            uint b = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            if (b >= nb || row >= N) return;

            const device uint8_t* bp = raw_u8 + (size_t(row) * size_t(nb) + size_t(b)) * 66ul;
            device uint* dst_w = w_u32 + (size_t(row) * size_t(nb) + size_t(b)) * 16ul;
            #pragma unroll
            for (uint w = 0; w < 16; ++w) {
                uint o = w << 2;
                uint packed = uint(bp[o]) | (uint(bp[o + 1u]) << 8u) | (uint(bp[o + 2u]) << 16u) | (uint(bp[o + 3u]) << 24u);
                dst_w[w] = packed ^ 0x80808080u;
            }
            uint16_t sc_bits = uint16_t(bp[64]) | (uint16_t(bp[65]) << 8u);
            float scf = float(as_type<half>(sc_bits));
            size_t soff = size_t(row) * size_t(nb) + size_t(b);
            w_sc[soff] = \(cuckooMetalComputeScalarName)(scf);
            w_bi[soff] = \(cuckooMetalComputeScalarName)(scf * -128.0f);
        """
    )

    // MARK: - Embed Lookup + v3 128-Byte Cache-Line Coalesced Q4 GEMV & Matrix-Engine GEMM Kernels

    private static let kernQ4EmbedLookup: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_embed_coal_k",
        inputNames: ["tok_ids", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            uint M = dims[0];
            uint D = dims[1];
            uint V = dims[2];
            uint words = D >> 3;
            uint idx = thread_position_in_grid.x;
            uint m = thread_position_in_grid.y;
            if (idx >= words || m >= M) return;

            int tid = tok_ids[m];
            uint safe_tid = (tid >= 0 && uint(tid) < V) ? uint(tid) : 0u;
            uint word = w_u32[size_t(safe_tid) * size_t(words) + size_t(idx)];
            float sc = float(w_sc[size_t(safe_tid) * size_t(D >> 6) + size_t(idx >> 3)]);
            size_t dst = size_t(m) * size_t(D) + size_t(idx << 3);
            out[dst + 0u] = \(cuckooMetalComputeScalarName)(lut[(word >> 0u) & 15u] * sc);
            out[dst + 1u] = \(cuckooMetalComputeScalarName)(lut[(word >> 4u) & 15u] * sc);
            out[dst + 2u] = \(cuckooMetalComputeScalarName)(lut[(word >> 8u) & 15u] * sc);
            out[dst + 3u] = \(cuckooMetalComputeScalarName)(lut[(word >> 12u) & 15u] * sc);
            out[dst + 4u] = \(cuckooMetalComputeScalarName)(lut[(word >> 16u) & 15u] * sc);
            out[dst + 5u] = \(cuckooMetalComputeScalarName)(lut[(word >> 20u) & 15u] * sc);
            out[dst + 6u] = \(cuckooMetalComputeScalarName)(lut[(word >> 24u) & 15u] * sc);
            out[dst + 7u] = \(cuckooMetalComputeScalarName)(lut[(word >> 28u) & 15u] * sc);
        """
    )

    // M = 1: 2 simdgroups/TG (8 rows/TG), uint2 (256B = 2 full cache lines/row, 100% warp util on K=2560..9216!)
    private static let kernQ4Gemv1: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_u2_shuf_v3_gemv1_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            half lut_h = half(lut[lane & 15u]);

            uint N = dims[1];
            uint K = dims[2];
            uint row0 = (threadgroup_position_in_grid.x * 2u + sg) * 4u;
            if (row0 >= N) return;

            uint nb = K >> 6;
            uint words2 = K >> 4;
            const device uint2* wb = (const device uint2*)w_u32;
            const device uint2* w0 = wb + size_t(row0) * size_t(words2);
            const device uint2* w1 = (row0 + 1u < N) ? (wb + size_t(row0 + 1u) * size_t(words2)) : w0;
            const device uint2* w2 = (row0 + 2u < N) ? (wb + size_t(row0 + 2u) * size_t(words2)) : w0;
            const device uint2* w3 = (row0 + 3u < N) ? (wb + size_t(row0 + 3u) * size_t(words2)) : w0;
            const device half* s0 = w_sc + size_t(row0) * size_t(nb);
            const device half* s1 = (row0 + 1u < N) ? (w_sc + size_t(row0 + 1u) * size_t(nb)) : s0;
            const device half* s2 = (row0 + 2u < N) ? (w_sc + size_t(row0 + 2u) * size_t(nb)) : s0;
            const device half* s3 = (row0 + 3u < N) ? (w_sc + size_t(row0 + 3u) * size_t(nb)) : s0;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint u = lane; u < words2; u += 32u) {
                uint b = u >> 2;
                const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + (u << 4));
                uint2 v0 = w0[u], v1 = w1[u], v2 = w2[u], v3 = w3[u];
                float sc0 = float(s0[b]), sc1 = float(s1[b]), sc2 = float(s2[b]), sc3 = float(s3[b]);
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h;
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    uint p0 = v0[j], p1 = v1[j], p2 = v2[j], p3 = v3[j];
                    half4 xa = half4(float4(xp4[j * 2]));
                    half4 xb = half4(float4(xp4[j * 2 + 1]));
                    half4 w0a = half4(simd_shuffle(lut_h, ushort((p0 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p0 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p0 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 12u) & 15u)));
                    half4 w0b = half4(simd_shuffle(lut_h, ushort((p0 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 28u) & 15u)));
                    half4 w1a = half4(simd_shuffle(lut_h, ushort((p1 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p1 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p1 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 12u) & 15u)));
                    half4 w1b = half4(simd_shuffle(lut_h, ushort((p1 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 28u) & 15u)));
                    half4 w2a = half4(simd_shuffle(lut_h, ushort((p2 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p2 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p2 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 12u) & 15u)));
                    half4 w2b = half4(simd_shuffle(lut_h, ushort((p2 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 28u) & 15u)));
                    half4 w3a = half4(simd_shuffle(lut_h, ushort((p3 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p3 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p3 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 12u) & 15u)));
                    half4 w3b = half4(simd_shuffle(lut_h, ushort((p3 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 28u) & 15u)));
                    d0 += dot(xa, w0a) + dot(xb, w0b);
                    d1 += dot(xa, w1a) + dot(xb, w1b);
                    d2 += dot(xa, w2a) + dot(xb, w2b);
                    d3 += dot(xa, w3a) + dot(xb, w3b);
                }
                a0 = fma(float(d0), sc0, a0); a1 = fma(float(d1), sc1, a1);
                a2 = fma(float(d2), sc2, a2); a3 = fma(float(d3), sc3, a3);
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0u) {
                out[row0] = \(cuckooMetalComputeScalarName)(a0);
                if (row0 + 1u < N) out[row0 + 1u] = \(cuckooMetalComputeScalarName)(a1);
                if (row0 + 2u < N) out[row0 + 2u] = \(cuckooMetalComputeScalarName)(a2);
                if (row0 + 3u < N) out[row0 + 3u] = \(cuckooMetalComputeScalarName)(a3);
            }
        """
    )

    private static let kernQ4Gemv1Indexed: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_u2_shuf_v3_indexed_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "row_ids", "dims"],
        outputNames: ["out"],
        source: """
            uint lane = thread_index_in_simdgroup;
            uint sg = simdgroup_index_in_threadgroup;
            half lut_h = half(lut[lane & 15u]);

            uint n_sub = dims[1];
            uint K = dims[2];
            uint idx0 = (threadgroup_position_in_grid.x * 2u + sg) * 4u;
            if (idx0 >= n_sub) return;

            uint r0 = row_ids[idx0];
            uint r1 = (idx0 + 1u < n_sub) ? row_ids[idx0 + 1u] : r0;
            uint r2 = (idx0 + 2u < n_sub) ? row_ids[idx0 + 2u] : r0;
            uint r3 = (idx0 + 3u < n_sub) ? row_ids[idx0 + 3u] : r0;

            uint nb = K >> 6;
            uint words2 = K >> 4;
            const device uint2* wb = (const device uint2*)w_u32;
            const device uint2* w0 = wb + size_t(r0) * size_t(words2);
            const device uint2* w1 = wb + size_t(r1) * size_t(words2);
            const device uint2* w2 = wb + size_t(r2) * size_t(words2);
            const device uint2* w3 = wb + size_t(r3) * size_t(words2);
            const device half* s0 = w_sc + size_t(r0) * size_t(nb);
            const device half* s1 = w_sc + size_t(r1) * size_t(nb);
            const device half* s2 = w_sc + size_t(r2) * size_t(nb);
            const device half* s3 = w_sc + size_t(r3) * size_t(nb);

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint u = lane; u < words2; u += 32u) {
                uint b = u >> 2;
                const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + (u << 4));
                uint2 v0 = w0[u], v1 = w1[u], v2 = w2[u], v3 = w3[u];
                float sc0 = float(s0[b]), sc1 = float(s1[b]), sc2 = float(s2[b]), sc3 = float(s3[b]);
                half d0 = 0.0h, d1 = 0.0h, d2 = 0.0h, d3 = 0.0h;
                #pragma unroll
                for (uint j = 0; j < 2; ++j) {
                    uint p0 = v0[j], p1 = v1[j], p2 = v2[j], p3 = v3[j];
                    half4 xa = half4(float4(xp4[j * 2]));
                    half4 xb = half4(float4(xp4[j * 2 + 1]));
                    half4 w0a = half4(simd_shuffle(lut_h, ushort((p0 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p0 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p0 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 12u) & 15u)));
                    half4 w0b = half4(simd_shuffle(lut_h, ushort((p0 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p0 >> 28u) & 15u)));
                    half4 w1a = half4(simd_shuffle(lut_h, ushort((p1 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p1 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p1 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 12u) & 15u)));
                    half4 w1b = half4(simd_shuffle(lut_h, ushort((p1 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p1 >> 28u) & 15u)));
                    half4 w2a = half4(simd_shuffle(lut_h, ushort((p2 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p2 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p2 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 12u) & 15u)));
                    half4 w2b = half4(simd_shuffle(lut_h, ushort((p2 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p2 >> 28u) & 15u)));
                    half4 w3a = half4(simd_shuffle(lut_h, ushort((p3 >>  0u) & 15u)), simd_shuffle(lut_h, ushort((p3 >>  4u) & 15u)), simd_shuffle(lut_h, ushort((p3 >>  8u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 12u) & 15u)));
                    half4 w3b = half4(simd_shuffle(lut_h, ushort((p3 >> 16u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 20u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 24u) & 15u)), simd_shuffle(lut_h, ushort((p3 >> 28u) & 15u)));
                    d0 += dot(xa, w0a) + dot(xb, w0b);
                    d1 += dot(xa, w1a) + dot(xb, w1b);
                    d2 += dot(xa, w2a) + dot(xb, w2b);
                    d3 += dot(xa, w3a) + dot(xb, w3b);
                }
                a0 = fma(float(d0), sc0, a0); a1 = fma(float(d1), sc1, a1);
                a2 = fma(float(d2), sc2, a2); a3 = fma(float(d3), sc3, a3);
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            if (lane == 0u) {
                out[idx0] = \(cuckooMetalComputeScalarName)(a0);
                if (idx0 + 1u < n_sub) out[idx0 + 1u] = \(cuckooMetalComputeScalarName)(a1);
                if (idx0 + 2u < n_sub) out[idx0 + 2u] = \(cuckooMetalComputeScalarName)(a2);
                if (idx0 + 3u < n_sub) out[idx0 + 3u] = \(cuckooMetalComputeScalarName)(a3);
            }
        """
    )

    #if !targetEnvironment(simulator)
    // v3 100%-CACHE-LINE-COALESCED (128B/row!) APPLE MATRIX-ENGINE Q4 GEMM FOR M = 2..8:
    // Tile BM=8, BN=16, BK=256 (BK_pad=264), 4 simdgroups (2x2 in N x K).
    // 8 consecutive threads read 8 x uint4 = 128 BYTES (1 exact full cache line!) per row!
    // ONLY 10 k-iterations for K=2560 (8x fewer barriers than v2!) + vectorized half4 SRAM stores!
    private static let kernQ4GemmSimdM8K256: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_simd_m8_k256_v3_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            threadgroup half tg_X[8 * 264];
            threadgroup half tg_W[16 * 264];
            threadgroup float tg_C[4 * 64];

            uint tid = thread_index_in_threadgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            half lut_h = half(lut[lane & 15u]);

            uint M = dims[0];
            uint N = dims[1];
            uint K = dims[2];
            uint n_base = threadgroup_position_in_grid.x * 16u;
            uint m_base = threadgroup_position_in_grid.y * 8u;
            if (n_base >= N || m_base >= M) return;

            uint words4 = K >> 5;
            uint nb = K >> 6;
            const device uint4* wb4 = (const device uint4*)w_u32;

            // W loader: 16 rows x 8 threads/row = 128 threads; each thread loads 1 uint4 (16B = 32 weights -> 128B/row!)
            uint r_w = tid >> 3;             // 0..15
            uint q_w = tid & 7u;             // 0..7
            uint g_row = n_base + r_w;
            bool valid_r = (g_row < N);

            // X loader: 8 rows x 16 threads/row = 128 threads; each thread loads 16 elements (4 x bfloat4)
            uint r_x = tid >> 4;             // 0..7
            uint q_x = tid & 15u;            // 0..15
            uint g_m = m_base + r_x;
            bool valid_m = (g_m < M);

            uint sg_n = sg & 1u;             // 0..1 (x8 output rows)
            uint sg_k = sg >> 1;             // 0..1 (k=0..127 or k=128..255)
            uint k_sg_off = sg_k * 128u;

            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < K; k0 += 256u) {
                threadgroup half4* dst_x4 = (threadgroup half4*)(tg_X + r_x * 264u + (q_x << 4));
                if (valid_m) {
                    const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + size_t(g_m) * size_t(K) + size_t(k0 + (q_x << 4)));
                    dst_x4[0] = half4(float4(xp4[0]));
                    dst_x4[1] = half4(float4(xp4[1]));
                    dst_x4[2] = half4(float4(xp4[2]));
                    dst_x4[3] = half4(float4(xp4[3]));
                } else {
                    dst_x4[0] = half4(0.0h); dst_x4[1] = half4(0.0h);
                    dst_x4[2] = half4(0.0h); dst_x4[3] = half4(0.0h);
                }

                uint4 v = valid_r ? wb4[size_t(g_row) * size_t(words4) + size_t((k0 >> 5) + q_w)] : uint4(0u);
                half sc = valid_r ? w_sc[size_t(g_row) * size_t(nb) + size_t((k0 >> 6) + (q_w >> 1))] : 0.0h;
                threadgroup half4* dst_w4 = (threadgroup half4*)(tg_W + r_w * 264u + (q_w << 5));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint wd = v[j];
                    dst_w4[j * 2u] = half4(
                        simd_shuffle(lut_h, ushort((wd >>  0u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  4u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  8u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 12u) & 15u))
                    ) * sc;
                    dst_w4[j * 2u + 1u] = half4(
                        simd_shuffle(lut_h, ushort((wd >> 16u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 20u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 24u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 28u) & 15u))
                    ) * sc;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_half8x8 matA, matB;
                    simdgroup_load(matA, tg_X + k_sg_off + kk, 264ul);
                    simdgroup_load(matB, tg_W + (sg_n * 8u) * 264u + k_sg_off + kk, 264ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc, matA, matB, acc);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(acc, tg_C + sg * 64u, 8ul);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_k == 0u) {
                const threadgroup float* c0 = tg_C + sg_n * 64u;
                const threadgroup float* c1 = tg_C + (sg_n + 2u) * 64u;
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint gm = m_base + (idx >> 3);
                    uint gn = n_base + sg_n * 8u + (idx & 7u);
                    if (gm < M && gn < N) {
                        out[size_t(gm) * size_t(N) + size_t(gn)] = \(cuckooMetalComputeScalarName)(c0[idx] + c1[idx]);
                    }
                }
            }
        """,
        header: simdMatrixHeader
    )

    // v3 100%-CACHE-LINE-COALESCED (128B/row!) APPLE MATRIX-ENGINE Q4 GEMM FOR M = 9..16:
    // Tile BM=16, BN=16, BK=256 (BK_pad=264), 4 simdgroups (2x2 in N x K), 2 accumulators/sg (16x8).
    // Verifies up to 16 speculative tokens in ONE 100%-coalesced weight sweep (ONLY 10 k-iters for K=2560)!
    private static let kernQ4GemmSimdM16K256: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_simd_m16_k256_v3_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            threadgroup half tg_X[16 * 264];
            threadgroup half tg_W[16 * 264];
            threadgroup float tg_C[4 * 64];

            uint tid = thread_index_in_threadgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            half lut_h = half(lut[lane & 15u]);

            uint M = dims[0];
            uint N = dims[1];
            uint K = dims[2];
            uint n_base = threadgroup_position_in_grid.x * 16u;
            uint m_base = threadgroup_position_in_grid.y * 16u;
            if (n_base >= N || m_base >= M) return;

            uint words4 = K >> 5;
            uint nb = K >> 6;
            const device uint4* wb4 = (const device uint4*)w_u32;

            // Both X [16 x 256] and W [16 x 256]: 16 rows x 8 threads/row = 128 threads -> 32 elements/thread!
            uint r_t = tid >> 3;             // 0..15
            uint q_t = tid & 7u;             // 0..7
            uint g_row = n_base + r_t;
            bool valid_r = (g_row < N);
            uint g_m = m_base + r_t;
            bool valid_m = (g_m < M);

            uint sg_n = sg & 1u;             // 0..1 (x8 output rows)
            uint sg_k = sg >> 1;             // 0..1 (k=0..127 or k=128..255)
            uint k_sg_off = sg_k * 128u;

            simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < K; k0 += 256u) {
                threadgroup half4* dst_x4 = (threadgroup half4*)(tg_X + r_t * 264u + (q_t << 5));
                if (valid_m) {
                    const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + size_t(g_m) * size_t(K) + size_t(k0 + (q_t << 5)));
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(float4(xp4[j]));
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(0.0h);
                }

                uint4 v = valid_r ? wb4[size_t(g_row) * size_t(words4) + size_t((k0 >> 5) + q_t)] : uint4(0u);
                half sc = valid_r ? w_sc[size_t(g_row) * size_t(nb) + size_t((k0 >> 6) + (q_t >> 1))] : 0.0h;
                threadgroup half4* dst_w4 = (threadgroup half4*)(tg_W + r_t * 264u + (q_t << 5));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint wd = v[j];
                    dst_w4[j * 2u] = half4(
                        simd_shuffle(lut_h, ushort((wd >>  0u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  4u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  8u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 12u) & 15u))
                    ) * sc;
                    dst_w4[j * 2u + 1u] = half4(
                        simd_shuffle(lut_h, ushort((wd >> 16u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 20u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 24u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 28u) & 15u))
                    ) * sc;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, b0;
                    simdgroup_load(a0, tg_X + 0u * 264u + k_sg_off + kk, 264ul);
                    simdgroup_load(a1, tg_X + 8u * 264u + k_sg_off + kk, 264ul);
                    simdgroup_load(b0, tg_W + (sg_n * 8u) * 264u + k_sg_off + kk, 264ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Reduce acc0 (m 0..7) then acc1 (m 8..15) through 1 KB staging buffer
            for (uint sub = 0u; sub < 2u; ++sub) {
                if (sub == 0u) simdgroup_store(acc0, tg_C + sg * 64u, 8ul);
                else simdgroup_store(acc1, tg_C + sg * 64u, 8ul);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_k == 0u) {
                    const threadgroup float* c0 = tg_C + sg_n * 64u;
                    const threadgroup float* c1 = tg_C + (sg_n + 2u) * 64u;
                    for (uint idx = lane; idx < 64u; idx += 32u) {
                        uint gm = m_base + sub * 8u + (idx >> 3);
                        uint gn = n_base + sg_n * 8u + (idx & 7u);
                        if (gm < M && gn < N) {
                            out[size_t(gm) * size_t(N) + size_t(gn)] = \(cuckooMetalComputeScalarName)(c0[idx] + c1[idx]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
        header: simdMatrixHeader
    )

    // v3 COALESCED 64B/row MATRIX-ENGINE Q4 GEMM FOR M = 17..32 (Adaptive 32-token verify!):
    // Tile BM=32, BN=32, BK=128 (BK_pad=136), 4 simdgroups (2x2 -> 16x16 per sg), 4x fewer barriers!
    private static let kernQ4GemmSimdM32K128: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_simd_m32_k128_v3_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            threadgroup half tg_X[32 * 136];
            threadgroup half tg_W[32 * 136];
            threadgroup float tg_C[4 * 64];

            uint tid = thread_index_in_threadgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            half lut_h = half(lut[lane & 15u]);

            uint M = dims[0];
            uint N = dims[1];
            uint K = dims[2];
            uint n_base = threadgroup_position_in_grid.x * 32u;
            uint m_base = threadgroup_position_in_grid.y * 32u;
            if (n_base >= N || m_base >= M) return;

            uint words4 = K >> 5;
            uint nb = K >> 6;
            const device uint4* wb4 = (const device uint4*)w_u32;

            // 32 rows x 4 threads/row = 128 threads -> 1 uint4 (16B = 32 weights -> 64B/row!)
            uint r_t = tid >> 2;             // 0..31
            uint q_t = tid & 3u;             // 0..3
            uint g_row = n_base + r_t;
            bool valid_r = (g_row < N);
            uint g_m = m_base + r_t;
            bool valid_m = (g_m < M);

            uint sg_m = sg >> 1;             // 0..1 (x16)
            uint sg_n = sg & 1u;             // 0..1 (x16)

            simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < K; k0 += 128u) {
                threadgroup half4* dst_x4 = (threadgroup half4*)(tg_X + r_t * 136u + (q_t << 5));
                if (valid_m) {
                    const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + size_t(g_m) * size_t(K) + size_t(k0 + (q_t << 5)));
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(float4(xp4[j]));
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(0.0h);
                }

                uint4 v = valid_r ? wb4[size_t(g_row) * size_t(words4) + size_t((k0 >> 5) + q_t)] : uint4(0u);
                half sc = valid_r ? w_sc[size_t(g_row) * size_t(nb) + size_t((k0 >> 6) + (q_t >> 1))] : 0.0h;
                threadgroup half4* dst_w4 = (threadgroup half4*)(tg_W + r_t * 136u + (q_t << 5));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint wd = v[j];
                    dst_w4[j * 2u] = half4(
                        simd_shuffle(lut_h, ushort((wd >>  0u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  4u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  8u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 12u) & 15u))
                    ) * sc;
                    dst_w4[j * 2u + 1u] = half4(
                        simd_shuffle(lut_h, ushort((wd >> 16u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 20u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 24u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 28u) & 15u))
                    ) * sc;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, tg_X + (sg_m * 16u + 0u) * 136u + kk, 136ul);
                    simdgroup_load(a1, tg_X + (sg_m * 16u + 8u) * 136u + kk, 136ul);
                    simdgroup_load(b0, tg_W + (sg_n * 16u + 0u) * 136u + kk, 136ul, ulong2(0, 0), true);
                    simdgroup_load(b1, tg_W + (sg_n * 16u + 8u) * 136u + kk, 136ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* c_dst = tg_C + sg * 64u;
            for (uint sub = 0u; sub < 4u; ++sub) {
                uint sm = (sub >> 1) * 8u;
                uint sn = (sub & 1u) * 8u;
                if (sub == 0u) simdgroup_store(acc00, c_dst, 8ul);
                else if (sub == 1u) simdgroup_store(acc01, c_dst, 8ul);
                else if (sub == 2u) simdgroup_store(acc10, c_dst, 8ul);
                else simdgroup_store(acc11, c_dst, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint gm = m_base + sg_m * 16u + sm + (idx >> 3);
                    uint gn = n_base + sg_n * 16u + sn + (idx & 7u);
                    if (gm < M && gn < N) {
                        out[size_t(gm) * size_t(N) + size_t(gn)] = \(cuckooMetalComputeScalarName)(c_dst[idx]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
        header: simdMatrixHeader
    )

    // v3 HIGH-INTENSITY PREFILL MATRIX-ENGINE Q4 GEMM FOR M >= 33 (2x FEWER WEIGHT READS ON M=128!):
    // Tile BM=64, BN=32, BK=64 (BK_pad=72), 4 simdgroups (2x2 -> 32x16 per sg = 64 mma ops per barrier!).
    private static let kernQ4GemmSimdM64K64: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_simd_m64_k64_v3_k",
        inputNames: ["x", "w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            threadgroup half tg_X[64 * 72];
            threadgroup half tg_W[32 * 72];
            threadgroup float tg_C[4 * 64];

            uint tid = thread_index_in_threadgroup;
            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            half lut_h = half(lut[lane & 15u]);

            uint M = dims[0];
            uint N = dims[1];
            uint K = dims[2];
            uint n_base = threadgroup_position_in_grid.x * 32u;
            uint m_base = threadgroup_position_in_grid.y * 64u;
            if (n_base >= N || m_base >= M) return;

            uint words2 = K >> 4;
            uint nb = K >> 6;
            const device uint2* wb2 = (const device uint2*)w_u32;

            // X [64 x 64]: 64 rows x 2 threads/row = 128 threads -> 32 elements (8 x bfloat4) per thread!
            uint r_x = tid >> 1;             // 0..63
            uint q_x = tid & 1u;             // 0..1
            uint g_m = m_base + r_x;
            bool valid_m = (g_m < M);

            // W [32 x 64]: 32 rows x 4 threads/row = 128 threads -> 1 uint2 (8B = 16 weights -> 32B/row!)
            uint r_w = tid >> 2;             // 0..31
            uint q_w = tid & 3u;             // 0..3
            uint g_row = n_base + r_w;
            bool valid_r = (g_row < N);

            uint sg_m = sg >> 1;             // 0..1 (x32)
            uint sg_n = sg & 1u;             // 0..1 (x16)

            simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < K; k0 += 64u) {
                threadgroup half4* dst_x4 = (threadgroup half4*)(tg_X + r_x * 72u + (q_x << 5));
                if (valid_m) {
                    const device \(computeVec4Name)* xp4 = (const device \(computeVec4Name)*)(x + size_t(g_m) * size_t(K) + size_t(k0 + (q_x << 5)));
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(float4(xp4[j]));
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dst_x4[j] = half4(0.0h);
                }

                uint2 v = valid_r ? wb2[size_t(g_row) * size_t(words2) + size_t((k0 >> 4) + q_w)] : uint2(0u);
                half sc = valid_r ? w_sc[size_t(g_row) * size_t(nb) + size_t(k0 >> 6)] : 0.0h;
                threadgroup half4* dst_w4 = (threadgroup half4*)(tg_W + r_w * 72u + (q_w << 4));
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint wd = v[j];
                    dst_w4[j * 2u] = half4(
                        simd_shuffle(lut_h, ushort((wd >>  0u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  4u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >>  8u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 12u) & 15u))
                    ) * sc;
                    dst_w4[j * 2u + 1u] = half4(
                        simd_shuffle(lut_h, ushort((wd >> 16u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 20u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 24u) & 15u)),
                        simd_shuffle(lut_h, ushort((wd >> 28u) & 15u))
                    ) * sc;
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
                    simdgroup_load(a0, tg_X + (sg_m * 32u +  0u) * 72u + kk, 72ul);
                    simdgroup_load(a1, tg_X + (sg_m * 32u +  8u) * 72u + kk, 72ul);
                    simdgroup_load(a2, tg_X + (sg_m * 32u + 16u) * 72u + kk, 72ul);
                    simdgroup_load(a3, tg_X + (sg_m * 32u + 24u) * 72u + kk, 72ul);
                    simdgroup_load(b0, tg_W + (sg_n * 16u +  0u) * 72u + kk, 72ul, ulong2(0, 0), true);
                    simdgroup_load(b1, tg_W + (sg_n * 16u +  8u) * 72u + kk, 72ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(c00, a0, b0, c00);
                    simdgroup_multiply_accumulate(c01, a0, b1, c01);
                    simdgroup_multiply_accumulate(c10, a1, b0, c10);
                    simdgroup_multiply_accumulate(c11, a1, b1, c11);
                    simdgroup_multiply_accumulate(c20, a2, b0, c20);
                    simdgroup_multiply_accumulate(c21, a2, b1, c21);
                    simdgroup_multiply_accumulate(c30, a3, b0, c30);
                    simdgroup_multiply_accumulate(c31, a3, b1, c31);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup float* c_dst = tg_C + sg * 64u;
            for (uint sub = 0u; sub < 8u; ++sub) {
                uint sm = (sub >> 1) * 8u;
                uint sn = (sub & 1u) * 8u;
                if (sub == 0u) simdgroup_store(c00, c_dst, 8ul);
                else if (sub == 1u) simdgroup_store(c01, c_dst, 8ul);
                else if (sub == 2u) simdgroup_store(c10, c_dst, 8ul);
                else if (sub == 3u) simdgroup_store(c11, c_dst, 8ul);
                else if (sub == 4u) simdgroup_store(c20, c_dst, 8ul);
                else if (sub == 5u) simdgroup_store(c21, c_dst, 8ul);
                else if (sub == 6u) simdgroup_store(c30, c_dst, 8ul);
                else simdgroup_store(c31, c_dst, 8ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = lane; idx < 64u; idx += 32u) {
                    uint gm = m_base + sg_m * 32u + sm + (idx >> 3);
                    uint gn = n_base + sg_n * 16u + sn + (idx & 7u);
                    if (gm < M && gn < N) {
                        out[size_t(gm) * size_t(N) + size_t(gn)] = \(cuckooMetalComputeScalarName)(c_dst[idx]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
        header: simdMatrixHeader
    )
    #else
    private static let kernQ4DequantSim: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_q4_dequant_sim_k",
        inputNames: ["w_u32", "w_sc", "lut", "dims"],
        outputNames: ["out"],
        source: """
            uint N = dims[0];
            uint K = dims[1];
            uint words = K >> 3;
            uint idx = thread_position_in_grid.x;
            uint row = thread_position_in_grid.y;
            if (idx >= words || row >= N) return;

            uint wd = w_u32[size_t(row) * size_t(words) + size_t(idx)];
            float sc = float(w_sc[size_t(row) * size_t(K >> 6) + size_t(idx >> 3)]);
            size_t dst = size_t(row) * size_t(K) + size_t(idx << 3);
            out[dst + 0u] = float(lut[(wd >>  0u) & 15u] * sc);
            out[dst + 1u] = float(lut[(wd >>  4u) & 15u] * sc);
            out[dst + 2u] = float(lut[(wd >>  8u) & 15u] * sc);
            out[dst + 3u] = float(lut[(wd >> 12u) & 15u] * sc);
            out[dst + 4u] = float(lut[(wd >> 16u) & 15u] * sc);
            out[dst + 5u] = float(lut[(wd >> 20u) & 15u] * sc);
            out[dst + 6u] = float(lut[(wd >> 24u) & 15u] * sc);
            out[dst + 7u] = float(lut[(wd >> 28u) & 15u] * sc);
        """
    )
    #endif

    // MARK: - Fused GQA-Shared `head_dim = 256` Split-K FlashAttention (Eliminates MLX 82MB Fallback & 32x L2 Thrash!)

    // Single-pass GQA FlashAttn256 (used for Prefill S>=32 or short L<256):
    // 4 simdgroups = 4 GQA heads x 4 query tokens = 16 queries share ONE 100%-coalesced DRAM load of K & V!
    // Reads directly from pre-allocated slab keysBuf/valuesBuf (0 copies!) with inline causal check (0 CPU mask!).
    private static let kernGqaFlashAttn256Single: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_gqa_flash256_single_v3_k",
        inputNames: ["q", "k_slab", "v_slab", "dims"],
        outputNames: ["out"],
        source: """
            threadgroup half tg_K[4 * 256];
            threadgroup half tg_V[4 * 256];

            uint S = dims[0];
            uint total_kv = dims[1];
            uint kv_cap = dims[2];
            uint prev_off = dims[3];

            uint sg = simdgroup_index_in_threadgroup; // 0..3 = GQA head offset
            uint lane = thread_index_in_simdgroup;    // 0..31 = 8 dims each (256 total)
            uint q_blk = threadgroup_position_in_grid.y;
            uint h_kv = threadgroup_position_in_grid.z;
            uint q_base = q_blk * 4u;
            if (q_base >= S || h_kv >= 4u) return;

            uint hq = h_kv * 4u + sg;
            uint d_off = lane * 8u;
            uint max_kv = min(total_kv, prev_off + min(S, q_base + 4u));

            // Pre-load 4 query vectors scaled by 1/sqrt(256) = 0.0625f
            half4 q_lo[4], q_hi[4];
            float4 acc_lo[4], acc_hi[4];
            float m_i[4], l_i[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint qs = q_base + r;
                if (qs < S) {
                    const device \(computeVec4Name)* qp4 = (const device \(computeVec4Name)*)(q + (size_t(hq) * size_t(S) + size_t(qs)) * 256ul + size_t(d_off));
                    q_lo[r] = half4(float4(qp4[0]) * 0.0625f);
                    q_hi[r] = half4(float4(qp4[1]) * 0.0625f);
                } else {
                    q_lo[r] = half4(0.0h);
                    q_hi[r] = half4(0.0h);
                }
                acc_lo[r] = float4(0.0f);
                acc_hi[r] = float4(0.0f);
                m_i[r] = -1e30f;
                l_i[r] = 0.0f;
            }

            size_t kv_head_base = size_t(h_kv) * size_t(kv_cap) * 256ul;
            for (uint t0 = 0u; t0 < max_kv; t0 += 4u) {
                uint n_kv = min(4u, max_kv - t0);
                // 4 simdgroups cooperatively load 4 KV tokens (each simdgroup loads 1 full 256-dim token = 4 cache lines!)
                if (sg < n_kv) {
                    size_t kv_off = kv_head_base + size_t(t0 + sg) * 256ul + size_t(d_off);
                    const device \(computeVec4Name)* kp4 = (const device \(computeVec4Name)*)(k_slab + kv_off);
                    const device \(computeVec4Name)* vp4 = (const device \(computeVec4Name)*)(v_slab + kv_off);
                    threadgroup half4* dk4 = (threadgroup half4*)(tg_K + sg * 256u + d_off);
                    threadgroup half4* dv4 = (threadgroup half4*)(tg_V + sg * 256u + d_off);
                    dk4[0] = half4(float4(kp4[0]));
                    dk4[1] = half4(float4(kp4[1]));
                    dv4[0] = half4(float4(vp4[0]));
                    dv4[1] = half4(float4(vp4[1]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0u; j < n_kv; ++j) {
                    uint t = t0 + j;
                    const threadgroup half4* tk4 = (const threadgroup half4*)(tg_K + j * 256u + d_off);
                    const threadgroup half4* tv4 = (const threadgroup half4*)(tg_V + j * 256u + d_off);
                    float4 k_lo = float4(tk4[0]);
                    float4 k_hi = float4(tk4[1]);
                    float4 v_lo = float4(tv4[0]);
                    float4 v_hi = float4(tv4[1]);

                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        uint qs = q_base + r;
                        if (qs < S && t <= prev_off + qs) {
                            float score = simd_sum(dot(float4(q_lo[r]), k_lo) + dot(float4(q_hi[r]), k_hi));
                            float m_new = max(m_i[r], score);
                            float alpha = exp(m_i[r] - m_new);
                            float p = exp(score - m_new);
                            l_i[r] = fma(l_i[r], alpha, p);
                            acc_lo[r] = fma(acc_lo[r], float4(alpha), v_lo * p);
                            acc_hi[r] = fma(acc_hi[r], float4(alpha), v_hi * p);
                            m_i[r] = m_new;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint qs = q_base + r;
                if (qs < S) {
                    float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    float4 o0 = acc_lo[r] * inv_l;
                    float4 o1 = acc_hi[r] * inv_l;
                    size_t dst = (size_t(hq) * size_t(S) + size_t(qs)) * 256ul + size_t(d_off);
                    out[dst + 0u] = \(cuckooMetalComputeScalarName)(o0.x);
                    out[dst + 1u] = \(cuckooMetalComputeScalarName)(o0.y);
                    out[dst + 2u] = \(cuckooMetalComputeScalarName)(o0.z);
                    out[dst + 3u] = \(cuckooMetalComputeScalarName)(o0.w);
                    out[dst + 4u] = \(cuckooMetalComputeScalarName)(o1.x);
                    out[dst + 5u] = \(cuckooMetalComputeScalarName)(o1.y);
                    out[dst + 6u] = \(cuckooMetalComputeScalarName)(o1.z);
                    out[dst + 7u] = \(cuckooMetalComputeScalarName)(o1.w);
                }
            }
        """
    )

    // Split-K Pass 1 GQA FlashAttn256 (used for Decode S=1..32, L>=256):
    // Splits KV across n_splits to saturate all 6 A17 Pro cores while reading KV only 1x-4x instead of 32x!
    private static let kernGqaFlashAttn256SplitP1: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_gqa_flash256_split_p1_v3_k",
        inputNames: ["q", "k_slab", "v_slab", "dims"],
        outputNames: ["p_out", "p_m", "p_l"],
        source: """
            threadgroup half tg_K[4 * 256];
            threadgroup half tg_V[4 * 256];

            uint S = dims[0];
            uint total_kv = dims[1];
            uint kv_cap = dims[2];
            uint prev_off = dims[3];
            uint n_splits = dims[4];

            uint sg = simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            uint split_idx = threadgroup_position_in_grid.x;
            uint q_blk = threadgroup_position_in_grid.y;
            uint h_kv = threadgroup_position_in_grid.z;
            uint q_base = q_blk * 4u;
            if (split_idx >= n_splits || q_base >= S || h_kv >= 4u) return;

            uint hq = h_kv * 4u + sg;
            uint d_off = lane * 8u;
            uint max_kv = min(total_kv, prev_off + min(S, q_base + 4u));
            uint chunk = (max_kv + n_splits - 1u) / n_splits;
            uint t_lo = split_idx * chunk;
            uint t_hi = min(max_kv, t_lo + chunk);

            half4 q_lo[4], q_hi[4];
            float4 acc_lo[4], acc_hi[4];
            float m_i[4], l_i[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint qs = q_base + r;
                if (qs < S && t_lo < t_hi) {
                    const device \(computeVec4Name)* qp4 = (const device \(computeVec4Name)*)(q + (size_t(hq) * size_t(S) + size_t(qs)) * 256ul + size_t(d_off));
                    q_lo[r] = half4(float4(qp4[0]) * 0.0625f);
                    q_hi[r] = half4(float4(qp4[1]) * 0.0625f);
                } else {
                    q_lo[r] = half4(0.0h);
                    q_hi[r] = half4(0.0h);
                }
                acc_lo[r] = float4(0.0f);
                acc_hi[r] = float4(0.0f);
                m_i[r] = -1e30f;
                l_i[r] = 0.0f;
            }

            size_t kv_head_base = size_t(h_kv) * size_t(kv_cap) * 256ul;
            for (uint t0 = t_lo; t0 < t_hi; t0 += 4u) {
                uint n_kv = min(4u, t_hi - t0);
                if (sg < n_kv) {
                    size_t kv_off = kv_head_base + size_t(t0 + sg) * 256ul + size_t(d_off);
                    const device \(computeVec4Name)* kp4 = (const device \(computeVec4Name)*)(k_slab + kv_off);
                    const device \(computeVec4Name)* vp4 = (const device \(computeVec4Name)*)(v_slab + kv_off);
                    threadgroup half4* dk4 = (threadgroup half4*)(tg_K + sg * 256u + d_off);
                    threadgroup half4* dv4 = (threadgroup half4*)(tg_V + sg * 256u + d_off);
                    dk4[0] = half4(float4(kp4[0]));
                    dk4[1] = half4(float4(kp4[1]));
                    dv4[0] = half4(float4(vp4[0]));
                    dv4[1] = half4(float4(vp4[1]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint j = 0u; j < n_kv; ++j) {
                    uint t = t0 + j;
                    const threadgroup half4* tk4 = (const threadgroup half4*)(tg_K + j * 256u + d_off);
                    const threadgroup half4* tv4 = (const threadgroup half4*)(tg_V + j * 256u + d_off);
                    float4 k_lo = float4(tk4[0]);
                    float4 k_hi = float4(tk4[1]);
                    float4 v_lo = float4(tv4[0]);
                    float4 v_hi = float4(tv4[1]);

                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        uint qs = q_base + r;
                        if (qs < S && t <= prev_off + qs) {
                            float score = simd_sum(dot(float4(q_lo[r]), k_lo) + dot(float4(q_hi[r]), k_hi));
                            float m_new = max(m_i[r], score);
                            float alpha = exp(m_i[r] - m_new);
                            float p = exp(score - m_new);
                            l_i[r] = fma(l_i[r], alpha, p);
                            acc_lo[r] = fma(acc_lo[r], float4(alpha), v_lo * p);
                            acc_hi[r] = fma(acc_hi[r], float4(alpha), v_hi * p);
                            m_i[r] = m_new;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Store normalized partial outputs + (m_i, l_i) in layout [hq, qs, split_idx, 256]
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint qs = q_base + r;
                if (qs < S) {
                    size_t meta_idx = (size_t(hq) * size_t(S) + size_t(qs)) * size_t(n_splits) + size_t(split_idx);
                    if (lane == 0u) {
                        p_m[meta_idx] = m_i[r];
                        p_l[meta_idx] = l_i[r];
                    }
                    float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    float4 o0 = acc_lo[r] * inv_l;
                    float4 o1 = acc_hi[r] * inv_l;
                    device float4* dst4 = (device float4*)(p_out + meta_idx * 256ul + size_t(d_off));
                    dst4[0] = o0;
                    dst4[1] = o1;
                }
            }
        """
    )

    // Split-K Pass 2 exact log-sum-exp reduction (< 0.15 ms total across all 8 layers!)
    private static let kernGqaFlashAttn256SplitP2: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_gqa_flash256_split_p2_v3_k",
        inputNames: ["p_out", "p_m", "p_l", "dims"],
        outputNames: ["out"],
        source: """
            uint S = dims[0];
            uint n_splits = dims[1];
            uint lane = thread_index_in_simdgroup;
            uint qs = threadgroup_position_in_grid.x;
            uint hq = threadgroup_position_in_grid.y;
            if (qs >= S || hq >= 16u) return;

            size_t base_meta = (size_t(hq) * size_t(S) + size_t(qs)) * size_t(n_splits);
            float m_max = -1e30f;
            for (uint s = 0u; s < n_splits; ++s) {
                if (p_l[base_meta + s] > 0.0f) {
                    m_max = max(m_max, p_m[base_meta + s]);
                }
            }

            float l_tot = 0.0f;
            float4 o0 = float4(0.0f);
            float4 o1 = float4(0.0f);
            uint d_off = lane * 8u;
            for (uint s = 0u; s < n_splits; ++s) {
                float ls = p_l[base_meta + s];
                if (ls > 0.0f) {
                    float w = ls * exp(p_m[base_meta + s] - m_max);
                    l_tot += w;
                    const device float4* src4 = (const device float4*)(p_out + (base_meta + s) * 256ul + size_t(d_off));
                    o0 = fma(src4[0], float4(w), o0);
                    o1 = fma(src4[1], float4(w), o1);
                }
            }
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;
            size_t dst = (size_t(hq) * size_t(S) + size_t(qs)) * 256ul + size_t(d_off);
            out[dst + 0u] = \(cuckooMetalComputeScalarName)(o0.x);
            out[dst + 1u] = \(cuckooMetalComputeScalarName)(o0.y);
            out[dst + 2u] = \(cuckooMetalComputeScalarName)(o0.z);
            out[dst + 3u] = \(cuckooMetalComputeScalarName)(o0.w);
            out[dst + 4u] = \(cuckooMetalComputeScalarName)(o1.x);
            out[dst + 5u] = \(cuckooMetalComputeScalarName)(o1.y);
            out[dst + 6u] = \(cuckooMetalComputeScalarName)(o1.z);
            out[dst + 7u] = \(cuckooMetalComputeScalarName)(o1.w);
        """
    )

    // MARK: - Fused Zero-Copy DeltaNet & SwiGLU+FWHT64 Kernels

    private static let kernDeltaNetPreOp: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_dn_pre_fused_v2_k",
        inputNames: ["conv_st", "qkvz", "cw", "ab_in", "neg_exp_a", "dt_bias", "dims"],
        outputNames: ["new_conv", "q_out", "k_out", "v_out", "g_out", "beta_out"],
        source: """
            uint S = dims[0];
            uint h = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            uint s = threadgroup_position_in_grid.y;
            uint lane = thread_index_in_simdgroup;
            if (h >= 64u || s >= S) return;

            uint c_base = h * 128u + lane * 4u;
            float vals[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                uint c = c_base + i;
                float t0 = (s < 3u) ? float(conv_st[size_t(s) * 8192ul + c]) : float(qkvz[size_t(s - 3u) * 12288ul + c]);
                float t1 = (s < 2u) ? float(conv_st[size_t(s + 1u) * 8192ul + c]) : float(qkvz[size_t(s - 2u) * 12288ul + c]);
                float t2 = (s < 1u) ? float(conv_st[size_t(s + 2u) * 8192ul + c]) : float(qkvz[size_t(s - 1u) * 12288ul + c]);
                float t3 = float(qkvz[size_t(s) * 12288ul + c]);
                if (s == S - 1u) {
                    new_conv[0ul * 8192ul + c] = \(cuckooMetalComputeScalarName)(t1);
                    new_conv[1ul * 8192ul + c] = \(cuckooMetalComputeScalarName)(t2);
                    new_conv[2ul * 8192ul + c] = \(cuckooMetalComputeScalarName)(t3);
                }
                size_t woff = size_t(c) * 4ul;
                float raw = fma(t0, float(cw[woff + 0u]),
                            fma(t1, float(cw[woff + 1u]),
                            fma(t2, float(cw[woff + 2u]), t3 * float(cw[woff + 3u]))));
                float rbf = float(\(cuckooMetalComputeScalarName)(raw));
                vals[i] = float(\(cuckooMetalComputeScalarName)(rbf / (1.0f + exp(-rbf))));
            }
            if (h < 16u) {
                float ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
                float inv = rsqrt(simd_sum(ss) * (1.0f / 128.0f) + 1e-6f) * (1.0f / 128.0f);
                size_t qoff = (size_t(s) * 16ul + size_t(h)) * 128ul + size_t(lane * 4u);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) q_out[qoff + i] = \(cuckooMetalComputeScalarName)(vals[i] * inv);
            } else if (h < 32u) {
                float ss = vals[0] * vals[0] + vals[1] * vals[1] + vals[2] * vals[2] + vals[3] * vals[3];
                float inv = rsqrt(simd_sum(ss) * (1.0f / 128.0f) + 1e-6f) * 0.0883883476f;
                size_t koff = (size_t(s) * 16ul + size_t(h - 16u)) * 128ul + size_t(lane * 4u);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) k_out[koff + i] = \(cuckooMetalComputeScalarName)(vals[i] * inv);
            } else {
                uint hv = h - 32u;
                size_t voff = (size_t(s) * 32ul + size_t(hv)) * 128ul + size_t(lane * 4u);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) v_out[voff + i] = \(cuckooMetalComputeScalarName)(vals[i]);
                if (lane == 0u) {
                    size_t gidx = size_t(s) * 32ul + size_t(hv);
                    size_t ab_base = size_t(s) * 64ul;
                    float av = float(ab_in[ab_base + size_t(hv)]) + dt_bias[hv];
                    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
                    g_out[gidx] = exp(neg_exp_a[hv] * sp);
                    float bv = float(ab_in[ab_base + 32ul + size_t(hv)]);
                    beta_out[gidx] = \(cuckooMetalComputeScalarName)(1.0f / (1.0f + exp(-bv)));
                }
            }
        """
    )

    private static let kernRmsNormSiluGate: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_rmsnorm_silu_gate_v2_k",
        inputNames: ["x", "qkvz", "w", "dims"],
        outputNames: ["out"],
        source: """
            uint S = dims[0];
            uint h = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            uint s = threadgroup_position_in_grid.y;
            uint lane = thread_index_in_simdgroup;
            if (h >= 32u || s >= S) return;

            size_t xbase = (size_t(s) * 32ul + size_t(h)) * 128ul + size_t(lane * 4u);
            size_t zbase = size_t(s) * 12288ul + 8192ul + size_t(h) * 128ul + size_t(lane * 4u);
            float4 xv = float4(*(const device \(computeVec4Name)*)(x + xbase));
            float4 zv = float4(*(const device \(computeVec4Name)*)(qkvz + zbase));
            float4 wv = float4(*(const device \(computeVec4Name)*)(w + lane * 4u));
            float inv = rsqrt(simd_sum(dot(xv, xv)) * (1.0f / 128.0f) + 1e-6f);
            float4 gz = zv / (float4(1.0f) + exp(-zv));
            float4 y = (xv * inv) * wv * gz;
            out[xbase + 0u] = \(cuckooMetalComputeScalarName)(y.x);
            out[xbase + 1u] = \(cuckooMetalComputeScalarName)(y.y);
            out[xbase + 2u] = \(cuckooMetalComputeScalarName)(y.z);
            out[xbase + 3u] = \(cuckooMetalComputeScalarName)(y.w);
        """
    )

    private static let kernSwiGLUFWHT64Fused: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_swiglu_fwht64_fused_v2_k",
        inputNames: ["gu", "dims"],
        outputNames: ["out"],
        source: """
            uint n_toks = dims[0];
            uint bpt = dims[1];
            uint blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            uint lane = thread_index_in_simdgroup;
            if (blk >= n_toks * bpt) return;

            uint s = blk / bpt;
            uint b = blk - s * bpt;
            uint inter = bpt << 6;
            size_t g_base = size_t(s) * size_t(inter << 1) + size_t(b << 6);
            size_t u_base = g_base + size_t(inter);
            size_t o_base = size_t(blk) * 64ul;

            float g0 = float(gu[g_base + lane]);
            float g1 = float(gu[g_base + lane + 32u]);
            float a = (g0 / (1.0f + exp(-g0))) * float(gu[u_base + lane]);
            float bval = (g1 / (1.0f + exp(-g1))) * float(gu[u_base + lane + 32u]);

            for (uint stride = 1u; stride < 32u; stride <<= 1) {
                float oa = simd_shuffle_xor(a, ushort(stride));
                float ob = simd_shuffle_xor(bval, ushort(stride));
                bool hi = ((lane & stride) != 0u);
                a = hi ? (oa - a) : (a + oa);
                bval = hi ? (ob - bval) : (bval + ob);
            }
            out[o_base + lane]       = \(cuckooMetalComputeScalarName)((a + bval) * 0.125f);
            out[o_base + lane + 32u] = \(cuckooMetalComputeScalarName)((a - bval) * 0.125f);
        """
    )

    private static let kernGatedDeltaInferFP32: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_gd_infer_fp32_f4_k",
        inputNames: ["q", "k", "v", "g", "beta", "state_in", "t_arr"],
        outputNames: ["y", "state_out"],
        source: """
            uint T = t_arr[0];
            uint lane = thread_index_in_simdgroup;
            uint dv_idx = thread_position_in_grid.y;
            uint n = thread_position_in_grid.z;
            uint b_idx = n / 32u;
            uint hv_idx = n % 32u;
            uint hk_idx = hv_idx >> 1;
            if (dv_idx >= 128u) return;

            const device float4* i_st4 = (const device float4*)(state_in + (n * 128u + dv_idx) * 128u);
            device float4* o_st4 = (device float4*)(state_out + (n * 128u + dv_idx) * 128u);
            float4 st = i_st4[lane];

            for (uint t = 0; t < T; ++t) {
                const device \(computeVec4Name)* qt4 = (const device \(computeVec4Name)*)(q + ((b_idx * T + t) * 16u + hk_idx) * 128u);
                const device \(computeVec4Name)* kt4 = (const device \(computeVec4Name)*)(k + ((b_idx * T + t) * 16u + hk_idx) * 128u);
                float gt = g[(b_idx * T + t) * 32u + hv_idx];
                float bt = float(beta[(b_idx * T + t) * 32u + hv_idx]);
                float vt = float(v[((b_idx * T + t) * 32u + hv_idx) * 128u + dv_idx]);

                float4 kv = float4(kt4[lane]);
                float4 qv = float4(qt4[lane]);
                st *= gt;
                float kv_m = simd_sum(dot(st, kv));
                float delta = (vt - kv_m) * bt;
                st = fma(kv, float4(delta), st);
                float out_v = simd_sum(dot(st, qv));
                if (lane == 0u) {
                    y[((b_idx * T + t) * 32u + hv_idx) * 128u + dv_idx] = \(cuckooMetalComputeScalarName)(out_v);
                }
            }
            o_st4[lane] = st;
        """
    )

    private static let kernGatedDeltaStateOnlyFP32: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "cuckoo4b_gd_replay_fp32_f4_k",
        inputNames: ["k", "v", "g", "beta", "state_in", "t_arr"],
        outputNames: ["state_out"],
        source: """
            uint T = t_arr[0];
            uint lane = thread_index_in_simdgroup;
            uint dv_idx = thread_position_in_grid.y;
            uint n = thread_position_in_grid.z;
            uint b_idx = n / 32u;
            uint hv_idx = n % 32u;
            uint hk_idx = hv_idx >> 1;
            if (dv_idx >= 128u) return;

            const device float4* i_st4 = (const device float4*)(state_in + (n * 128u + dv_idx) * 128u);
            device float4* o_st4 = (device float4*)(state_out + (n * 128u + dv_idx) * 128u);
            float4 st = i_st4[lane];

            for (uint t = 0; t < T; ++t) {
                const device \(computeVec4Name)* kt4 = (const device \(computeVec4Name)*)(k + ((b_idx * T + t) * 16u + hk_idx) * 128u);
                float gt = g[(b_idx * T + t) * 32u + hv_idx];
                float bt = float(beta[(b_idx * T + t) * 32u + hv_idx]);
                float vt = float(v[((b_idx * T + t) * 32u + hv_idx) * 128u + dv_idx]);

                float4 kv = float4(kt4[lane]);
                st *= gt;
                float kv_m = simd_sum(dot(st, kv));
                float delta = (vt - kv_m) * bt;
                st = fma(kv, float4(delta), st);
            }
            o_st4[lane] = st;
        """
    )

    // MARK: - Init: Stream-Load `SPH4CPU` v4 Directly into Fused Coalesced Planar Metal Buffers

    public convenience init(directoryURL: URL) throws {
        let fm = FileManager.default
        let items = (try? fm.contentsOfDirectory(at: directoryURL, includingPropertiesForKeys: nil)) ?? []
        let sph = items.first { $0.pathExtension == "sph" } ?? directoryURL.appendingPathComponent("qwen35-4b-cuckoo-v2-s63.sph")
        let tok = directoryURL.appendingPathComponent("tokenizer.json")
        guard fm.fileExists(atPath: sph.path), fm.fileExists(atPath: tok.path) else {
            throw CuckooMetalError.missingFiles("Expected .sph and tokenizer.json in \(directoryURL.lastPathComponent)")
        }
        try self.init(sphURL: sph, tokenizerURL: tok)
    }

    public init(sphURL: URL, tokenizerURL: URL) throws {
        let t0 = CFAbsoluteTimeGetCurrent()
        let sphFile = sphURL
        self.sphURL = sphFile
        let tokURL = tokenizerURL
        self.tokenizer = try CuckooBPETokenizer(tokenizerJSONURL: tokURL)

        let fh = try FileHandle(forReadingFrom: sphFile)
        defer { try? fh.close() }

        guard let hdrPrefix = try fh.read(upToCount: 16), hdrPrefix.count == 16 else {
            throw CuckooMetalError.invalidHeader("Truncated 16-byte .sph header")
        }
        let magic = String(bytes: hdrPrefix.prefix(7), encoding: .ascii) ?? ""
        let ver = hdrPrefix.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian }
        let hlen = hdrPrefix.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self).littleEndian }
        guard magic == "SPH4CPU" && ver == 4 && hlen > 16 else {
            throw CuckooMetalError.invalidHeader("Expected SPH4CPU v4, got \(magic) v\(ver)")
        }

        guard let jsonData = try fh.read(upToCount: Int(hlen)), jsonData.count == Int(hlen),
              let meta = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
              let arch = meta["arch"] as? [String: Any],
              let lutRaw = meta["lut16"] as? [Double], lutRaw.count == 16,
              let rawTensors = meta["tensors"] as? [[String: Any]] else {
            throw CuckooMetalError.invalidHeader("Malformed JSON metadata in .sph")
        }

        let payloadOff = UInt64(((16 + Int(hlen) + 63) / 64) * 64)

        let nLayers = (arch["n_layers"] as? Int) ?? 32
        let dModel = (arch["hidden_size"] as? Int) ?? 2560
        let fDim = (arch["intermediate_size"] as? Int) ?? 9216
        let nH = (arch["n_heads"] as? Int) ?? 16
        let nKV = (arch["n_kv_heads"] as? Int) ?? 4
        let hd = (arch["head_dim"] as? Int) ?? 256
        let rotD = (arch["rotary_dim"] as? Int) ?? 64
        let ropeB = Float((arch["rope_base"] as? Double) ?? 10_000_000.0)
        let epsV = Float((arch["rms_eps"] as? Double) ?? 1e-6)
        let vocab = (arch["vocab_size"] as? Int) ?? 248320
        let fullInterval = (arch["full_attn_interval"] as? Int) ?? 4
        let wDownFWHT = (arch["w_down_fwht64"] as? Bool) ?? true
        let hasMtpFlag = (arch["has_mtp"] as? Bool) ?? false

        self.numLayers = nLayers
        self.hiddenSize = dModel
        self.intermediateSize = fDim
        self.nHeads = nH
        self.nKVHeads = nKV
        self.headDim = hd
        self.rotaryDim = rotD
        self.ropeBase = ropeB
        self.rmsEps = epsV
        self.vocabSize = vocab
        self.wDownFWHT64 = wDownFWHT

        var tMeta: [String: SphTensorMeta] = [:]
        tMeta.reserveCapacity(rawTensors.count)
        for item in rawTensors {
            guard let name = item["name"] as? String,
                  let dtype = item["dtype"] as? String,
                  let shape = item["shape"] as? [Int],
                  let offVal = item["offset"] as? NSNumber,
                  let nbVal = item["nbytes"] as? NSNumber else { continue }
            let r = shape.first ?? 1
            let c = (shape.count >= 2) ? shape[1] : 1
            tMeta[name] = SphTensorMeta(name: name, dtype: dtype, rows: r, cols: c, offset: offVal.uint64Value, nbytes: nbVal.intValue)
        }

        #if os(iOS)
        Memory.cacheLimit = 16 * 1024 * 1024
        #else
        Memory.cacheLimit = 128 * 1024 * 1024
        #endif

        var totalBytes = 0
        func readPlanarQ4(_ name: String) throws -> PlanarQMat {
            guard let m = tMeta[name], m.dtype == "q4_lut16_g64" else {
                throw CuckooMetalError.unsupportedTensor("Expected q4_lut16_g64 for \(name)")
            }
            let nb = m.cols / 64
            let rowStride = nb * 34
            totalBytes += m.nbytes

            if m.rows > 16384 {
                let stripeRows = 16384
                var wordChunks: [MLXArray] = []
                var scaleChunks: [MLXArray] = []
                var r0 = 0
                while r0 < m.rows {
                    let rCount = min(stripeRows, m.rows - r0)
                    let chunkBytes = rCount * rowStride
                    let chunkOff = payloadOff + m.offset + UInt64(r0) * UInt64(rowStride)
                    let (cw, cs) = try autoreleasepool { () -> (MLXArray, MLXArray) in
                        try fh.seek(toOffset: chunkOff)
                        guard let raw = try fh.read(upToCount: chunkBytes), raw.count == chunkBytes else {
                            throw CuckooMetalError.corruptedPayload("Short read on \(name)@\(r0)")
                        }
                        let rawArr = MLXArray(raw, [rCount, rowStride], dtype: .uint8)
                        let dims = MLXArray([UInt32(rCount), UInt32(nb)], [2])
                        let outs = Self.kernSplitQ4(
                            [rawArr, dims],
                            grid: (nb, rCount, 1),
                            threadGroup: (min(nb, 64), 1, 1),
                            outputShapes: [[rCount, nb * 8], [rCount, nb]],
                            outputDTypes: [.uint32, .float16]
                        )
                        eval(outs[0], outs[1])
                        return (outs[0], outs[1])
                    }
                    wordChunks.append(cw)
                    scaleChunks.append(cs)
                    Memory.clearCache()
                    r0 += rCount
                }
                let allW = concatenated(wordChunks, axis: 0)
                let allS = concatenated(scaleChunks, axis: 0)
                eval(allW, allS)
                wordChunks.removeAll()
                scaleChunks.removeAll()
                Memory.clearCache()
                return PlanarQMat(words: allW, scales: allS, rows: m.rows, cols: m.cols)
            }

            return try autoreleasepool {
                try fh.seek(toOffset: payloadOff + m.offset)
                guard let raw = try fh.read(upToCount: m.nbytes), raw.count == m.nbytes else {
                    throw CuckooMetalError.corruptedPayload("Short read on \(name)")
                }
                let rawArr = MLXArray(raw, [m.rows, rowStride], dtype: .uint8)
                let dims = MLXArray([UInt32(m.rows), UInt32(nb)], [2])
                let outs = Self.kernSplitQ4(
                    [rawArr, dims],
                    grid: (nb, m.rows, 1),
                    threadGroup: (min(nb, 64), 1, 1),
                    outputShapes: [[m.rows, nb * 8], [m.rows, nb]],
                    outputDTypes: [.uint32, .float16]
                )
                eval(outs[0], outs[1])
                return PlanarQMat(words: outs[0], scales: outs[1], rows: m.rows, cols: m.cols)
            }
        }

        func readFusedQ4(_ names: [String]) throws -> PlanarQMat {
            return try autoreleasepool {
                var ws: [MLXArray] = []
                var ss: [MLXArray] = []
                var sumRows = 0
                var cols = 0
                for nm in names {
                    let p = try readPlanarQ4(nm)
                    ws.append(p.words)
                    ss.append(p.scales)
                    sumRows += p.rows
                    cols = p.cols
                }
                let catW = concatenated(ws, axis: 0)
                let catS = concatenated(ss, axis: 0)
                eval(catW, catS)
                return PlanarQMat(words: catW, scales: catS, rows: sumRows, cols: cols)
            }
        }

        func readMLXQ8(_ name: String) throws -> MLXQ8Mat {
            guard let m = tMeta[name], m.dtype == "q8_0_g64" else {
                throw CuckooMetalError.unsupportedTensor("Expected q8_0_g64 for \(name)")
            }
            return try autoreleasepool {
                try fh.seek(toOffset: payloadOff + m.offset)
                guard let raw = try fh.read(upToCount: m.nbytes), raw.count == m.nbytes else {
                    throw CuckooMetalError.corruptedPayload("Short read on \(name)")
                }
                totalBytes += m.nbytes
                let nb = m.cols / 64
                let rawArr = MLXArray(raw, [m.rows, nb * 66], dtype: .uint8)
                let dims = MLXArray([UInt32(m.rows), UInt32(nb)], [2])
                let outs = Self.kernSplitQ8ToMLX(
                    [rawArr, dims],
                    grid: (nb, m.rows, 1),
                    threadGroup: (min(nb, 64), 1, 1),
                    outputShapes: [[m.rows, nb * 16], [m.rows, nb], [m.rows, nb]],
                    outputDTypes: [.uint32, cuckooComputeDType, cuckooComputeDType]
                )
                eval(outs[0], outs[1], outs[2])
                return MLXQ8Mat(words: outs[0], scales: outs[1], biases: outs[2], rows: m.rows, cols: m.cols)
            }
        }

        func readDense(_ name: String) throws -> MLXArray {
            guard let m = tMeta[name] else {
                throw CuckooMetalError.unsupportedTensor("Missing tensor \(name)")
            }
            return try autoreleasepool {
                try fh.seek(toOffset: payloadOff + m.offset)
                guard let raw = try fh.read(upToCount: m.nbytes), raw.count == m.nbytes else {
                    throw CuckooMetalError.corruptedPayload("Short read on \(name)")
                }
                totalBytes += m.nbytes
                let shape = (m.cols > 1) ? [m.rows, m.cols] : [m.rows]
                if m.dtype == "f16" {
                    let arr = MLXArray(raw, shape, dtype: .float16).asType(cuckooComputeDType)
                    eval(arr)
                    return arr
                } else {
                    let arr = MLXArray(raw, shape, dtype: .float32)
                    eval(arr)
                    return arr
                }
            }
        }

        self.lut16F32 = MLXArray(lutRaw.map { Float($0) }, [16])
        self.onesD = MLXArray.ones([dModel], dtype: cuckooComputeDType)
        eval(lut16F32, onesD)

        self.embedTokensQ4 = try readPlanarQ4("embed_tokens")
        Memory.clearCache()
        let fp = try readDense("final_proj")
        self.finalProjT = contiguous(fp.transposed())
        eval(self.finalProjT)

        var builtLayers: [Cuckoo4BMetalLayer] = []
        builtLayers.reserveCapacity(nLayers)
        for l in 0..<nLayers {
            let isFull = ((l + 1) % fullInterval == 0)
            var lw = Cuckoo4BMetalLayer(isFull: isFull)
            if isFull {
                lw.wqkvFull = try readFusedQ4(["L\(l).wq", "L\(l).wk", "L\(l).wv"])
                lw.wo = try readMLXQ8("L\(l).wo")
                lw.qNorm = (try readDense("L\(l).q_norm")).asType(cuckooComputeDType)
                lw.kNorm = (try readDense("L\(l).k_norm")).asType(cuckooComputeDType)
                eval(lw.qNorm!, lw.kNorm!)
            } else {
                lw.wqkvz = try readFusedQ4(["L\(l).wqkv", "L\(l).wz"])
                let waT = (try readDense("L\(l).wa")).transposed()
                let wbT = (try readDense("L\(l).wb")).transposed()
                lw.wabT = contiguous(concatenated([waT, wbT], axis: 1))
                lw.wout = try readMLXQ8("L\(l).wout")
                let cw = contiguous((try readDense("L\(l).conv_w")).asType(cuckooComputeDType).reshaped([8192, 4]))
                lw.convW = cw
                lw.negExpAF32 = contiguous((try readDense("L\(l).neg_exp_A")).reshaped([32]))
                lw.dtBiasF32 = contiguous((try readDense("L\(l).dt_bias")).reshaped([32]))
                lw.laNorm = contiguous((try readDense("L\(l).la_norm")).asType(cuckooComputeDType).reshaped([128]))
                eval(lw.wabT!, lw.convW!, lw.negExpAF32!, lw.dtBiasF32!, lw.laNorm!)
            }
            lw.wGateUp = try readFusedQ4(["L\(l).w_gate", "L\(l).w_up"])
            lw.wDown = try readPlanarQ4("L\(l).w_down")
            builtLayers.append(lw)
            #if os(iOS)
            Memory.clearCache()
            #else
            if (l & 3) == 3 { Memory.clearCache() }
            #endif
        }
        self.layers = builtLayers

        if hasMtpFlag && tMeta["mtp.fc"] != nil {
            let mFC = try readPlanarQ4("mtp.fc")
            var mLayer = Cuckoo4BMetalLayer(isFull: true)
            let mWq = try readPlanarQ4("mtp.wq")
            let mWk = try readPlanarQ4("mtp.wk")
            let mWv = try readPlanarQ4("mtp.wv")
            let fW = concatenated([mWq.words, mWk.words, mWv.words], axis: 0)
            let fS = concatenated([mWq.scales, mWk.scales, mWv.scales], axis: 0)
            let kvW = concatenated([mWk.words, mWv.words], axis: 0)
            let kvS = concatenated([mWk.scales, mWv.scales], axis: 0)
            eval(fW, fS, kvW, kvS)
            mLayer.wqkvFull = PlanarQMat(words: fW, scales: fS, rows: mWq.rows + mWk.rows + mWv.rows, cols: mWq.cols)
            let mWkvOnly = PlanarQMat(words: kvW, scales: kvS, rows: mWk.rows + mWv.rows, cols: mWk.cols)
            mLayer.wo = try readMLXQ8("mtp.wo")
            mLayer.qNorm = (try readDense("mtp.q_norm")).asType(cuckooComputeDType)
            mLayer.kNorm = (try readDense("mtp.k_norm")).asType(cuckooComputeDType)
            mLayer.wGateUp = try readFusedQ4(["mtp.w_gate", "mtp.w_up"])
            mLayer.wDown = try readPlanarQ4("mtp.w_down")
            let npT = contiguous((try readDense("mtp.norm_proj")).transposed())
            eval(mLayer.qNorm!, mLayer.kNorm!, npT)
            self.mtp = Cuckoo4BMetalMTP(fc: mFC, wkvOnly: mWkvOnly, layer: mLayer, normProjT: npT)
            self.hasMTP = true
            self.mtpBaseVocabIDs = Self.buildFastMTPBaseVocab(tokenizerJSONURL: tokURL, vocabSize: vocab)
        } else {
            self.mtp = nil
            self.hasMTP = false
            self.mtpBaseVocabIDs = []
        }

        self.residentWeightsBytes = totalBytes
        Memory.clearCache()
        #if os(iOS)
        Memory.cacheLimit = 128 * 1024 * 1024
        #else
        Memory.cacheLimit = 256 * 1024 * 1024
        #endif
        self.loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
    }

    // MARK: - Low-Level Coalesced & FlashAttn256 Operators

    private static func buildFastMTPBaseVocab(tokenizerJSONURL: URL, vocabSize: Int) -> [Int] {
        // Language-neutral core vocabulary: first 16,384 highest-frequency BPE tokens + special tokens.
        // Active prompt tokens are unioned dynamically per request so MTP covers any language/code domain.
        var kept = Set<Int>()
        kept.reserveCapacity(17_000)
        for id in 0..<min(16_384, vocabSize) { kept.insert(id) }
        for id in max(0, vocabSize - 320)..<vocabSize { kept.insert(id) }
        return kept.sorted()
    }

    private func cachedDims3(_ a: Int, _ b: Int, _ c: Int) -> MLXArray {
        let key = (UInt64(a) << 42) | (UInt64(b) << 21) | UInt64(c)
        if let hit = dims3Cache[key] { return hit }
        let arr = MLXArray([UInt32(a), UInt32(b), UInt32(c)], [3])
        eval(arr)
        dims3Cache[key] = arr
        return arr
    }

    @inline(__always)
    private func cachedDims2(_ a: Int, _ b: Int) -> MLXArray {
        let key = (UInt64(a) << 32) | UInt64(b)
        if let hit = dims2Cache[key] { return hit }
        let arr = MLXArray([UInt32(a), UInt32(b)], [2])
        eval(arr)
        dims2Cache[key] = arr
        return arr
    }

    @inline(__always)
    private func cachedDims1(_ a: Int) -> MLXArray {
        if let hit = dims1Cache[a] { return hit }
        let arr = MLXArray([UInt32(a)], [1])
        eval(arr)
        dims1Cache[a] = arr
        return arr
    }

    private func embedTokensGPU(_ tokenIDs: [Int]) -> MLXArray {
        let M = tokenIDs.count
        let idsArr = MLXArray(tokenIDs.map { Int32($0) }, [M])
        let dims = cachedDims3(M, hiddenSize, vocabSize)
        let words = hiddenSize / 8
        return Self.kernQ4EmbedLookup(
            [idsArr, embedTokensQ4.words, embedTokensQ4.scales, lut16F32, dims],
            grid: (words, M, 1),
            threadGroup: (min(words, 64), 1, 1),
            outputShapes: [[1, M, hiddenSize]],
            outputDTypes: [cuckooComputeDType]
        )[0]
    }

    private func q4Linear(_ x: MLXArray, _ w: PlanarQMat) -> MLXArray {
        let origShape = x.shape
        let K = origShape.last!
        let M = x.size / K
        let N = w.rows
        let x2D = contiguous(((x.dtype == cuckooComputeDType) ? x : x.asType(cuckooComputeDType)).reshaped([M, K]))
        let y2D: MLXArray

        if M == 1 {
            let dims = cachedDims3(1, N, K)
            y2D = Self.kernQ4Gemv1(
                [x2D, w.words, w.scales, lut16F32, dims],
                grid: (((N + 7) / 8) * 64, 1, 1),
                threadGroup: (64, 1, 1),
                outputShapes: [[1, N]],
                outputDTypes: [cuckooComputeDType]
            )[0]
        } else {
            #if !targetEnvironment(simulator)
            let dims = cachedDims3(M, N, K)
            if M <= 8 && (K & 255) == 0 {
                // 100% 128B cache-line coalesced M=2..8 (10 k-iters for K=2560!)
                y2D = Self.kernQ4GemmSimdM8K256(
                    [x2D, w.words, w.scales, lut16F32, dims],
                    grid: (((N + 15) / 16) * 128, (M + 7) / 8, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[M, N]],
                    outputDTypes: [cuckooComputeDType]
                )[0]
            } else if M <= 16 && (K & 255) == 0 {
                // 100% 128B cache-line coalesced M=9..16 (16-token verify in 1 pass!)
                y2D = Self.kernQ4GemmSimdM16K256(
                    [x2D, w.words, w.scales, lut16F32, dims],
                    grid: (((N + 15) / 16) * 128, (M + 15) / 16, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[M, N]],
                    outputDTypes: [cuckooComputeDType]
                )[0]
            } else if M <= 32 && (K & 127) == 0 {
                // Coalesced 64B/row M=17..32 (32-token adaptive verify in 1 pass!)
                y2D = Self.kernQ4GemmSimdM32K128(
                    [x2D, w.words, w.scales, lut16F32, dims],
                    grid: (((N + 31) / 32) * 128, (M + 31) / 32, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[M, N]],
                    outputDTypes: [cuckooComputeDType]
                )[0]
            } else {
                // High-intensity BM=64 prefill (2x fewer weight sweeps on M=128!)
                y2D = Self.kernQ4GemmSimdM64K64(
                    [x2D, w.words, w.scales, lut16F32, dims],
                    grid: (((N + 31) / 32) * 128, (M + 63) / 64, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[M, N]],
                    outputDTypes: [cuckooComputeDType]
                )[0]
            }
            #else
            let dims = cachedDims2(N, K)
            let words = K / 8
            let wDense = Self.kernQ4DequantSim(
                [w.words, w.scales, lut16F32, dims],
                grid: (words, N, 1),
                threadGroup: (min(words, 64), 1, 1),
                outputShapes: [[N, K]],
                outputDTypes: [.float32]
            )[0]
            y2D = matmul(x2D, wDense.transposed())
            #endif
        }

        var outShape = Array(origShape.dropLast())
        outShape.append(N)
        return y2D.reshaped(outShape)
    }

    private func q4LinearIndexedM1(_ x: MLXArray, _ w: PlanarQMat, rowIDs: MLXArray, nSub: Int) -> MLXArray {
        let K = w.cols
        let x2D = contiguous(((x.dtype == cuckooComputeDType) ? x : x.asType(cuckooComputeDType)).reshaped([1, K]))
        let dims = cachedDims3(1, nSub, K)
        return Self.kernQ4Gemv1Indexed(
            [x2D, w.words, w.scales, lut16F32, rowIDs, dims],
            grid: (((nSub + 7) / 8) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[nSub]],
            outputDTypes: [cuckooComputeDType]
        )[0]
    }

    @inline(__always)
    private func q8Linear(_ x: MLXArray, _ w: MLXQ8Mat) -> MLXArray {
        let xIn = (x.dtype == cuckooComputeDType) ? x : x.asType(cuckooComputeDType)
        return MLX.quantizedMM(
            xIn,
            w.words,
            scales: w.scales,
            biases: w.biases,
            transpose: true,
            groupSize: 64,
            bits: 8
        )
    }

    // Fused GQA-Shared `head_dim = 256` FlashAttention directly over pre-allocated KV slab buffers!
    private func gqaFlashAttn256(
        queries: MLXArray,
        kSlab: MLXArray,
        vSlab: MLXArray,
        S: Int,
        totalKV: Int,
        kvCap: Int,
        prevOffset: Int
    ) -> MLXArray {
        let qContig = contiguous(queries) // [1, 16, S, 256]
        let qBlocks = (S + 3) / 4
        // Choose Split-K factor so total threadgroups >= 64..128 (saturating all 6 A17 Pro cores!)
        let nSplits: Int
        if totalKV < 256 || qBlocks >= 16 {
            nSplits = 1
        } else if qBlocks >= 4 {
            nSplits = min(16, max(1, totalKV / 128))
        } else {
            nSplits = min(32, max(1, totalKV / 64))
        }

        if nSplits <= 1 {
            let dims = MLXArray([UInt32(S), UInt32(totalKV), UInt32(kvCap), UInt32(prevOffset)], [4])
            return Self.kernGqaFlashAttn256Single(
                [qContig, kSlab, vSlab, dims],
                grid: (128, qBlocks, 4),
                threadGroup: (128, 1, 1),
                outputShapes: [[1, nHeads, S, headDim]],
                outputDTypes: [cuckooComputeDType]
            )[0]
        } else {
            let dims1 = MLXArray([UInt32(S), UInt32(totalKV), UInt32(kvCap), UInt32(prevOffset), UInt32(nSplits)], [5])
            let pOuts = Self.kernGqaFlashAttn256SplitP1(
                [qContig, kSlab, vSlab, dims1],
                grid: (nSplits * 128, qBlocks, 4),
                threadGroup: (128, 1, 1),
                outputShapes: [[nHeads, S, nSplits, headDim], [nHeads, S, nSplits], [nHeads, S, nSplits]],
                outputDTypes: [.float32, .float32, .float32]
            )
            let dims2 = cachedDims2(S, nSplits)
            return Self.kernGqaFlashAttn256SplitP2(
                [pOuts[0], pOuts[1], pOuts[2], dims2],
                grid: (S * 32, nHeads, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[1, nHeads, S, headDim]],
                outputDTypes: [cuckooComputeDType]
            )[0]
        }
    }

    // MARK: - 32-Layer Backbone Forward

    private func forwardLayer(
        _ lIdx: Int,
        _ hIn: MLXArray,
        cache: Cuckoo4BMetalLayerCache,
        recordSpecReplay: Bool = false
    ) -> MLXArray {
        let L = layers[lIdx]
        let h = (hIn.dtype == cuckooComputeDType) ? hIn : hIn.asType(cuckooComputeDType)
        let xNorm = MLXFast.rmsNorm(h, weight: onesD, eps: rmsEps)
        let B = xNorm.dim(0)
        let S = xNorm.dim(1)
        let r: MLXArray

        if !L.isFull {
            let qkvz = q4Linear(xNorm, L.wqkvz!)
            let ab = matmul(xNorm, L.wabT!)

            let convState = cache.convState ?? MLXArray.zeros([B, 3, 8192], dtype: cuckooComputeDType)
            if recordSpecReplay {
                cache.snapConvState = convState
                cache.snapMixedQKV = qkvz[0..., 0..., 0..<8192]
            }
            let sArr = cachedDims1(S)
            let preOuts = Self.kernDeltaNetPreOp(
                [convState, qkvz, L.convW!, ab, L.negExpAF32!, L.dtBiasF32!, sArr],
                grid: (16 * 128, S, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[1, 3, 8192], [1, S, 16, 128], [1, S, 16, 128], [1, S, 32, 128], [1, S, 32], [1, S, 32]],
                outputDTypes: [cuckooComputeDType, cuckooComputeDType, cuckooComputeDType, cuckooComputeDType, .float32, cuckooComputeDType]
            )
            cache.convState = preOuts[0]
            let q = preOuts[1]
            let k = preOuts[2]
            let v = preOuts[3]
            let gF32 = preOuts[4]
            let beta = preOuts[5]

            let ssmIn = cache.ssmState ?? MLXArray.zeros([B, 32, 128, 128], dtype: .float32)
            if recordSpecReplay {
                cache.snapSSMState = ssmIn
                cache.snapK = k
                cache.snapV = v
                cache.snapG = gF32
                cache.snapBeta = beta
            }
            let gdOuts = Self.kernGatedDeltaInferFP32(
                [q, k, v, gF32, beta, ssmIn, sArr],
                grid: (32, 128, B * 32),
                threadGroup: (32, 4, 1),
                outputShapes: [[B, S, 32, 128], [B, 32, 128, 128]],
                outputDTypes: [cuckooComputeDType, .float32]
            )
            let outGD = gdOuts[0]
            cache.ssmState = gdOuts[1]

            let gnormed = Self.kernRmsNormSiluGate(
                [outGD, qkvz, L.laNorm!, sArr],
                grid: (8 * 128, S, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[B, S, 4096]],
                outputDTypes: [cuckooComputeDType]
            )[0]
            r = q8Linear(gnormed, L.wout!)
        } else {
            let qDim = nHeads * 2 * headDim
            let kvDim = nKVHeads * headDim
            let qkv = q4Linear(xNorm, L.wqkvFull!)
            let qg = qkv[0..., 0..., 0..<qDim].reshaped([B, S, nHeads, 2 * headDim])
            let queries0 = qg[0..., 0..., 0..., 0..<headDim]
            let gate = qg[0..., 0..., 0..., headDim..<(2 * headDim)].reshaped([B, S, nHeads * headDim])
            let keys0 = qkv[0..., 0..., qDim..<(qDim + kvDim)].reshaped([B, S, nKVHeads, headDim])
            let values = qkv[0..., 0..., (qDim + kvDim)..<(qDim + 2 * kvDim)].reshaped([B, S, nKVHeads, headDim]).transposed(0, 2, 1, 3)

            var queries = MLXFast.rmsNorm(queries0, weight: L.qNorm!, eps: rmsEps).transposed(0, 2, 1, 3)
            var keys = MLXFast.rmsNorm(keys0, weight: L.kNorm!, eps: rmsEps).transposed(0, 2, 1, 3)

            let prevOffset = cache.offset
            if recordSpecReplay {
                cache.snapOffset = prevOffset
            }
            queries = MLXFast.RoPE(queries, dimensions: rotaryDim, traditional: false, base: ropeBase, scale: 1.0, offset: prevOffset)
            keys = MLXFast.RoPE(keys, dimensions: rotaryDim, traditional: false, base: ropeBase, scale: 1.0, offset: prevOffset)

            let (kSlab, vSlab, totalKV, kvCap) = cache.appendKVSlab(newK: keys, newV: values)
            let ao = gqaFlashAttn256(
                queries: queries,
                kSlab: kSlab,
                vSlab: vSlab,
                S: S,
                totalKV: totalKV,
                kvCap: kvCap,
                prevOffset: prevOffset
            )
            let aoFlat = ao.transposed(0, 2, 1, 3).reshaped([B, S, nHeads * headDim])
            r = q8Linear(aoFlat * sigmoid(gate), L.wo!)
        }

        let hMid = h + r
        let hPost = MLXFast.rmsNorm(hMid, weight: onesD, eps: rmsEps)
        let gu = q4Linear(hPost, L.wGateUp)
        let guIn: MLXArray
        if wDownFWHT64 {
            let nToks = B * S
            let bpt = intermediateSize / 64
            let nBlocks = nToks * bpt
            guIn = Self.kernSwiGLUFWHT64Fused(
                [gu, cachedDims2(nToks, bpt)],
                grid: (((nBlocks + 3) / 4) * 128, 1, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[B, S, intermediateSize]],
                outputDTypes: [cuckooComputeDType]
            )[0]
        } else {
            guIn = silu(gu[0..., 0..., 0..<intermediateSize]) * gu[0..., 0..., intermediateSize..<(2 * intermediateSize)]
        }
        let mlpOut = q4Linear(guIn, L.wDown)
        return hMid + mlpOut
    }

    private func computeLogits(_ h: MLXArray) -> MLXArray {
        let xFin = MLXFast.rmsNorm(h, weight: onesD, eps: rmsEps)
        let fin = matmul(xFin, finalProjT)
        return q4Linear(fin, embedTokensQ4)
    }

    // MARK: - Native 1-Layer GPU MTP Drafter

    private func mtpPrimeKVOnly(nextTokIDs: [Int], prevH: MLXArray, mtpCache: Cuckoo4BMetalLayerCache) {
        guard let m = mtp, !nextTokIDs.isEmpty else { return }
        let M = nextTokIDs.count
        let kvDim = nKVHeads * headDim
        let emb = embedTokensGPU(nextTokIDs)
        let fcIn = concatenated([
            MLXFast.rmsNorm(emb, weight: onesD, eps: rmsEps),
            MLXFast.rmsNorm(prevH, weight: onesD, eps: rmsEps)
        ], axis: -1)
        let u = q4Linear(fcIn, m.fc)
        let x = MLXFast.rmsNorm(u, weight: onesD, eps: rmsEps)
        let kv = q4Linear(x, m.wkvOnly)
        let keys0 = kv[0..., 0..., 0..<kvDim].reshaped([1, M, nKVHeads, headDim])
        let values = kv[0..., 0..., kvDim..<(2 * kvDim)].reshaped([1, M, nKVHeads, headDim]).transposed(0, 2, 1, 3)
        var keys = MLXFast.rmsNorm(keys0, weight: m.layer.kNorm!, eps: rmsEps).transposed(0, 2, 1, 3)
        keys = MLXFast.RoPE(keys, dimensions: rotaryDim, traditional: false, base: ropeBase, scale: 1.0, offset: mtpCache.offset)
        _ = mtpCache.appendKVSlab(newK: keys, newV: values)
    }

    private func mtpCommitAndDraft(
        commitToks: [Int],
        commitH: MLXArray,
        kDraft: Int,
        mtpCache: Cuckoo4BMetalLayerCache,
        activeVocabHost: [Int],
        activeVocabGPU: MLXArray,
        stopIDs: Set<Int>
    ) -> [Int] {
        guard let m = mtp, !commitToks.isEmpty, kDraft > 0 else { return [] }
        let nCommit = commitToks.count
        if nCommit > 1 {
            mtpPrimeKVOnly(nextTokIDs: Array(commitToks.prefix(nCommit - 1)), prevH: commitH[0..., 0..<(nCommit - 1), 0...], mtpCache: mtpCache)
        }

        let baseMtpOffset = mtpCache.offset
        var uCur = commitH[0..., (nCommit - 1)..<nCommit, 0...]
        var tokCur = commitToks[nCommit - 1]
        var drafts: [Int] = []
        drafts.reserveCapacity(kDraft)
        let nSub = activeVocabHost.count
        let qDim = nHeads * 2 * headDim
        let kvDim = nKVHeads * headDim
        let bpt = intermediateSize / 64

        for _ in 0..<kDraft {
            let emb = embedTokensGPU([tokCur])
            let fcIn = concatenated([
                MLXFast.rmsNorm(emb, weight: onesD, eps: rmsEps),
                MLXFast.rmsNorm(uCur, weight: onesD, eps: rmsEps)
            ], axis: -1)
            let u0 = q4Linear(fcIn, m.fc)
            let x = MLXFast.rmsNorm(u0, weight: onesD, eps: rmsEps)

            let qkv = q4Linear(x, m.layer.wqkvFull!)
            let qg = qkv[0..., 0..., 0..<qDim].reshaped([1, 1, nHeads, 2 * headDim])
            let q0 = qg[0..., 0..., 0..., 0..<headDim]
            let gate = qg[0..., 0..., 0..., headDim..<(2 * headDim)].reshaped([1, 1, nHeads * headDim])
            let k0 = qkv[0..., 0..., qDim..<(qDim + kvDim)].reshaped([1, 1, nKVHeads, headDim])
            let v0 = qkv[0..., 0..., (qDim + kvDim)..<(qDim + 2 * kvDim)].reshaped([1, 1, nKVHeads, headDim]).transposed(0, 2, 1, 3)

            var q = MLXFast.rmsNorm(q0, weight: m.layer.qNorm!, eps: rmsEps).transposed(0, 2, 1, 3)
            var k = MLXFast.rmsNorm(k0, weight: m.layer.kNorm!, eps: rmsEps).transposed(0, 2, 1, 3)
            let pos = mtpCache.offset
            q = MLXFast.RoPE(q, dimensions: rotaryDim, traditional: false, base: ropeBase, scale: 1.0, offset: pos)
            k = MLXFast.RoPE(k, dimensions: rotaryDim, traditional: false, base: ropeBase, scale: 1.0, offset: pos)
            let (kSlab, vSlab, totalKV, kvCap) = mtpCache.appendKVSlab(newK: k, newV: v0)

            let ao = gqaFlashAttn256(
                queries: q,
                kSlab: kSlab,
                vSlab: vSlab,
                S: 1,
                totalKV: totalKV,
                kvCap: kvCap,
                prevOffset: pos
            )
            let aoFlat = ao.transposed(0, 2, 1, 3).reshaped([1, 1, nHeads * headDim])
            let hMid = u0 + q8Linear(aoFlat * sigmoid(gate), m.layer.wo!)
            let hPost = MLXFast.rmsNorm(hMid, weight: onesD, eps: rmsEps)
            let gu = q4Linear(hPost, m.layer.wGateUp)
            let guIn: MLXArray
            if wDownFWHT64 {
                guIn = Self.kernSwiGLUFWHT64Fused(
                    [gu, cachedDims2(1, bpt)],
                    grid: (((bpt + 3) / 4) * 128, 1, 1),
                    threadGroup: (128, 1, 1),
                    outputShapes: [[1, 1, intermediateSize]],
                    outputDTypes: [cuckooComputeDType]
                )[0]
            } else {
                guIn = silu(gu[0..., 0..., 0..<intermediateSize]) * gu[0..., 0..., intermediateSize..<(2 * intermediateSize)]
            }
            uCur = hMid + q4Linear(guIn, m.layer.wDown)

            let xFin = MLXFast.rmsNorm(uCur, weight: onesD, eps: rmsEps)
            let fin = matmul(xFin, m.normProjT)
            let predTok: Int
            if nSub > 0 {
                let subLogits = q4LinearIndexedM1(fin, embedTokensQ4, rowIDs: activeVocabGPU, nSub: nSub)
                let subIdxArr = argMax(subLogits)
                eval(subIdxArr, uCur, mtpCache.keysBuf!, mtpCache.valuesBuf!)
                predTok = activeVocabHost[subIdxArr.item(Int.self)]
            } else {
                let logits = q4Linear(fin, embedTokensQ4).reshaped([vocabSize])
                let nextTokArr = argMax(logits)
                eval(nextTokArr, uCur, mtpCache.keysBuf!, mtpCache.valuesBuf!)
                predTok = nextTokArr.item(Int.self)
            }
            if stopIDs.contains(predTok) { break }
            drafts.append(predTok)
            tokCur = predTok
        }

        mtpCache.offset = baseMtpOffset + 1
        return drafts
    }

    private func rollbackCachesAfterSpecLazy(caches: [Cuckoo4BMetalLayerCache], keepCount: Int) {
        let tArr = cachedDims1(keepCount)
        for c in caches {
            if !c.isFull {
                guard let prevConv = c.snapConvState,
                      let prevQKV = c.snapMixedQKV,
                      let prevSSM = c.snapSSMState,
                      let sk = c.snapK,
                      let sv = c.snapV,
                      let sg = c.snapG,
                      let sb = c.snapBeta else { continue }
                let convCat = concatenated([prevConv, prevQKV[0..., 0..<keepCount, 0...]], axis: 1)
                let newConv = contiguous(convCat[0..., keepCount..<(keepCount + 3), 0...])
                let newSSM = Self.kernGatedDeltaStateOnlyFP32(
                    [
                        contiguous(sk[0..., 0..<keepCount, 0..., 0...]),
                        contiguous(sv[0..., 0..<keepCount, 0..., 0...]),
                        contiguous(sg[0..., 0..<keepCount, 0...]),
                        contiguous(sb[0..., 0..<keepCount, 0...]),
                        prevSSM,
                        tArr
                    ],
                    grid: (32, 128, 32),
                    threadGroup: (32, 4, 1),
                    outputShapes: [[1, 32, 128, 128]],
                    outputDTypes: [.float32]
                )[0]
                c.convState = newConv
                c.ssmState = newSSM
            } else {
                c.offset = c.snapOffset + keepCount
            }
            c.clearSpecSnapshots()
        }
    }

    private static func collectCacheArrays(_ caches: [Cuckoo4BMetalLayerCache], lo: Int, hi: Int) -> [MLXArray] {
        var arrs: [MLXArray] = []
        arrs.reserveCapacity((hi - lo) * 2)
        for c in caches[lo..<min(hi, caches.count)] {
            if !c.isFull {
                if let cs = c.convState { arrs.append(cs) }
                if let ss = c.ssmState { arrs.append(ss) }
            } else {
                if let k = c.keysBuf { arrs.append(k) }
                if let v = c.valuesBuf { arrs.append(v) }
            }
        }
        return arrs
    }

    // MARK: - Aligned Cursor + Multi-Tier Prompt-Lookup Index (Up to 31 Draft Tokens, Skip-Punctuation & Auto-Cap!)

    private struct PromptLookupIndex4B {
        let tokens: [Int]
        var trigramPos: [UInt64: [Int]] = [:]
        var bigramPos: [UInt64: [Int]] = [:]
        var normBigramPos: [UInt64: [Int]] = [:]
        var tokToNorm: [Int: Int] = [:]
        var strToNorm: [String: Int] = [:]
        var tokTextCache: [Int: String] = [:]
        var cursor: Int = 0
        var cursorLocked: Bool = false
        let tokenizer: CuckooBPETokenizer

        init(tokens: [Int], tokenizer: CuckooBPETokenizer) {
            self.tokens = tokens
            self.tokenizer = tokenizer
            if tokens.count >= 3 {
                bigramPos.reserveCapacity(tokens.count)
                normBigramPos.reserveCapacity(tokens.count)
                var normSeq = [Int](repeating: 0, count: tokens.count)
                for i in 0..<tokens.count {
                    let tid = tokens[i]
                    if let cid = tokToNorm[tid] {
                        normSeq[i] = cid
                    } else {
                        let dec = tokenizer.decode([tid], skipSpecialTokens: true)
                        tokTextCache[tid] = dec
                        let s = dec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                        if let existing = strToNorm[s] {
                            tokToNorm[tid] = existing
                            normSeq[i] = existing
                        } else {
                            let nid = strToNorm.count + 1
                            strToNorm[s] = nid
                            tokToNorm[tid] = nid
                            normSeq[i] = nid
                        }
                    }
                }
                for i in 0..<(tokens.count - 2) {
                    let k2 = Self.pack2(tokens[i], tokens[i + 1])
                    bigramPos[k2, default: []].append(i + 2)
                    let nk2 = Self.pack2(normSeq[i], normSeq[i + 1])
                    normBigramPos[nk2, default: []].append(i + 2)
                }
            }
            if tokens.count >= 4 {
                trigramPos.reserveCapacity(tokens.count)
                for i in 0..<(tokens.count - 3) {
                    let key = Self.pack3(tokens[i], tokens[i + 1], tokens[i + 2])
                    trigramPos[key, default: []].append(i + 3)
                }
            }
        }

        @inline(__always)
        private static func pack3(_ a: Int, _ b: Int, _ c: Int) -> UInt64 {
            ((UInt64(a & 0x1FFFFF)) << 42) | ((UInt64(b & 0x1FFFFF)) << 21) | UInt64(c & 0x1FFFFF)
        }

        @inline(__always)
        private static func pack2(_ a: Int, _ b: Int) -> UInt64 {
            (UInt64(UInt32(bitPattern: Int32(truncatingIfNeeded: a))) << 32) | UInt64(UInt32(bitPattern: Int32(truncatingIfNeeded: b)))
        }

        private mutating func tokenText(_ tid: Int) -> String {
            if let hit = tokTextCache[tid] { return hit }
            let s = tokenizer.decode([tid], skipSpecialTokens: true)
            tokTextCache[tid] = s
            return s
        }

        private mutating func normID(for tid: Int) -> Int {
            if let hit = tokToNorm[tid] { return hit }
            let s = tokenText(tid).trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if let existing = strToNorm[s] {
                tokToNorm[tid] = existing
                return existing
            }
            let nid = strToNorm.count + 1
            strToNorm[s] = nid
            tokToNorm[tid] = nid
            return nid
        }

        private static func isPurePunctOrSpace(_ s: String) -> Bool {
            guard !s.isEmpty else { return false }
            for sc in s.unicodeScalars {
                if CharacterSet.alphanumerics.contains(sc) { return false }
            }
            return true
        }

        private static func isSentenceEnd(_ s: String) -> Bool {
            let t = s.trimmingCharacters(in: .whitespaces)
            return t.hasSuffix(".") || t.hasSuffix("?") || t.hasSuffix("!") || t.hasSuffix("…") || s.contains("\n")
        }

        private func buildDraft(from startPos: Int, maxDraft: Int, stopIDs: Set<Int>) -> [Int] {
            var out: [Int] = []
            out.reserveCapacity(maxDraft)
            for k in 0..<maxDraft {
                let idx = startPos + k
                guard idx < tokens.count else { break }
                let tid = tokens[idx]
                if stopIDs.contains(tid) { break }
                out.append(tid)
            }
            return out
        }

        mutating func onVerified(acceptedCount: Int, bonusTok: Int) {
            if acceptedCount > 0 {
                cursor = min(tokens.count, cursor + acceptedCount)
                cursorLocked = true
                // Advance cursor past bonusTok if it matches transcript[cursor] (skipping inserted punctuation!)
                if cursor < tokens.count && tokens[cursor] == bonusTok {
                    cursor += 1
                } else if cursor + 1 < tokens.count && tokens[cursor + 1] == bonusTok {
                    cursor += 2
                }
            }
        }

        mutating func propose(recent: [Int], maxDraft: Int, allowAlignedCursor: Bool, stopIDs: Set<Int>) -> [Int] {
            let n = recent.count
            guard maxDraft > 0 else { return [] }

            // Tier 1: Exact 3-gram match nearest at/ahead of cursor (works everywhere, up to 31 tokens!)
            if n >= 3 {
                let key = Self.pack3(recent[n - 3], recent[n - 2], recent[n - 1])
                if let positions = trigramPos[key], !positions.isEmpty {
                    var chosenPos = positions[0]
                    var bestDist = Int.max
                    for p in positions {
                        let d = (p >= cursor) ? (p - cursor) : (1_000_000 + (cursor - p))
                        if d < bestDist { bestDist = d; chosenPos = p }
                    }
                    let out = buildDraft(from: chosenPos, maxDraft: maxDraft, stopIDs: stopIDs)
                    if !out.isEmpty {
                        cursor = chosenPos
                        cursorLocked = true
                        return out
                    }
                }
            }

            guard allowAlignedCursor, n >= 1 else { return [] }

            // Tier 2: Cursor-windowed exact 2-gram [cursor - 16, cursor + 256]
            if n >= 2 {
                let k2 = Self.pack2(recent[n - 2], recent[n - 1])
                if let positions = bigramPos[k2], !positions.isEmpty {
                    var chosenPos = -1
                    var bestDist = Int.max
                    for p in positions {
                        if p >= cursor - 16 && p <= cursor + 256 {
                            let d = (p >= cursor) ? (p - cursor) : (500 + (cursor - p))
                            if d < bestDist { bestDist = d; chosenPos = p }
                        }
                    }
                    if chosenPos >= 0 {
                        let out = buildDraft(from: chosenPos, maxDraft: min(15, maxDraft), stopIDs: stopIDs)
                        if !out.isEmpty {
                            cursor = chosenPos
                            cursorLocked = true
                            return out
                        }
                    }
                }

                // Tier 3: Cursor-windowed case/space-normalized 2-gram [cursor - 8, cursor + 96]
                let na = normID(for: recent[n - 2])
                let nb = normID(for: recent[n - 1])
                let nk2 = Self.pack2(na, nb)
                if let positions = normBigramPos[nk2], !positions.isEmpty {
                    var chosenPos = -1
                    var bestDist = Int.max
                    for p in positions {
                        if p >= cursor - 8 && p <= cursor + 96 {
                            let d = (p >= cursor) ? (p - cursor) : (300 + (cursor - p))
                            if d < bestDist { bestDist = d; chosenPos = p }
                        }
                    }
                    if chosenPos >= 0 {
                        let out = buildDraft(from: chosenPos, maxDraft: min(15, maxDraft), stopIDs: stopIDs)
                        if !out.isEmpty {
                            cursor = chosenPos
                            cursorLocked = true
                            return out
                        }
                    }
                }
            }

            // Tier 4: Skip-Punctuation Aligned Cursor (immediately after inserted `,` `.` `?` `!` `—`,
            // cursor is ALREADY standing at the next transcript word -> auto-capitalize after `.?!` and draft!)
            if cursorLocked && cursor < tokens.count {
                let lastStr = tokenText(recent[n - 1])
                if Self.isPurePunctOrSpace(lastStr) {
                    var out = buildDraft(from: cursor, maxDraft: min(15, maxDraft), stopIDs: stopIDs)
                    if !out.isEmpty {
                        if Self.isSentenceEnd(lastStr) {
                            let firstStr = tokenText(out[0])
                            if let idx = firstStr.firstIndex(where: { $0.isLetter }) {
                                let ch = String(firstStr[idx])
                                let up = ch.uppercased()
                                if up != ch {
                                    var capStr = firstStr
                                    capStr.replaceSubrange(idx...idx, with: up)
                                    let capIDs = tokenizer.encode(capStr)
                                    if capIDs.count == 1 && !stopIDs.contains(capIDs[0]) {
                                        out[0] = capIDs[0]
                                    }
                                }
                            }
                        }
                        return out
                    }
                }
            }

            return []
        }
    }

    public func profileDecodeStep() {
        let caches = layers.map { Cuckoo4BMetalLayerCache(isFull: $0.isFull) }
        for c in caches where c.isFull {
            c.reserveKV(capacity: 1024, nKV: nKVHeads, headDim: headDim, dtype: cuckooComputeDType)
        }
        do {
            var h = embedTokensGPU([100])
            for l in 0..<numLayers { h = forwardLayer(l, h, cache: caches[l]) }
            let tk = argMax(computeLogits(h).reshaped([vocabSize]))
            var ev = [tk, h]
            ev.append(contentsOf: Self.collectCacheArrays(caches, lo: 0, hi: numLayers))
            eval(ev)
        }

        for (label, tokCount) in [("1-tok", 1), ("8-tok", 8), ("16-tok", 16), ("32-tok", 32)] {
            var times: [String] = []
            let toks = Array(100..<(100 + tokCount))
            for _ in 0..<3 {
                let t0 = CFAbsoluteTimeGetCurrent()
                var h = embedTokensGPU(toks)
                for l in 0..<numLayers { h = forwardLayer(l, h, cache: caches[l]) }
                let tk = argMax(computeLogits(h).reshaped([tokCount, vocabSize]), axis: -1)
                var ev = [tk, h]
                ev.append(contentsOf: Self.collectCacheArrays(caches, lo: 0, hi: numLayers))
                eval(ev)
                let _ = tk.asArray(Int32.self)
                times.append(String(format: "%.1f", (CFAbsoluteTimeGetCurrent() - t0) * 1000.0))
            }
            print("[Cuckoo4BMetal] \(label) (32L+lmHead) ms: \(times.joined(separator: ", "))")
        }
    }

    // MARK: - Universal Generation Pipeline (macOS Apple Silicon & iOS 17+ Metal GPU v3)

    public func generate(
        prompt: String,
        config: CuckooMetalGenerationConfig = CuckooMetalGenerationConfig(),
        cancellation: CuckooCancellationToken? = nil,
        onStreamUpdate: ((CuckooMetalStreamUpdate) -> Void)? = nil
    ) -> CuckooMetalGenerationResult {
        let wall0 = CFAbsoluteTimeGetCurrent()
        let cleanPrompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let assistantPrefix = config.enableThinking ? "<think>\n" : "<think>\n\n</think>\n\n"
        let fullPrompt = "<|im_start|>system\n\(config.systemPrompt)\n<|im_end|>\n<|im_start|>user\n\(cleanPrompt)\n<|im_end|>\n<|im_start|>assistant\n\(assistantPrefix)"

        let promptIDs = tokenizer.encode(fullPrompt)
        let userIDs = tokenizer.encode(cleanPrompt)
        var lookupIdx = PromptLookupIndex4B(tokens: userIDs, tokenizer: tokenizer)
        let stopIDs: Set<Int> = tokenizer.eosIDs

        #if os(iOS)
        let hardCap = 24_576
        #else
        let hardCap = 32_768
        #endif
        let effMaxNewTokens = max(1, min(config.maxNewTokens, hardCap))

        let caches = layers.map { Cuckoo4BMetalLayerCache(isFull: $0.isFull) }
        let mtpCache = Cuckoo4BMetalLayerCache(isFull: true)
        let useNativeMTP = config.useMTP && hasMTP

        let initKVCap = promptIDs.count + min(effMaxNewTokens, 4096)
        for c in caches where c.isFull {
            c.reserveKV(capacity: initKVCap, nKV: nKVHeads, headDim: headDim, dtype: cuckooComputeDType)
        }
        if useNativeMTP {
            mtpCache.reserveKV(capacity: initKVCap, nKV: nKVHeads, headDim: headDim, dtype: cuckooComputeDType)
        }

        var mtpActiveHost: [Int] = []
        var mtpActiveGPU = MLXArray([UInt32(0)], [1])
        if useNativeMTP {
            var activeSet = Set(mtpBaseVocabIDs)
            for tid in promptIDs where tid >= 0 && tid < vocabSize { activeSet.insert(tid) }
            mtpActiveHost = activeSet.sorted()
            mtpActiveGPU = MLXArray(mtpActiveHost.map { UInt32($0) }, [mtpActiveHost.count])
            eval(mtpActiveGPU)
        }

        // 1) Fused BM=64 Tensor-Core + FlashAttn256 Chunked Prefill
        let tPre0 = CFAbsoluteTimeGetCurrent()
        var hTailPre: MLXArray? = nil
        var prevChunkLastH: MLXArray? = nil
        var s0 = 0
        #if os(iOS)
        let chunkSize = 128
        #else
        let chunkSize = 256
        #endif
        while s0 < promptIDs.count {
            if cancellation?.isCancelled == true { break }
            let s1 = min(promptIDs.count, s0 + chunkSize)
            let chunkIDs = Array(promptIDs[s0..<s1])
            let cLen = chunkIDs.count
            var h = embedTokensGPU(chunkIDs)
            var lStart = 0
            while lStart < numLayers {
                let lEnd = min(numLayers, lStart + 8)
                for l in lStart..<lEnd {
                    h = forwardLayer(l, h, cache: caches[l])
                }
                var ev = [h]
                ev.append(contentsOf: Self.collectCacheArrays(caches, lo: lStart, hi: lEnd))
                eval(ev)
                lStart = lEnd
            }
            if useNativeMTP {
                if let pLast = prevChunkLastH {
                    let allH = concatenated([pLast, h[0..., 0..<(cLen - 1), 0...]], axis: 1)
                    mtpPrimeKVOnly(nextTokIDs: chunkIDs, prevH: allH, mtpCache: mtpCache)
                } else if cLen > 1 {
                    mtpPrimeKVOnly(nextTokIDs: Array(chunkIDs.dropFirst()), prevH: h[0..., 0..<(cLen - 1), 0...], mtpCache: mtpCache)
                }
                if let mk = mtpCache.keysBuf, let mv = mtpCache.valuesBuf {
                    eval(mk, mv)
                }
            }
            let tail = contiguous(h[0..., (cLen - 1)..<cLen, 0...])
            eval(tail)
            prevChunkLastH = tail
            hTailPre = tail
            s0 = s1
            if let cb = onStreamUpdate {
                let preElMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0
                var u = CuckooMetalStreamUpdate(stage: .prefill)
                u.prefillDoneTokens = s0
                u.prefillTotalTokens = promptIDs.count
                u.prefillTokPerSec = preElMs > 0.01 ? (Double(s0) * 1000.0 / preElMs) : 0.0
                cb(u)
            }
        }
        let prefillMs = (CFAbsoluteTimeGetCurrent() - tPre0) * 1000.0
        let finalPrefillTPS = prefillMs > 0.01 ? (Double(promptIDs.count) * 1000.0 / prefillMs) : 0.0

        // 2) Lossless Adaptive Speculative Decode Loop (Prompt Lookup + Native MTP)
        var genIDs: [Int] = []
        var mtpDrafted = 0
        var mtpAccepted = 0
        var lookupDrafted = 0
        var lookupAccepted = 0
        var hitEOS = false
        let tDec0 = CFAbsoluteTimeGetCurrent()

        if let hTail = hTailPre, cancellation?.isCancelled != true {
            let firstLogits = computeLogits(hTail).reshaped([vocabSize])
            let firstTokArr = argMax(firstLogits)
            eval(firstTokArr)
            var nextTok = firstTokArr.item(Int.self)

            var pendingMtpToks: [Int] = []
            var pendingMtpHs: [MLXArray] = []
            var adaptiveMtpK = 2
            var adaptiveLookupMax = max(3, min(31, config.initialLookupMaxDraft))
            var lastStreamEmitWall = tDec0
            var lastStreamEmitCount = 0

            if stopIDs.contains(nextTok) {
                hitEOS = true
            } else {
                genIDs.append(nextTok)
                pendingMtpToks = [nextTok]
                pendingMtpHs = [hTail]

                while genIDs.count < effMaxNewTokens {
                    if cancellation?.isCancelled == true { break }
                    if stopIDs.contains(nextTok) { hitEOS = true; break }
                    let remBudget = effMaxNewTokens - genIDs.count

                    if useNativeMTP && pendingMtpToks.count >= 64 {
                        let allH = (pendingMtpHs.count == 1) ? pendingMtpHs[0] : concatenated(pendingMtpHs, axis: 1)
                        let nFlush = pendingMtpToks.count - 1
                        mtpPrimeKVOnly(
                            nextTokIDs: Array(pendingMtpToks.prefix(nFlush)),
                            prevH: allH[0..., 0..<nFlush, 0...],
                            mtpCache: mtpCache
                        )
                        let keepTok = pendingMtpToks[nFlush]
                        let keepH = contiguous(allH[0..., nFlush..<(nFlush + 1), 0...])
                        if let mk = mtpCache.keysBuf, let mv = mtpCache.valuesBuf {
                            eval(mk, mv, keepH)
                        } else {
                            eval(keepH)
                        }
                        pendingMtpToks = [keepTok]
                        pendingMtpHs = [keepH]
                    }

                    var draft: [Int] = []
                    var usedLookupThisStep = false
                    if config.usePromptLookup && remBudget >= 2 {
                        let allowAligned = (lookupDrafted >= 12 && Double(lookupAccepted) / Double(max(1, lookupDrafted)) >= 0.30)
                        let lk = lookupIdx.propose(
                            recent: genIDs,
                            maxDraft: min(adaptiveLookupMax, remBudget - 1),
                            allowAlignedCursor: allowAligned,
                            stopIDs: stopIDs
                        )
                        if !lk.isEmpty {
                            draft = lk
                            usedLookupThisStep = true
                        }
                    }

                    if draft.isEmpty && useNativeMTP && remBudget >= 2 && !pendingMtpToks.isEmpty {
                        let allH = (pendingMtpHs.count == 1) ? pendingMtpHs[0] : concatenated(pendingMtpHs, axis: 1)
                        draft = mtpCommitAndDraft(
                            commitToks: pendingMtpToks,
                            commitH: allH,
                            kDraft: min(adaptiveMtpK, remBudget - 1),
                            mtpCache: mtpCache,
                            activeVocabHost: mtpActiveHost,
                            activeVocabGPU: mtpActiveGPU,
                            stopIDs: stopIDs
                        )
                        pendingMtpToks.removeAll(keepingCapacity: true)
                        pendingMtpHs.removeAll(keepingCapacity: true)
                    }

                    if !draft.isEmpty {
                        let verifyIn = [nextTok] + draft
                        let S = verifyIn.count
                        var hd = embedTokensGPU(verifyIn)
                        for l in 0..<numLayers {
                            hd = forwardLayer(l, hd, cache: caches[l], recordSpecReplay: true)
                        }
                        let logitsAll = computeLogits(hd).reshaped([S, vocabSize])
                        let predToksArr = argMax(logitsAll, axis: -1)
                        var ev: [MLXArray] = [predToksArr, hd]
                        ev.append(contentsOf: Self.collectCacheArrays(caches, lo: 0, hi: numLayers))
                        eval(ev)
                        let preds = predToksArr.asArray(Int32.self)

                        var nAcc = 0
                        var stopHit = false
                        var bonusTok = Int(preds[0])
                        var acceptedToks: [Int] = []
                        acceptedToks.reserveCapacity(draft.count + 1)

                        for k in 0..<draft.count {
                            let predicted = Int(preds[k])
                            if predicted == draft[k] {
                                genIDs.append(draft[k])
                                acceptedToks.append(draft[k])
                                nAcc += 1
                                bonusTok = Int(preds[k + 1])
                            } else {
                                bonusTok = predicted
                                break
                            }
                        }
                        if usedLookupThisStep {
                            lookupDrafted += draft.count
                            lookupAccepted += nAcc
                            lookupIdx.onVerified(acceptedCount: nAcc, bonusTok: bonusTok)
                            if nAcc == draft.count {
                                adaptiveLookupMax = min(31, (draft.count < 15) ? 15 : 31)
                            } else if nAcc >= 12 {
                                adaptiveLookupMax = 23
                            } else if nAcc >= 6 {
                                adaptiveLookupMax = 15
                            } else {
                                adaptiveLookupMax = 7
                            }
                        } else {
                            mtpDrafted += draft.count
                            mtpAccepted += nAcc
                            adaptiveMtpK = (nAcc >= 1) ? 2 : 1
                        }

                        if stopIDs.contains(bonusTok) {
                            stopHit = true
                            hitEOS = true
                        } else if genIDs.count < effMaxNewTokens {
                            genIDs.append(bonusTok)
                            acceptedToks.append(bonusTok)
                        }
                        nextTok = bonusTok

                        if nAcc < draft.count {
                            rollbackCachesAfterSpecLazy(caches: caches, keepCount: nAcc + 1)
                        } else {
                            for c in caches { c.clearSpecSnapshots() }
                        }

                        if useNativeMTP && !stopHit && !acceptedToks.isEmpty {
                            pendingMtpToks.append(contentsOf: acceptedToks)
                            pendingMtpHs.append(hd[0..., 0..<acceptedToks.count, 0...])
                        }
                        if stopHit { break }
                    } else {
                        var hd = embedTokensGPU([nextTok])
                        for l in 0..<numLayers {
                            hd = forwardLayer(l, hd, cache: caches[l])
                        }
                        let logits = computeLogits(hd).reshaped([vocabSize])
                        let predTokArr = argMax(logits)
                        var ev: [MLXArray] = [predTokArr, hd]
                        ev.append(contentsOf: Self.collectCacheArrays(caches, lo: 0, hi: numLayers))
                        eval(ev)

                        nextTok = predTokArr.item(Int.self)
                        if stopIDs.contains(nextTok) { hitEOS = true; break }
                        genIDs.append(nextTok)
                        if useNativeMTP {
                            pendingMtpToks.append(nextTok)
                            pendingMtpHs.append(hd)
                        }
                    }

                    let nowWall = CFAbsoluteTimeGetCurrent()
                    if let cb = onStreamUpdate, genIDs.count > lastStreamEmitCount, (nowWall - lastStreamEmitWall >= 0.12) {
                        lastStreamEmitWall = nowWall
                        lastStreamEmitCount = genIDs.count
                        let decElSec = max(1e-3, nowWall - tDec0)
                        var u = CuckooMetalStreamUpdate(stage: .decode)
                        u.prefillDoneTokens = promptIDs.count
                        u.prefillTotalTokens = promptIDs.count
                        u.prefillTokPerSec = finalPrefillTPS
                        u.decodeTokens = genIDs.count
                        u.decodeTokPerSec = Double(genIDs.count) / decElSec
                        u.partialText = tokenizer.decode(genIDs, skipSpecialTokens: false)
                            .replacingOccurrences(of: "<|im_end|>", with: "")
                        cb(u)
                    }
                }
            }
        }

        let decodeMs = (CFAbsoluteTimeGetCurrent() - tDec0) * 1000.0
        let decodedRaw = tokenizer.decode(genIDs.filter { !stopIDs.contains($0) }, skipSpecialTokens: false)
            .replacingOccurrences(of: "<|im_end|>", with: "")
            .replacingOccurrences(of: "<|endoftext|>", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        let thinkBlock: String
        let finalBlock: String
        if config.enableThinking, let rEnd = decodedRaw.range(of: "</think>", options: .backwards) {
            thinkBlock = String(decodedRaw[..<rEnd.lowerBound])
                .replacingOccurrences(of: "<think>", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            finalBlock = String(decodedRaw[rEnd.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            thinkBlock = ""
            finalBlock = decodedRaw
        }

        let peakMetal = Double(Memory.peakMemory) / 1_048_576.0
        let footMB = CuckooMemoryTelemetry.readProcessFootprintMB()
        let headMB = CuckooMemoryTelemetry.readIOSAvailableMemoryMB()
        let mtpPct = mtpDrafted > 0 ? (100.0 * Double(mtpAccepted) / Double(mtpDrafted)) : 0.0
        let lkPct = lookupDrafted > 0 ? (100.0 * Double(lookupAccepted) / Double(lookupDrafted)) : 0.0
        let wasCancelled = (cancellation?.isCancelled == true)
        let hitLimit = !wasCancelled && !hitEOS && genIDs.count >= effMaxNewTokens
        Memory.clearCache()

        let backendTag = (useNativeMTP || config.usePromptLookup)
            ? "Apple Metal GPU v3 (BF16+FP32 DeltaNet + MTP[\(mtpAccepted)] + Lookup[\(lookupAccepted)])"
            : "Apple Metal GPU v3 (BF16+FP32 DeltaNet, 1-tok)"

        return CuckooMetalGenerationResult(
            backend: backendTag,
            thinkingText: thinkBlock,
            finalText: finalBlock.isEmpty ? decodedRaw : finalBlock,
            loadMs: loadMs,
            modelBytesLoaded: Int64(residentWeightsBytes),
            promptTokens: promptIDs.count,
            generatedTokens: genIDs.count,
            hitTokenLimit: hitLimit,
            wasCancelled: wasCancelled,
            prefillMs: prefillMs,
            prefillTokPerSec: finalPrefillTPS,
            decodeMs: decodeMs,
            decodeTokPerSec: decodeMs > 0.01 ? (Double(max(1, genIDs.count)) * 1000.0 / decodeMs) : 0.0,
            mtpAccepted: mtpAccepted,
            mtpDrafted: mtpDrafted,
            mtpAcceptPct: mtpPct,
            lookupAccepted: lookupAccepted,
            lookupDrafted: lookupDrafted,
            lookupAcceptPct: lkPct,
            peakMetalMB: peakMetal,
            processFootprintMB: footMB,
            iosHeadroomMB: headMB,
            totalWallSec: CFAbsoluteTimeGetCurrent() - wall0
        )
    }

    // MARK: - Weight-Free Standalone Metal GPU Kernel Unit Tests (No .sph Download Required)

    public static func runWeightFreeKernelSelfTest() -> CuckooKernelSelfTestReport {
        // 1) Synthetic Q4_LUT16_G64 Split + GEMV (M=1) + SimdMatrix GEMM (M=16) vs Float32 reference
        let lutHost: [Float] = [-1.0, -0.82, -0.66, -0.52, -0.38, -0.25, -0.13, -0.04, 0.04, 0.13, 0.25, 0.38, 0.52, 0.66, 0.82, 1.0]
        let lutGPU = MLXArray(lutHost, [16])

        let N = 256
        let K = 512
        let nb = K / 64
        let rowStride = nb * 34
        var rawQ4 = [UInt8](repeating: 0, count: N * rowStride)
        var wRefF32 = [Float](repeating: 0, count: N * K)
        var rngState: UInt64 = 0xC00C004B_20261216
        func nextU32() -> UInt32 {
            rngState = rngState &* 6364136223846793005 &+ 1442695040888963407
            return UInt32(truncatingIfNeeded: rngState >> 32)
        }
        func nextF32() -> Float {
            return (Float(nextU32() & 0xFFFF) / 32768.0) - 1.0
        }

        for r in 0..<N {
            for b in 0..<nb {
                let off = (r * nb + b) * 34
                let scF16 = Float16(0.05 + 0.15 * abs(nextF32()))
                let scBits = scF16.bitPattern
                rawQ4[off + 32] = UInt8(scBits & 0xFF)
                rawQ4[off + 33] = UInt8((scBits >> 8) & 0xFF)
                let scVal = Float(scF16)
                for j in 0..<32 {
                    let lo = Int(nextU32() & 0xF)
                    let hi = Int(nextU32() & 0xF)
                    rawQ4[off + j] = UInt8(lo | (hi << 4))
                    wRefF32[r * K + b * 64 + 2 * j] = lutHost[lo] * scVal
                    wRefF32[r * K + b * 64 + 2 * j + 1] = lutHost[hi] * scVal
                }
            }
        }

        let rawQ4GPU = MLXArray(Data(rawQ4), [N, rowStride], dtype: .uint8)
        let dimsSplit = MLXArray([UInt32(N), UInt32(nb)], [2])
        let spQ4 = kernSplitQ4(
            [rawQ4GPU, dimsSplit],
            grid: (nb, N, 1),
            threadGroup: (min(nb, 64), 1, 1),
            outputShapes: [[N, nb * 8], [N, nb]],
            outputDTypes: [.uint32, .float16]
        )
        let wU32 = spQ4[0]
        let wSc = spQ4[1]

        let x1Host = (0..<K).map { _ in nextF32() * 0.25 }
        let x1GPU = MLXArray(x1Host, [1, K]).asType(cuckooComputeDType)
        let dimsGemv = MLXArray([UInt32(1), UInt32(N), UInt32(K)], [3])
        let y1GPU = kernQ4Gemv1(
            [x1GPU, wU32, wSc, lutGPU, dimsGemv],
            grid: (((N + 7) / 8) * 64, 1, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[1, N]],
            outputDTypes: [cuckooComputeDType]
        )[0].asType(.float32)
        eval(y1GPU)
        let y1Out = y1GPU.asArray(Float.self)
        var maxErrGemv: Float = 0
        for r in 0..<N {
            var acc: Float = 0
            for k in 0..<K { acc += x1Host[k] * wRefF32[r * K + k] }
            maxErrGemv = max(maxErrGemv, abs(y1Out[r] - acc))
        }

        // M=16 SimdMatrix GEMM check (128B coalesced K256 tile)
        let M16 = 16
        let x16Host = (0..<(M16 * K)).map { _ in nextF32() * 0.25 }
        let x16GPU = MLXArray(x16Host, [M16, K]).asType(cuckooComputeDType)
        let y16GPU: MLXArray
        #if !targetEnvironment(simulator)
        let dimsM16 = MLXArray([UInt32(M16), UInt32(N), UInt32(K)], [3])
        y16GPU = kernQ4GemmSimdM16K256(
            [x16GPU, wU32, wSc, lutGPU, dimsM16],
            grid: (((N + 15) / 16) * 128, (M16 + 15) / 16, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[M16, N]],
            outputDTypes: [cuckooComputeDType]
        )[0].asType(.float32)
        #else
        y16GPU = matmul(x16GPU.asType(.float32), MLXArray(wRefF32, [N, K]).transposed())
        #endif
        eval(y16GPU)
        let y16Out = y16GPU.asArray(Float.self)
        var maxErrGemm16: Float = 0
        for m in 0..<M16 {
            for r in 0..<N {
                var acc: Float = 0
                for k in 0..<K { acc += x16Host[m * K + k] * wRefF32[r * K + k] }
                maxErrGemm16 = max(maxErrGemm16, abs(y16Out[m * N + r] - acc))
            }
        }

        // 2) Q8_0_G64 Split + MLX quantizedMM check
        let q8Stride = nb * 66
        var rawQ8 = [UInt8](repeating: 0, count: N * q8Stride)
        var wQ8Ref = [Float](repeating: 0, count: N * K)
        for r in 0..<N {
            for b in 0..<nb {
                let off = (r * nb + b) * 66
                let scF16 = Float16(0.002 + 0.004 * abs(nextF32()))
                let scBits = scF16.bitPattern
                rawQ8[off + 64] = UInt8(scBits & 0xFF)
                rawQ8[off + 65] = UInt8((scBits >> 8) & 0xFF)
                let scVal = Float(scF16)
                for j in 0..<64 {
                    let qv = Int8(clamping: Int(nextU32() % 255) - 127)
                    rawQ8[off + j] = UInt8(bitPattern: qv)
                    wQ8Ref[r * K + b * 64 + j] = Float(qv) * scVal
                }
            }
        }
        let spQ8 = kernSplitQ8ToMLX(
            [MLXArray(Data(rawQ8), [N, q8Stride], dtype: .uint8), dimsSplit],
            grid: (nb, N, 1),
            threadGroup: (min(nb, 64), 1, 1),
            outputShapes: [[N, nb * 16], [N, nb], [N, nb]],
            outputDTypes: [.uint32, cuckooComputeDType, cuckooComputeDType]
        )
        let yQ8GPU = MLX.quantizedMM(x1GPU, spQ8[0], scales: spQ8[1], biases: spQ8[2], transpose: true, groupSize: 64, bits: 8).asType(.float32)
        eval(yQ8GPU)
        let yQ8Out = yQ8GPU.asArray(Float.self)
        var maxErrQ8: Float = 0
        for r in 0..<N {
            var acc: Float = 0
            for k in 0..<K { acc += x1Host[k] * wQ8Ref[r * K + k] }
            maxErrQ8 = max(maxErrQ8, abs(yQ8Out[r] - acc))
        }

        // 3) Fused SwiGLU + FWHT-64 orthogonal rotation check
        let fDim = 256
        let bpt = fDim / 64
        let guHost = (0..<(2 * fDim)).map { _ in nextF32() }
        let guGPU = MLXArray(guHost, [1, 1, 2 * fDim]).asType(cuckooComputeDType)
        let fwhtOut = kernSwiGLUFWHT64Fused(
            [guGPU, MLXArray([UInt32(1), UInt32(bpt)], [2])],
            grid: (((bpt + 3) / 4) * 128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 1, fDim]],
            outputDTypes: [cuckooComputeDType]
        )[0].asType(.float32)
        eval(fwhtOut)
        let fwhtArr = fwhtOut.asArray(Float.self)
        var swRef = [Float](repeating: 0, count: fDim)
        for i in 0..<fDim {
            let g = guHost[i]
            let u = guHost[fDim + i]
            swRef[i] = (g / (1.0 + exp(-g))) * u
        }
        for blk in 0..<bpt {
            let base = blk * 64
            var len = 1
            while len < 64 {
                var i = 0
                while i < 64 {
                    for j in 0..<len {
                        let a = swRef[base + i + j]
                        let b = swRef[base + i + j + len]
                        swRef[base + i + j] = a + b
                        swRef[base + i + j + len] = a - b
                    }
                    i += len * 2
                }
                len *= 2
            }
            for j in 0..<64 { swRef[base + j] *= 0.125 }
        }
        var maxErrFWHT: Float = 0
        for i in 0..<fDim { maxErrFWHT = max(maxErrFWHT, abs(fwhtArr[i] - swRef[i])) }

        // 4) Strict-FP32 Gated DeltaNet 2-step recurrence vs CPU Float64 reference
        let Tdn = 2
        let qHost = (0..<(Tdn * 16 * 128)).map { _ in nextF32() * 0.1 }
        let kHost = (0..<(Tdn * 16 * 128)).map { _ in nextF32() * 0.1 }
        let vHost = (0..<(Tdn * 32 * 128)).map { _ in nextF32() * 0.2 }
        let gHost = (0..<(Tdn * 32)).map { _ in 0.85 + 0.1 * abs(nextF32()) }
        let bHost = (0..<(Tdn * 32)).map { _ in 0.2 + 0.5 * abs(nextF32()) }
        let stIn = MLXArray.zeros([1, 32, 128, 128], dtype: .float32)
        let dnOuts = kernGatedDeltaInferFP32(
            [
                MLXArray(qHost, [1, Tdn, 16, 128]).asType(cuckooComputeDType),
                MLXArray(kHost, [1, Tdn, 16, 128]).asType(cuckooComputeDType),
                MLXArray(vHost, [1, Tdn, 32, 128]).asType(cuckooComputeDType),
                MLXArray(gHost, [1, Tdn, 32]),
                MLXArray(bHost, [1, Tdn, 32]).asType(cuckooComputeDType),
                stIn,
                MLXArray([UInt32(Tdn)], [1]),
            ],
            grid: (32, 128, 32),
            threadGroup: (32, 4, 1),
            outputShapes: [[1, Tdn, 32, 128], [1, 32, 128, 128]],
            outputDTypes: [cuckooComputeDType, .float32]
        )
        let dnY = dnOuts[0].asType(.float32)
        eval(dnY, dnOuts[1])
        let dnArr = dnY.asArray(Float.self)
        var maxErrDN: Float = 0
        for hv in 0..<32 {
            let hk = hv / 2
            var S = [Double](repeating: 0.0, count: 128 * 128)
            for t in 0..<Tdn {
                let gt = Double(gHost[t * 32 + hv])
                let bt = Double(bHost[t * 32 + hv])
                for dv in 0..<128 {
                    var kvDot = 0.0
                    for dk in 0..<128 {
                        let sVal = S[dv * 128 + dk] * gt
                        S[dv * 128 + dk] = sVal
                        kvDot += sVal * Double(kHost[(t * 16 + hk) * 128 + dk])
                    }
                    let delta = (Double(vHost[(t * 32 + hv) * 128 + dv]) - kvDot) * bt
                    var outVal = 0.0
                    for dk in 0..<128 {
                        let sNew = S[dv * 128 + dk] + Double(kHost[(t * 16 + hk) * 128 + dk]) * delta
                        S[dv * 128 + dk] = sNew
                        outVal += sNew * Double(qHost[(t * 16 + hk) * 128 + dk])
                    }
                    let got = dnArr[(t * 32 + hv) * 128 + dv]
                    maxErrDN = max(maxErrDN, abs(got - Float(outVal)))
                }
            }
        }

        // 5) Fused GQA FlashAttn256 (16 Q heads, 4 KV heads, D=256) vs CPU reference
        let kvLen = 64
        let fqHost = (0..<(16 * 256)).map { _ in nextF32() * 0.25 }
        let fkHost = (0..<(4 * kvLen * 256)).map { _ in nextF32() * 0.25 }
        let fvHost = (0..<(4 * kvLen * 256)).map { _ in nextF32() * 0.25 }
        let faOut = kernGqaFlashAttn256Single(
            [
                MLXArray(fqHost, [1, 16, 1, 256]).asType(cuckooComputeDType),
                MLXArray(fkHost, [1, 4, kvLen, 256]).asType(cuckooComputeDType),
                MLXArray(fvHost, [1, 4, kvLen, 256]).asType(cuckooComputeDType),
                MLXArray([UInt32(1), UInt32(kvLen), UInt32(kvLen), UInt32(kvLen - 1)], [4]),
            ],
            grid: (128, 1, 4),
            threadGroup: (128, 1, 1),
            outputShapes: [[1, 16, 1, 256]],
            outputDTypes: [cuckooComputeDType]
        )[0].asType(.float32)
        eval(faOut)
        let faArr = faOut.asArray(Float.self)
        var maxErrFA: Float = 0
        let invSqrtD = 1.0 / sqrt(256.0)
        for h in 0..<16 {
            let kvh = h / 4
            var scores = [Double](repeating: 0, count: kvLen)
            var mVal = -Double.infinity
            for t in 0..<kvLen {
                var dot = 0.0
                for d in 0..<256 {
                    dot += Double(fqHost[h * 256 + d]) * Double(fkHost[(kvh * kvLen + t) * 256 + d])
                }
                scores[t] = dot * invSqrtD
                if scores[t] > mVal { mVal = scores[t] }
            }
            var sumE = 0.0
            for t in 0..<kvLen {
                scores[t] = exp(scores[t] - mVal)
                sumE += scores[t]
            }
            for d in 0..<256 {
                var acc = 0.0
                for t in 0..<kvLen { acc += (scores[t] / sumE) * Double(fvHost[(kvh * kvLen + t) * 256 + d]) }
                maxErrFA = max(maxErrFA, abs(faArr[h * 256 + d] - Float(acc)))
            }
        }

        // 6) Roofline Bandwidth Benchmark on Production Matrix Size (18432 x 2560 Q4_LUT16 GEMV)
        let bN = 18432
        let bK = 2560
        let bNb = bK / 64
        let bwU32 = MLXArray.zeros([bN, bNb * 8], dtype: .uint32)
        let bwSc = MLXArray.ones([bN, bNb], dtype: .float16)
        let bx = MLXArray.ones([1, bK], dtype: cuckooComputeDType)
        let bDims = MLXArray([UInt32(1), UInt32(bN), UInt32(bK)], [3])
        eval(bwU32, bwSc, bx, bDims)
        let warm = kernQ4Gemv1([bx, bwU32, bwSc, lutGPU, bDims], grid: (((bN + 7) / 8) * 64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[1, bN]], outputDTypes: [cuckooComputeDType])[0]
        eval(warm)
        let iters = 30
        let tb0 = CFAbsoluteTimeGetCurrent()
        var lastOut = warm
        for _ in 0..<iters {
            lastOut = kernQ4Gemv1([bx, bwU32, bwSc, lutGPU, bDims], grid: (((bN + 7) / 8) * 64, 1, 1), threadGroup: (64, 1, 1), outputShapes: [[1, bN]], outputDTypes: [cuckooComputeDType])[0]
        }
        eval(lastOut)
        let dtSec = max(1e-6, CFAbsoluteTimeGetCurrent() - tb0)
        let bytesPerIter = Double(bN * bNb * 34)
        let effGBs = (bytesPerIter * Double(iters)) / dtSec / 1e9

        let passed = (maxErrGemv < 0.05) && (maxErrGemm16 < 0.05) && (maxErrQ8 < 0.05)
            && (maxErrFWHT < 0.05) && (maxErrDN < 0.01) && (maxErrFA < 0.02) && (effGBs > 40.0)
        let msg = String(
            format: "[WEIGHT-FREE METAL KERNEL SELF-TEST %@] q4_gemv=%.2e q4_gemm16=%.2e q8=%.2e fwht_swiglu=%.2e deltanet_fp32=%.2e flashattn256=%.2e | Q4_GEMV_BW=%.1f GB/s",
            passed ? "PASS" : "FAIL",
            maxErrGemv, maxErrGemm16, maxErrQ8, maxErrFWHT, maxErrDN, maxErrFA, effGBs
        )
        return CuckooKernelSelfTestReport(
            passed: passed,
            q4GemvMaxErr: maxErrGemv,
            q4GemmM16MaxErr: maxErrGemm16,
            q8LinearMaxErr: maxErrQ8,
            fwhtSwiGLUMaxErr: maxErrFWHT,
            deltaNetFP32MaxErr: maxErrDN,
            flashAttn256MaxErr: maxErrFA,
            q4GemvEffectiveGBs: effGBs,
            summary: msg
        )
    }
}
