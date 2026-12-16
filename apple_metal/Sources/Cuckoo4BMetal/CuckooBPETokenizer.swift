// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../../LICENSE).
// No patent license is granted for commercial use.

import Foundation

// MARK: - Standalone Byte-Level BPE Tokenizer for Qwen3.5 (`tokenizer.json`)

public final class CuckooBPETokenizer {
    private struct PairKey: Hashable {
        let a: String
        let b: String
    }

    public let vocab: [String: Int]
    public let idToToken: [Int: String]
    private let ranks: [PairKey: Int]
    private let ignoreMerges: Bool
    public let addedTokens: [(content: String, id: Int, isSpecial: Bool)]
    public let addedMap: [String: Int]
    public let specialIDs: Set<Int>
    private let b2u: [UInt8: Character]
    private let u2b: [Character: UInt8]
    private var bpeCache: [String: [Int]] = [:]

    public let imEndID: Int
    public let eosIDs: Set<Int>

    public init(tokenizerJSONURL: URL) throws {
        let rawData = try Data(contentsOf: tokenizerJSONURL)
        guard let root = try JSONSerialization.jsonObject(with: rawData) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let vocabDict = model["vocab"] as? [String: Int] else {
            throw CuckooMetalError.invalidHeader("Malformed tokenizer.json at \(tokenizerJSONURL.lastPathComponent)")
        }

        self.vocab = vocabDict
        var invVocab: [Int: String] = [:]
        invVocab.reserveCapacity(vocabDict.count + 64)
        for (k, v) in vocabDict {
            invVocab[v] = k
        }

        self.ignoreMerges = (model["ignore_merges"] as? Bool) ?? false
        var parsedRanks: [PairKey: Int] = [:]
        if let mergesAny = model["merges"] as? [Any] {
            parsedRanks.reserveCapacity(mergesAny.count)
            for (idx, item) in mergesAny.enumerated() {
                if let pairArr = item as? [String], pairArr.count == 2 {
                    parsedRanks[PairKey(a: pairArr[0], b: pairArr[1])] = idx
                } else if let pairStr = item as? String, let sp = pairStr.firstIndex(of: " ") {
                    let a = String(pairStr[..<sp])
                    let b = String(pairStr[pairStr.index(after: sp)...])
                    parsedRanks[PairKey(a: a, b: b)] = idx
                }
            }
        }
        self.ranks = parsedRanks

        var addedList: [(String, Int, Bool)] = []
        var specSet = Set<Int>()
        if let addedArr = root["added_tokens"] as? [[String: Any]] {
            for entry in addedArr {
                if let content = entry["content"] as? String, let tid = entry["id"] as? Int {
                    let isSpec = (entry["special"] as? Bool) ?? false
                    addedList.append((content, tid, isSpec))
                    invVocab[tid] = content
                    if isSpec { specSet.insert(tid) }
                }
            }
        }
        addedList.sort { $0.0.count > $1.0.count }
        self.addedTokens = addedList
        self.specialIDs = specSet
        self.idToToken = invVocab

        var aMap: [String: Int] = [:]
        for (s, tid, _) in addedList { aMap[s] = tid }
        self.addedMap = aMap

        let (byteToUni, uniToByte) = Self.buildGPT2ByteMaps()
        self.b2u = byteToUni
        self.u2b = uniToByte

        self.imEndID = aMap["<|im_end|>"] ?? 248046
        let eotID = aMap["<|endoftext|>"] ?? 248044
        self.eosIDs = [self.imEndID, eotID]
    }

    public func encode(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        var ids: [Int] = []
        let chars = Array(text)
        let n = chars.count
        var i = 0
        var plainStart = 0

        while i < n {
            var matched: (String, Int, Int)? = nil
            if chars[i] == "<" || chars[i] == "[" {
                let rem = String(chars[i..<n])
                for (tokS, tokID, _) in addedTokens {
                    if rem.hasPrefix(tokS) {
                        matched = (tokS, tokID, tokS.count)
                        break
                    }
                }
            }
            if let m = matched {
                if i > plainStart {
                    ids.append(contentsOf: encodePlain(String(chars[plainStart..<i])))
                }
                ids.append(m.1)
                i += m.2
                plainStart = i
            } else {
                i += 1
            }
        }
        if plainStart < n {
            ids.append(contentsOf: encodePlain(String(chars[plainStart..<n])))
        }
        return ids
    }

    public func encodePlain(_ text: String) -> [Int] {
        var ids: [Int] = []
        for chunk in Self.pretokenizeGPT4o(text) {
            var mapped = ""
            mapped.reserveCapacity(chunk.utf8.count)
            for b in chunk.utf8 {
                if let c = b2u[b] {
                    mapped.append(c)
                }
            }
            ids.append(contentsOf: bpePiece(mapped))
        }
        return ids
    }

    private func bpePiece(_ byteStr: String) -> [Int] {
        if let cached = bpeCache[byteStr] { return cached }
        if ignoreMerges, let direct = vocab[byteStr] {
            bpeCache[byteStr] = [direct]
            return [direct]
        }
        var word = byteStr.map { String($0) }
        while word.count > 1 {
            var bestPair: PairKey? = nil
            var bestRank = Int.max
            for idx in 0..<(word.count - 1) {
                let pk = PairKey(a: word[idx], b: word[idx + 1])
                if let r = ranks[pk], r < bestRank {
                    bestRank = r
                    bestPair = pk
                }
            }
            guard let bp = bestPair else { break }
            let merged = bp.a + bp.b
            var nextWord: [String] = []
            nextWord.reserveCapacity(word.count)
            var idx = 0
            while idx < word.count {
                if idx < word.count - 1 && word[idx] == bp.a && word[idx + 1] == bp.b {
                    nextWord.append(merged)
                    idx += 2
                } else {
                    nextWord.append(word[idx])
                    idx += 1
                }
            }
            word = nextWord
        }
        let res = word.compactMap { vocab[$0] }
        bpeCache[byteStr] = res
        return res
    }

    public func decode(_ ids: [Int], skipSpecialTokens: Bool = false) -> String {
        var parts: [String] = []
        var byteBuf: [UInt8] = []
        for tid in ids {
            if skipSpecialTokens && specialIDs.contains(tid) { continue }
            guard let tok = idToToken[tid] else { continue }
            if addedMap[tok] == tid {
                if !byteBuf.isEmpty {
                    parts.append(String(decoding: byteBuf, as: UTF8.self))
                    byteBuf.removeAll(keepingCapacity: true)
                }
                parts.append(tok)
            } else {
                for ch in tok {
                    if let b = u2b[ch] {
                        byteBuf.append(b)
                    } else {
                        if !byteBuf.isEmpty {
                            parts.append(String(decoding: byteBuf, as: UTF8.self))
                            byteBuf.removeAll(keepingCapacity: true)
                        }
                        parts.append(String(ch))
                    }
                }
            }
        }
        if !byteBuf.isEmpty {
            parts.append(String(decoding: byteBuf, as: UTF8.self))
        }
        return parts.joined()
    }

    private static func buildGPT2ByteMaps() -> ([UInt8: Character], [Character: UInt8]) {
        var bs: [Int] = []
        bs.append(contentsOf: Int(UInt8(ascii: "!"))...Int(UInt8(ascii: "~")))
        bs.append(contentsOf: 0xA1...0xAC)
        bs.append(contentsOf: 0xAE...0xFF)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var b2u: [UInt8: Character] = [:]
        var u2b: [Character: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            let ch = Character(UnicodeScalar(c)!)
            let ub = UInt8(b)
            b2u[ub] = ch
            u2b[ch] = ub
        }
        return (b2u, u2b)
    }

    private static func pretokenizeGPT4o(_ text: String) -> [String] {
        let scalars = Array(text.unicodeScalars)
        let n = scalars.count
        guard n > 0 else { return [] }

        func isMark(_ s: UnicodeScalar) -> Bool {
            switch s.properties.generalCategory {
            case .nonspacingMark, .spacingMark, .enclosingMark: return true
            default: return false
            }
        }
        func isLetter(_ idx: Int) -> Bool {
            switch scalars[idx].properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
                return true
            default:
                return false
            }
        }
        func isUpperM(_ idx: Int) -> Bool {
            switch scalars[idx].properties.generalCategory {
            case .uppercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
            default: return isMark(scalars[idx])
            }
        }
        func isLowerM(_ idx: Int) -> Bool {
            switch scalars[idx].properties.generalCategory {
            case .lowercaseLetter, .modifierLetter, .otherLetter: return true
            default: return isMark(scalars[idx])
            }
        }
        func isNumber(_ idx: Int) -> Bool {
            switch scalars[idx].properties.generalCategory {
            case .decimalNumber, .letterNumber, .otherNumber: return true
            default: return false
            }
        }
        func isWS(_ idx: Int) -> Bool {
            scalars[idx].properties.isWhitespace
        }

        var out: [String] = []
        var i = 0
        while i < n {
            let s = scalars[i]
            let hasPrefix = (s != "\r" && s != "\n") && !isLetter(i) && !isNumber(i)
            let j = hasPrefix ? (i + 1) : i
            if j < n && (isUpperM(j) || isLowerM(j)) {
                var bestEnd = -1
                var maxU = j
                while maxU < n && isUpperM(maxU) { maxU += 1 }
                for p in stride(from: maxU, through: j, by: -1) {
                    var q = p
                    while q < n && isLowerM(q) { q += 1 }
                    if q > p {
                        bestEnd = q
                        break
                    }
                }
                if bestEnd == -1 && maxU > j {
                    var q = maxU
                    while q < n && isLowerM(q) { q += 1 }
                    bestEnd = q
                }
                if bestEnd != -1 {
                    out.append(String(String.UnicodeScalarView(scalars[i..<bestEnd])))
                    i = bestEnd
                    continue
                }
            }
            if isNumber(i) {
                out.append(String(scalars[i]))
                i += 1
                continue
            }
            let j4 = (scalars[i] == " ") ? (i + 1) : i
            if j4 < n && !isWS(j4) && !isLetter(j4) && !isNumber(j4) {
                var k = j4
                while k < n && !isWS(k) && !isLetter(k) && !isNumber(k) { k += 1 }
                while k < n && (scalars[k] == "\r" || scalars[k] == "\n" || scalars[k] == "/") { k += 1 }
                out.append(String(String.UnicodeScalarView(scalars[i..<k])))
                i = k
                continue
            }
            if isWS(i) {
                var wEnd = i
                var lastNL = -1
                while wEnd < n && isWS(wEnd) {
                    if scalars[wEnd] == "\r" || scalars[wEnd] == "\n" { lastNL = wEnd }
                    wEnd += 1
                }
                if lastNL != -1 {
                    out.append(String(String.UnicodeScalarView(scalars[i...(lastNL)])))
                    i = lastNL + 1
                    continue
                }
                if wEnd < n && (wEnd - i) >= 2 {
                    out.append(String(String.UnicodeScalarView(scalars[i..<(wEnd - 1)])))
                    i = wEnd - 1
                    continue
                }
                out.append(String(String.UnicodeScalarView(scalars[i..<wEnd])))
                i = wEnd
                continue
            }
            out.append(String(scalars[i]))
            i += 1
        }
        return out
    }
}
