import Foundation

/// Reads ZIP archives with stored or deflated entries (the server's objects.zip, Python's zipfile /
/// shutil.make_archive). Inflate is a small pure-Swift implementation (after zlib's puff.c), so it runs and
/// is tested the same on iOS and Linux.
public struct ZipReader {
    public struct Entry {
        public let name: String
        let method: UInt16
        let compressedSize: Int
        let size: Int
        let localOffset: Int
    }

    public enum Failure: Error, LocalizedError {
        case notZip, unsupported(UInt16), corrupt

        public var errorDescription: String? {
            switch self {
            case .notZip: return "不是 zip 文件"
            case .unsupported(let m): return "不支持的压缩方式 \(m)"
            case .corrupt: return "zip 文件已损坏"
            }
        }
    }

    public let data: Data
    public let entries: [Entry]

    public init(data: Data) throws {
        self.data = data
        let b = [UInt8](data)
        func u16(_ o: Int) -> Int { Int(b[o]) | Int(b[o + 1]) << 8 }
        func u32(_ o: Int) -> Int { u16(o) | u16(o + 2) << 16 }
        guard b.count >= 22 else { throw Failure.notZip }
        var eocd = -1
        var i = b.count - 22
        while i >= max(0, b.count - 22 - 65535) {
            if u32(i) == 0x0605_4B50 { eocd = i; break }
            i -= 1
        }
        guard eocd >= 0 else { throw Failure.notZip }
        let n = u16(eocd + 10)
        var o = u32(eocd + 16)
        var list: [Entry] = []
        for _ in 0..<n {
            guard o + 46 <= b.count, u32(o) == 0x0201_4B50 else { throw Failure.corrupt }
            let method = UInt16(u16(o + 10))
            let csize = u32(o + 20), size = u32(o + 24)
            let nlen = u16(o + 28), elen = u16(o + 30), clen = u16(o + 32)
            let local = u32(o + 42)
            let name = String(decoding: b[(o + 46)..<(o + 46 + nlen)], as: UTF8.self)
            list.append(Entry(name: name, method: method, compressedSize: csize, size: size, localOffset: local))
            o += 46 + nlen + elen + clen
        }
        entries = list
    }

    public func entry(_ name: String) -> Entry? { entries.first { $0.name == name } }

    public func read(_ e: Entry) throws -> Data {
        let b = data
        let base = b.startIndex + e.localOffset
        guard e.localOffset + 30 <= b.count else { throw Failure.corrupt }
        let nlen = Int(b[base + 26]) | Int(b[base + 27]) << 8
        let elen = Int(b[base + 28]) | Int(b[base + 29]) << 8
        let start = base + 30 + nlen + elen
        guard start + e.compressedSize <= b.endIndex else { throw Failure.corrupt }
        let raw = b.subdata(in: start..<(start + e.compressedSize))
        switch e.method {
        case 0: return raw
        case 8:
            let out = try Inflate.inflate([UInt8](raw), expected: e.size)
            guard out.count == e.size else { throw Failure.corrupt }
            return Data(out)
        default: throw Failure.unsupported(e.method)
        }
    }

    /// Extracts every file entry under `dir` (names with ".." or absolute paths are skipped).
    public func extractAll(to dir: URL) throws {
        let fm = FileManager.default
        for e in entries where !e.name.hasSuffix("/") {
            if e.name.hasPrefix("/") || e.name.split(separator: "/").contains("..") { continue }
            let dest = dir.appendingPathComponent(e.name)
            try fm.createDirectory(at: dest.deletingLastPathComponent(), withIntermediateDirectories: true)
            try read(e).write(to: dest)
        }
    }
}

/// Raw DEFLATE (RFC 1951) decoder.
public enum Inflate {
    struct Huffman {
        var count = [Int](repeating: 0, count: 16)
        var symbol: [Int]

        init(lengths: [Int]) {
            symbol = [Int](repeating: 0, count: lengths.count)
            for l in lengths { count[l] += 1 }
            count[0] = 0
            var offs = [Int](repeating: 0, count: 16)
            for i in 1..<15 { offs[i + 1] = offs[i] + count[i] }
            for (s, l) in lengths.enumerated() where l != 0 {
                symbol[offs[l]] = s
                offs[l] += 1
            }
        }
    }

    struct Bits {
        let src: [UInt8]
        var pos = 0
        var buf = 0
        var cnt = 0

        mutating func bits(_ need: Int) throws -> Int {
            var v = buf
            while cnt < need {
                guard pos < src.count else { throw ZipReader.Failure.corrupt }
                v |= Int(src[pos]) << cnt
                pos += 1
                cnt += 8
            }
            buf = v >> need
            cnt -= need
            return v & ((1 << need) - 1)
        }

        mutating func decode(_ h: Huffman) throws -> Int {
            var code = 0, first = 0, index = 0
            for len in 1...15 {
                code |= try bits(1)
                let c = h.count[len]
                if code - c < first { return h.symbol[index + (code - first)] }
                index += c
                first += c
                first <<= 1
                code <<= 1
            }
            throw ZipReader.Failure.corrupt
        }
    }

    static let lbase = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
    static let lext = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
    static let dbase = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073,
                        4097, 6145, 8193, 12289, 16385, 24577]
    static let dext = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
    static let fixedLit = Huffman(lengths: (0..<288).map { $0 < 144 ? 8 : ($0 < 256 ? 9 : ($0 < 280 ? 7 : 8)) })
    static let fixedDist = Huffman(lengths: [Int](repeating: 5, count: 30))

    public static func inflate(_ src: [UInt8], expected: Int = 0) throws -> [UInt8] {
        var s = Bits(src: src)
        var out = [UInt8]()
        out.reserveCapacity(expected)
        var last = 0
        repeat {
            last = try s.bits(1)
            switch try s.bits(2) {
            case 0:
                s.buf = 0
                s.cnt = 0
                guard s.pos + 4 <= src.count else { throw ZipReader.Failure.corrupt }
                let len = Int(src[s.pos]) | Int(src[s.pos + 1]) << 8
                s.pos += 4
                guard s.pos + len <= src.count else { throw ZipReader.Failure.corrupt }
                out.append(contentsOf: src[s.pos..<(s.pos + len)])
                s.pos += len
            case 1:
                try codes(&s, &out, fixedLit, fixedDist)
            case 2:
                let nlen = try s.bits(5) + 257, ndist = try s.bits(5) + 1, ncode = try s.bits(4) + 4
                let order = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
                var lengths = [Int](repeating: 0, count: 19)
                for i in 0..<ncode { lengths[order[i]] = try s.bits(3) }
                let lencode = Huffman(lengths: lengths)
                var lens = [Int]()
                while lens.count < nlen + ndist {
                    let sym = try s.decode(lencode)
                    if sym < 16 {
                        lens.append(sym)
                    } else {
                        var rep = 0, val = 0
                        if sym == 16 {
                            guard let p = lens.last else { throw ZipReader.Failure.corrupt }
                            val = p
                            rep = 3 + (try s.bits(2))
                        } else if sym == 17 {
                            rep = 3 + (try s.bits(3))
                        } else {
                            rep = 11 + (try s.bits(7))
                        }
                        lens += [Int](repeating: val, count: rep)
                    }
                }
                guard lens.count == nlen + ndist else { throw ZipReader.Failure.corrupt }
                try codes(&s, &out, Huffman(lengths: Array(lens[0..<nlen])), Huffman(lengths: Array(lens[nlen...])))
            default:
                throw ZipReader.Failure.corrupt
            }
        } while last == 0
        return out
    }

    static func codes(_ s: inout Bits, _ out: inout [UInt8], _ lit: Huffman, _ dist: Huffman) throws {
        while true {
            var sym = try s.decode(lit)
            if sym < 256 {
                out.append(UInt8(sym))
            } else if sym == 256 {
                return
            } else {
                sym -= 257
                guard sym < 29 else { throw ZipReader.Failure.corrupt }
                let len = lbase[sym] + (try s.bits(lext[sym]))
                let ds = try s.decode(dist)
                guard ds < 30 else { throw ZipReader.Failure.corrupt }
                let d = dbase[ds] + (try s.bits(dext[ds]))
                guard d <= out.count else { throw ZipReader.Failure.corrupt }
                let start = out.count - d
                for k in 0..<len { out.append(out[start + k]) }
            }
        }
    }
}
