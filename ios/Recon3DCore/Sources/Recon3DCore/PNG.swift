import Foundation
#if canImport(Compression)
import Compression
#endif

/// zlib streams (RFC 1950) for PNG IDAT. On Apple platforms the payload is real DEFLATE from the
/// Compression framework (raw deflate + our zlib header / Adler-32); elsewhere (Linux tests) it falls back
/// to stored blocks, which every inflater reads too.
public enum Zlib {
    public static func compress(_ data: Data) -> Data {
        var out = Data([0x78, 0x01])  // CM 8 / 32K window, FLEVEL 0, FCHECK so the header % 31 == 0
        #if canImport(Compression)
        if let deflated = rawDeflate(data) {
            out.append(deflated)
        } else {
            out.append(storedBlocks(data))
        }
        #else
        out.append(storedBlocks(data))
        #endif
        let a = Adler32.checksum(data)
        out.append(contentsOf: [UInt8(a >> 24), UInt8((a >> 16) & 0xFF), UInt8((a >> 8) & 0xFF), UInt8(a & 0xFF)])
        return out
    }

    static func storedBlocks(_ data: Data) -> Data {
        var out = Data()
        var off = 0
        repeat {
            let n = min(65535, data.count - off)
            let last: UInt8 = off + n >= data.count ? 1 : 0
            out.append(last)
            out.append(contentsOf: [UInt8(n & 0xFF), UInt8(n >> 8), UInt8(~n & 0xFF), UInt8((~n >> 8) & 0xFF)])
            out.append(data.subdata(in: data.startIndex + off ..< data.startIndex + off + n))
            off += n
        } while off < data.count
        return out
    }

    #if canImport(Compression)
    /// COMPRESSION_ZLIB is raw DEFLATE (RFC 1951) without the zlib wrapper.
    static func rawDeflate(_ data: Data) -> Data? {
        if data.isEmpty { return nil }
        let cap = data.count + data.count / 10 + 1024
        var dst = Data(count: cap)
        let n = dst.withUnsafeMutableBytes { d -> Int in
            data.withUnsafeBytes { s -> Int in
                compression_encode_buffer(d.bindMemory(to: UInt8.self).baseAddress!, cap,
                                          s.bindMemory(to: UInt8.self).baseAddress!, data.count, nil, COMPRESSION_ZLIB)
            }
        }
        guard n > 0 else { return nil }
        dst.count = n
        return dst
    }
    #endif
}

/// Minimal PNG encoder for single-channel images: 16-bit depth (millimetres) and 8-bit confidence.
/// Rows use the Up filter (adjacent depth rows are similar, so they compress well).
public enum PNG {
    /// 16-bit greyscale; `pixels` row-major, width * height values.
    public static func gray16(width: Int, height: Int, pixels: [UInt16]) -> Data {
        precondition(pixels.count == width * height, "pixel count != width * height")
        var raw = [UInt8](repeating: 0, count: height * (1 + 2 * width))
        let stride = 1 + 2 * width
        for y in 0..<height {
            let o = y * stride
            raw[o] = y == 0 ? 0 : 2
            for x in 0..<width {
                let v = pixels[y * width + x]
                var hi = UInt8(v >> 8), lo = UInt8(v & 0xFF)
                if y > 0 {
                    let p = pixels[(y - 1) * width + x]
                    hi = hi &- UInt8(p >> 8)
                    lo = lo &- UInt8(p & 0xFF)
                }
                raw[o + 1 + 2 * x] = hi
                raw[o + 2 + 2 * x] = lo
            }
        }
        return encode(width: width, height: height, bitDepth: 16, filtered: Data(raw))
    }

    /// 8-bit greyscale; `pixels` row-major, width * height values.
    public static func gray8(width: Int, height: Int, pixels: [UInt8]) -> Data {
        precondition(pixels.count == width * height, "pixel count != width * height")
        var raw = [UInt8](repeating: 0, count: height * (1 + width))
        for y in 0..<height {
            let o = y * (1 + width)
            raw[o] = y == 0 ? 0 : 2
            for x in 0..<width {
                let v = pixels[y * width + x]
                raw[o + 1 + x] = y > 0 ? v &- pixels[(y - 1) * width + x] : v
            }
        }
        return encode(width: width, height: height, bitDepth: 8, filtered: Data(raw))
    }

    private static func encode(width: Int, height: Int, bitDepth: UInt8, filtered: Data) -> Data {
        var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
        var ihdr = Data()
        ihdr.appendBE32(UInt32(width))
        ihdr.appendBE32(UInt32(height))
        ihdr.append(contentsOf: [bitDepth, 0, 0, 0, 0])  // greyscale, deflate, adaptive filtering, no interlace
        chunk(&png, "IHDR", ihdr)
        chunk(&png, "IDAT", Zlib.compress(filtered))
        chunk(&png, "IEND", Data())
        return png
    }

    private static func chunk(_ png: inout Data, _ type: String, _ body: Data) {
        png.appendBE32(UInt32(body.count))
        let t = Data(type.utf8)
        png.append(t)
        png.append(body)
        var c = CRC32()
        c.update(t)
        c.update(body)
        png.appendBE32(c.value)
    }
}

extension Data {
    mutating func appendBE32(_ v: UInt32) {
        append(contentsOf: [UInt8(v >> 24), UInt8((v >> 16) & 0xFF), UInt8((v >> 8) & 0xFF), UInt8(v & 0xFF)])
    }

    mutating func appendLE16(_ v: UInt16) {
        append(contentsOf: [UInt8(v & 0xFF), UInt8(v >> 8)])
    }

    mutating func appendLE32(_ v: UInt32) {
        append(contentsOf: [UInt8(v & 0xFF), UInt8((v >> 8) & 0xFF), UInt8((v >> 16) & 0xFF), UInt8(v >> 24)])
    }
}
