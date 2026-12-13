import Foundation
import XCTest
@testable import Recon3DCore

final class ChecksumTests: XCTestCase {
    func testKnownValues() {
        XCTAssertEqual(CRC32.checksum(Data("123456789".utf8)), 0xCBF4_3926)
        XCTAssertEqual(Adler32.checksum(Data("Wikipedia".utf8)), 0x11E6_0398)
        var s = SHA256Stream()
        s.update(Data("abc".utf8))
        XCTAssertEqual(s.finalizeHex(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        var e = SHA256Stream()
        XCTAssertEqual(e.finalizeHex(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
    }

    func testFileHashAcrossChunks() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("r3d-hash-\(UUID().uuidString)")
        let data = Data((0..<(9 << 20)).map { UInt8(truncatingIfNeeded: $0 &* 31) })
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        var one = SHA256Stream()
        one.update(data)
        XCTAssertEqual(try FileHash.sha256Hex(of: url), one.finalizeHex())
    }
}

final class InflateTests: XCTestCase {
    let text = Data(Array(repeating: Array("Recon3D objects table ".utf8), count: 40).flatMap { $0 } + Array(repeating: (0..<256).map { UInt8($0) }, count: 3).flatMap { $0 })

    func testDynamicBlocksFromZlib() throws {
        let raw = [UInt8](Data(base64Encoded: "C0pNzs8zdlHIT8pKTS4pVihJTMpJVQgaFR0VHRWlgSgDIxMzCysbOwcnFzcPLx+/gKCQsIiomLiEpJS0jKycvIKikrKKqpq6hqaWto6unr6BoZGxiamZuYWllbWNrZ29g6OTs4urm7uHp5e3j6+ff0BgUHBIaFh4RGRUdExsXHxCYlJySmpaekZmVnZObl5+QWFRcUlpWXlFZVV1TW1dfUNjU3NLa1t7R2dXd09vX/+EiZMmT5k6bfqMmbNmz5k7b/6ChYsWL1m6bPmKlatWr1m7bv2GjZs2b9m6bfuOnbt279m7b/+Bg4cOHzl67PiJk6dOnzl77vyFi5cuX7l67fqNm7du37l77/6Dh48eP3n67PmLl69ev3n77v2Hj58+f/n67fuPn79+//n77/+o/0e2/wE=")!)
        XCTAssertEqual(Data(try Inflate.inflate(raw)), text)
    }

    func testFixedBlocksFromZlib() throws {
        let raw = [UInt8](Data(base64Encoded: "y0jNyclXyEAiy/OLclIA")!)
        XCTAssertEqual(String(decoding: try Inflate.inflate(raw), as: UTF8.self), "hello hello hello world")
    }

    func testStoredBlocksOfOurZlib() throws {
        let z = Zlib.compress(text)
        XCTAssertEqual(z[0], 0x78)
        XCTAssertEqual((Int(z[0]) << 8 | Int(z[1])) % 31, 0)
        let body = [UInt8](z[2..<(z.count - 4)])
        XCTAssertEqual(Data(try Inflate.inflate(body)), text)
        let a = Adler32.checksum(text)
        XCTAssertEqual(Array(z.suffix(4)), [UInt8(a >> 24), UInt8((a >> 16) & 0xFF), UInt8((a >> 8) & 0xFF), UInt8(a & 0xFF)])
    }
}

/// Decodes our own single-channel PNGs (filters 0 / 2) back to samples.
func decodePNG(_ png: Data) throws -> (w: Int, h: Int, depth: Int, samples: [Int]) {
    let b = [UInt8](png)
    XCTAssertEqual(Array(b[0..<8]), [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
    var o = 8
    var w = 0, h = 0, depth = 0
    var idat = [UInt8]()
    while o < b.count {
        let len = Int(b[o]) << 24 | Int(b[o + 1]) << 16 | Int(b[o + 2]) << 8 | Int(b[o + 3])
        let type = String(decoding: b[(o + 4)..<(o + 8)], as: UTF8.self)
        let body = Array(b[(o + 8)..<(o + 8 + len)])
        let crc = UInt32(b[o + 8 + len]) << 24 | UInt32(b[o + 9 + len]) << 16 | UInt32(b[o + 10 + len]) << 8 | UInt32(b[o + 11 + len])
        XCTAssertEqual(crc, CRC32.checksum(Data(b[(o + 4)..<(o + 8 + len)])))
        if type == "IHDR" {
            w = Int(body[0]) << 24 | Int(body[1]) << 16 | Int(body[2]) << 8 | Int(body[3])
            h = Int(body[4]) << 24 | Int(body[5]) << 16 | Int(body[6]) << 8 | Int(body[7])
            depth = Int(body[8])
            XCTAssertEqual(body[9], 0)
        } else if type == "IDAT" {
            idat += body
        }
        o += 12 + len
    }
    let raw = try Inflate.inflate(Array(idat[2..<(idat.count - 4)]))
    let bpp = depth / 8, rowLen = 1 + w * bpp
    XCTAssertEqual(raw.count, h * rowLen)
    var rows = [[UInt8]]()
    for y in 0..<h {
        var row = Array(raw[(y * rowLen + 1)..<((y + 1) * rowLen)])
        if raw[y * rowLen] == 2 { for i in row.indices { row[i] = row[i] &+ rows[y - 1][i] } } else { XCTAssertEqual(raw[y * rowLen], 0) }
        rows.append(row)
    }
    let samples = rows.flatMap { r in stride(from: 0, to: r.count, by: bpp).map { bpp == 2 ? Int(r[$0]) << 8 | Int(r[$0 + 1]) : Int(r[$0]) } }
    return (w, h, depth, samples)
}

final class PNGTests: XCTestCase {
    func testGray16Roundtrip() throws {
        let w = 7, h = 5
        let px = (0..<(w * h)).map { UInt16(($0 * 2311) % 65536) }
        let d = try decodePNG(PNG.gray16(width: w, height: h, pixels: px))
        XCTAssertEqual(d.w, w); XCTAssertEqual(d.h, h); XCTAssertEqual(d.depth, 16)
        XCTAssertEqual(d.samples, px.map(Int.init))
    }

    func testGray8Roundtrip() throws {
        let px: [UInt8] = [0, 127, 255, 255, 0, 127]
        let d = try decodePNG(PNG.gray8(width: 3, height: 2, pixels: px))
        XCTAssertEqual(d.samples, px.map(Int.init))
        XCTAssertEqual(d.depth, 8)
    }
}

final class ZipTests: XCTestCase {
    func testWriteThenRead() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("r3d-\(UUID().uuidString).zip")
        defer { try? FileManager.default.removeItem(at: url) }
        let z = try ZipWriter(url: url)
        try z.add(name: "manifest.json", data: Data("{}".utf8))
        try z.add(name: "images/000001.jpg", data: Data(repeating: 7, count: 1000))
        try z.add(name: "empty.txt", data: Data())
        try z.finish()
        let r = try ZipReader(data: Data(contentsOf: url))
        XCTAssertEqual(r.entries.map(\.name), ["manifest.json", "images/000001.jpg", "empty.txt"])
        XCTAssertEqual(try r.read(r.entry("images/000001.jpg")!), Data(repeating: 7, count: 1000))
        XCTAssertEqual(try r.read(r.entry("empty.txt")!), Data())
    }
}

final class CaptureTests: XCTestCase {
    func pose(x: Double, yawDeg: Double = 0) -> Pose {
        let a = yawDeg * .pi / 180
        // rotation about +Y, column-major
        return Pose(columnMajor: [cos(a), 0, -sin(a), 0, 0, 1, 0, 0, sin(a), 0, cos(a), 0, x, 0, 0, 1])
    }

    func testKeyframeSelector() {
        var s = KeyframeSelector()
        XCTAssertTrue(s.offer(pose: pose(x: 0), t: 0))
        XCTAssertFalse(s.offer(pose: pose(x: 0.03), t: 0.1))
        XCTAssertTrue(s.offer(pose: pose(x: 0.06), t: 0.2))  // moved 6 cm
        XCTAssertFalse(s.offer(pose: pose(x: 0.06, yawDeg: 4), t: 0.3))
        XCTAssertTrue(s.offer(pose: pose(x: 0.06, yawDeg: 6), t: 0.4))  // turned 6 deg
        XCTAssertTrue(s.offer(pose: pose(x: 0.06, yawDeg: 6), t: 1.5))  // 1.1 s gap
    }

    func testIntrinsics() {
        let k = Intrinsics(fx: 1338.19, fy: 1338.19, cx: 957.72, cy: 728.94).scaled(from: (1920, 1440), to: (1536, 1152))
        XCTAssertEqual(k.fx, 1070.552, accuracy: 1e-3)
        XCTAssertEqual(k.cx, (957.72 + 0.5) * 0.8 - 0.5, accuracy: 1e-9)
        let m = Intrinsics.median([Intrinsics(fx: 1, fy: 1, cx: 1, cy: 1), Intrinsics(fx: 3, fy: 3, cx: 3, cy: 3), Intrinsics(fx: 2, fy: 9, cx: 2, cy: 2)])!
        XCTAssertEqual(m, Intrinsics(fx: 2, fy: 3, cx: 2, cy: 2))
    }

    func testDepthAndConfidence() {
        XCTAssertEqual(DepthMap.millimetres([1.2345, 0, -1, .nan, 70]), [1235, 0, 0, 0, 0])
        XCTAssertEqual(ConfidenceMap.encode([0, 1, 2]), [0, 127, 255])
    }

    func testCaptureWriterPackage() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("r3d-cap-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let w = try CaptureWriter(dir: tmp.appendingPathComponent("stage"), imageSize: (64, 48), depthSize: (4, 3))
        for i in 0..<3 {
            try w.addFrame(tNs: 5_000_000_000 + Int64(i) * 100_000_000, jpeg: Data([0xFF, 0xD8, UInt8(i)]),
                           depthMM: i == 1 ? nil : [UInt16](repeating: 1500, count: 12), confidence: i == 1 ? nil : [UInt8](repeating: 2, count: 12),
                           pose: pose(x: Double(i) * 0.1), intrinsics: Intrinsics(fx: 50 + Double(i), fy: 50, cx: 32, cy: 24))
        }
        let zip = tmp.appendingPathComponent("c.zip")
        let s = try w.finish(zipURL: zip, captureId: "cap", roomId: "room", device: "test")
        XCTAssertEqual(s, CaptureWriter.Stats(frames: 3, withDepth: 2, durationS: 0.2, pathM: 0.2))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmp.appendingPathComponent("stage").path))
        let r = try ZipReader(data: Data(contentsOf: zip))
        XCTAssertEqual(r.entries.map(\.name), ["manifest.json", "frames.jsonl", "images/000001.jpg", "depth/000001.png", "conf/000001.png",
                                              "images/000002.jpg", "images/000003.jpg", "depth/000003.png", "conf/000003.png"])
        let man = try JSONSerialization.jsonObject(with: r.read(r.entry("manifest.json")!)) as! [String: Any]
        XCTAssertEqual(man["format_version"] as? Int, 2)
        XCTAssertEqual(man["frame_count"] as? Int, 3)
        XCTAssertEqual(man["depth_width"] as? Int, 4)
        let lines = String(decoding: try r.read(r.entry("frames.jsonl")!), as: UTF8.self).split(separator: "\n")
        XCTAssertEqual(lines.count, 3)
        let f1 = try JSONSerialization.jsonObject(with: Data(lines[0].utf8)) as! [String: Any]
        let f2 = try JSONSerialization.jsonObject(with: Data(lines[1].utf8)) as! [String: Any]
        XCTAssertEqual(f1["depth_kind"] as? String, "lidar")
        XCTAssertEqual(f1["confidence"] as? String, "conf/000001.png")
        XCTAssertEqual((f1["fx"] as? NSNumber)?.doubleValue, 51)  // median over the capture
        XCTAssertEqual((f1["t_ns"] as? NSNumber)?.int64Value, 0)
        XCTAssertTrue(f2["depth"] is NSNull)
        XCTAssertNil(f2["depth_kind"])
        XCTAssertEqual((f2["pose"] as? [NSNumber])?.map(\.doubleValue)[12], 0.1)
        let d = try decodePNG(r.read(r.entry("depth/000003.png")!))
        XCTAssertEqual(d.samples, [Int](repeating: 1500, count: 12))
        let c = try decodePNG(r.read(r.entry("conf/000003.png")!))
        XCTAssertEqual(c.samples, [Int](repeating: 255, count: 12))
    }

    func testHomeViewAndObjects() throws {
        let h = HomeView.from(poses: [pose(x: 0), pose(x: 2)])!
        XCTAssertEqual(h.x, 1)
        XCTAssertEqual(h.lz, -1)
        XCTAssertEqual(h.query, "&home=1.0000,0.0000,0.0000&look=-0.0000,-0.0000,-1.0000")
        let t = try ObjectsTable.parse(Data(#"{"version":3,"objects":[{"id":9,"label":"wall","label_zh":"墙","level":"structure","center":[0,0,0]},{"id":4,"label":"chair","label_zh":"椅子","level":"furniture","center":[1,2,3],"size":[0.5,0.5,1],"views":3,"gaussian_count":10}]}"#.utf8))
        XCTAssertEqual(t.sorted.map(\.id), [4, 9])
        XCTAssertEqual(t.sorted.first?.name, "椅子")
    }

    func testBaseURL() {
        XCTAssertEqual(ApiClient.baseURL(from: " 100.1.2.3:8765/ ")?.absoluteString, "http://100.1.2.3:8765")
        XCTAssertEqual(ApiClient.baseURL(from: "https://x.y")?.absoluteString, "https://x.y")
        XCTAssertNil(ApiClient.baseURL(from: ""))
    }
}
