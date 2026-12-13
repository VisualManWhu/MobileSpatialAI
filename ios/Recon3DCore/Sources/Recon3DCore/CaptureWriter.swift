import Foundation

/// Writes a capture package (docs/capture-format.md, format v2, depth_kind "lidar"): frames are staged in a
/// directory, `finish` writes manifest.json and frames.jsonl (one median intrinsics set for all frames) and
/// zips the lot. The server then applies its LiDAR training settings (config.LIDAR_OVERRIDES) and the
/// two-step object recognition, as for the I0 Stray Scanner captures.
public final class CaptureWriter {
    public struct Stats: Equatable {
        public var frames: Int
        public var withDepth: Int
        public var durationS: Double
        public var pathM: Double
    }

    private struct Record {
        let index: Int
        let tNs: Int64
        let pose: Pose
        let intrinsics: Intrinsics
        let hasDepth: Bool
        let hasConfidence: Bool
    }

    public let dir: URL
    public let imageSize: (w: Int, h: Int)
    public let depthSize: (w: Int, h: Int)
    private var records: [Record] = []
    private var t0: Int64?

    public init(dir: URL, imageSize: (w: Int, h: Int), depthSize: (w: Int, h: Int)) throws {
        self.dir = dir
        self.imageSize = imageSize
        self.depthSize = depthSize
        let fm = FileManager.default
        for sub in ["images", "depth", "conf"] {
            try fm.createDirectory(at: dir.appendingPathComponent(sub), withIntermediateDirectories: true)
        }
    }

    public var count: Int { records.count }

    /// One keyframe. `tNs`: capture time in ns (any origin); `intrinsics` for the JPEG's resolution;
    /// `depthMM` / `confidence` (ARKit 0/1/2 levels) at depthSize, row-major.
    public func addFrame(tNs: Int64, jpeg: Data, depthMM: [UInt16]?, confidence: [UInt8]?, pose: Pose,
                         intrinsics: Intrinsics) throws {
        let index = records.count + 1
        let name = String(format: "%06d", index)
        try jpeg.write(to: dir.appendingPathComponent("images/\(name).jpg"))
        if let d = depthMM {
            precondition(d.count == depthSize.w * depthSize.h, "depth size")
            try PNG.gray16(width: depthSize.w, height: depthSize.h, pixels: d).write(to: dir.appendingPathComponent("depth/\(name).png"))
        }
        if let c = confidence, depthMM != nil {
            precondition(c.count == depthSize.w * depthSize.h, "confidence size")
            try PNG.gray8(width: depthSize.w, height: depthSize.h, pixels: ConfidenceMap.encode(c))
                .write(to: dir.appendingPathComponent("conf/\(name).png"))
        }
        if t0 == nil { t0 = tNs }
        records.append(Record(index: index, tNs: tNs - (t0 ?? tNs), pose: pose, intrinsics: intrinsics,
                              hasDepth: depthMM != nil, hasConfidence: confidence != nil && depthMM != nil))
    }

    public var stats: Stats {
        var path = 0.0
        for i in records.indices.dropFirst() { path += records[i].pose.distance(to: records[i - 1].pose) }
        return Stats(frames: records.count, withDepth: records.filter(\.hasDepth).count,
                     durationS: Double(records.last?.tNs ?? 0) / 1e9, pathM: path)
    }

    /// The frames.jsonl lines (median intrinsics on every frame).
    public func framesJSONL() throws -> Data {
        guard let k = Intrinsics.median(records.map(\.intrinsics)) else { return Data() }
        var out = Data()
        for r in records {
            let name = String(format: "%06d", r.index)
            var obj: [String: Any] = [
                "index": r.index, "t_ns": r.tNs, "image": "images/\(name).jpg",
                "pose": r.pose.m, "fx": k.fx, "fy": k.fy, "cx": k.cx, "cy": k.cy,
            ]
            if r.hasDepth {
                obj["depth"] = "depth/\(name).png"
                obj["depth_kind"] = "lidar"
                obj["confidence"] = r.hasConfidence ? "conf/\(name).png" : NSNull()
            } else {
                obj["depth"] = NSNull()
                obj["confidence"] = NSNull()
            }
            out.append(try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]))
            out.append(0x0A)
        }
        return out
    }

    /// Writes manifest.json and frames.jsonl, zips the staging directory into `zipURL` (entries in
    /// manifest, frames, then per-frame order) and removes the staging directory.
    public func finish(zipURL: URL, captureId: String, roomId: String, device: String, createdAt: Date = Date()) throws -> Stats {
        guard !records.isEmpty else { throw CaptureError.empty }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        let manifest: [String: Any] = [
            "format_version": 2, "capture_id": captureId, "room_id": roomId, "kind": "model", "device": device,
            "created_at": iso.string(from: createdAt),
            "image_width": imageSize.w, "image_height": imageSize.h,
            "depth_width": depthSize.w, "depth_height": depthSize.h, "frame_count": records.count,
        ]
        let zip = try ZipWriter(url: zipURL)
        try zip.add(name: "manifest.json", data: try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys]))
        try zip.add(name: "frames.jsonl", data: try framesJSONL())
        for r in records {
            let name = String(format: "%06d", r.index)
            try zip.addFile(name: "images/\(name).jpg", url: dir.appendingPathComponent("images/\(name).jpg"))
            if r.hasDepth { try zip.addFile(name: "depth/\(name).png", url: dir.appendingPathComponent("depth/\(name).png")) }
            if r.hasConfidence { try zip.addFile(name: "conf/\(name).png", url: dir.appendingPathComponent("conf/\(name).png")) }
        }
        try zip.finish()
        let s = stats
        try? FileManager.default.removeItem(at: dir)
        return s
    }
}

public enum CaptureError: Error, LocalizedError {
    case empty

    public var errorDescription: String? {
        switch self {
        case .empty: return "没有拍到关键帧"
        }
    }
}
