// r3d-pack: the app's capture and upload path without an iPhone, for checking it against a real server.
//
//   r3d-pack pack <dump dir> <out.zip>        dump dir: frames.json + files (see below), every recorded frame
//   r3d-pack upload <server> <capture.zip> [fast|precise]
//   r3d-pack status <server> <job id>
//   r3d-pack fetch <server> <job id> <dir>  downloads scene.splat / scene.spz / objects.zip and unpacks the objects
//
// frames.json: [{"t_ns": Int, "pose": [16 col-major, OpenGL world_from_camera], "fx","fy","cx","cy" (for the
// JPEG), "image": "x.jpg", "depth": "x.u16" (little-endian mm, depth_w*depth_h) or null,
// "confidence": "x.u8" (ARKit 0/1/2) or null}], plus "image_w","image_h","depth_w","depth_h" at the top:
// {"image_w":1536,"image_h":1152,"depth_w":256,"depth_h":192,"frames":[...]}.
// Keyframes are chosen with the app's KeyframeSelector, so the dump holds all frames as recorded.
import Foundation
import Recon3DCore

func fail(_ s: String) -> Never {
    FileHandle.standardError.write(Data((s + "\n").utf8))
    exit(1)
}

func readLE<T: FixedWidthInteger>(_ url: URL, _: T.Type) throws -> [T] {
    let d = try Data(contentsOf: url)
    return d.withUnsafeBytes { raw in (0..<(d.count / MemoryLayout<T>.size)).map { T(littleEndian: raw.load(fromByteOffset: $0 * MemoryLayout<T>.size, as: T.self)) } }
}

func pack(_ dir: URL, _ out: URL) throws {
    let doc = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("frames.json"))) as! [String: Any]
    let iw = doc["image_w"] as! Int, ih = doc["image_h"] as! Int, dw = doc["depth_w"] as! Int, dh = doc["depth_h"] as! Int
    let frames = doc["frames"] as! [[String: Any]]
    let stage = out.deletingPathExtension().appendingPathExtension("staging")
    try? FileManager.default.removeItem(at: stage)
    let w = try CaptureWriter(dir: stage, imageSize: (iw, ih), depthSize: (dw, dh))
    var sel = KeyframeSelector()
    for f in frames {
        let t = (f["t_ns"] as! NSNumber).int64Value
        let pose = Pose(columnMajor: (f["pose"] as! [NSNumber]).map(\.doubleValue))
        guard sel.offer(pose: pose, t: Double(t) / 1e9) else { continue }
        let k = Intrinsics(fx: (f["fx"] as! NSNumber).doubleValue, fy: (f["fy"] as! NSNumber).doubleValue,
                           cx: (f["cx"] as! NSNumber).doubleValue, cy: (f["cy"] as! NSNumber).doubleValue)
        let depth = try (f["depth"] as? String).map { try readLE(dir.appendingPathComponent($0), UInt16.self) }
        let conf = try (f["confidence"] as? String).map { [UInt8](try Data(contentsOf: dir.appendingPathComponent($0))) }
        try w.addFrame(tNs: t, jpeg: try Data(contentsOf: dir.appendingPathComponent(f["image"] as! String)),
                       depthMM: depth, confidence: conf, pose: pose, intrinsics: k)
    }
    let s = try w.finish(zipURL: out, captureId: "ios-\(Int(Date().timeIntervalSince1970))", roomId: dir.lastPathComponent,
                         device: "r3d-pack (Linux)")
    print("{\"recorded\": \(frames.count), \"keyframes\": \(s.frames), \"with_depth\": \(s.withDepth), \"duration_s\": \(s.durationS), \"path_m\": \(s.pathM)}")
}

func run(_ body: @escaping () async throws -> Void) {
    let sem = DispatchSemaphore(value: 0)
    Task {
        do { try await body() } catch { fail("error: \(error.localizedDescription) \(error)") }
        sem.signal()
    }
    sem.wait()
}

let args = CommandLine.arguments
guard args.count >= 2 else { fail("usage: r3d-pack pack|upload|status ...") }
switch args[1] {
case "pack":
    guard args.count == 4 else { fail("r3d-pack pack <dump dir> <out.zip>") }
    do { try pack(URL(fileURLWithPath: args[2]), URL(fileURLWithPath: args[3])) } catch { fail("\(error)") }
case "upload":
    guard args.count >= 4, let base = ApiClient.baseURL(from: args[2]) else { fail("r3d-pack upload <server> <capture.zip> [mode]") }
    let api = ApiClient(base: base)
    let file = URL(fileURLWithPath: args[3])
    run {
        let h = try await api.health()
        print("server \(h.version) \(h.gpu) \(h.profile)")
        let sha = try FileHash.sha256Hex(of: file)
        var last = -1
        let job = try await api.upload(file: file, sha256: sha, mode: args.count > 4 ? args[4] : "precise", uploadId: nil,
                                       onStarted: { print("upload \($0)") },
                                       progress: { r, t in
                                           let p = Int(Double(r) / Double(t) * 10)
                                           if p != last { last = p; print("  \(p * 10)%") }
                                       })
        print("job \(job)")
    }
case "status":
    guard args.count == 4, let base = ApiClient.baseURL(from: args[2]) else { fail("r3d-pack status <server> <job id>") }
    run {
        let s = try await ApiClient(base: base).job(args[3])
        print("\(s.state) \(s.progress) \(s.message) objects=\(s.objects?.state ?? "-") \(s.objects?.count ?? 0)")
    }
case "fetch":
    guard args.count == 5, let base = ApiClient.baseURL(from: args[2]) else { fail("r3d-pack fetch <server> <job id> <dir>") }
    let api = ApiClient(base: base)
    let dir = URL(fileURLWithPath: args[4])
    run {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for name in ["scene.splat", "scene.spz", "objects.zip"] {
            let ok = try await api.download(args[3], name, to: dir.appendingPathComponent(name))
            let size = (try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(name).path)[.size] as? NSNumber)?.intValue ?? 0
            print("\(name): \(ok ? "\(size) bytes" : "404")")
        }
        let zip = try ZipReader(data: Data(contentsOf: dir.appendingPathComponent("objects.zip")))
        try zip.extractAll(to: dir.appendingPathComponent("objects"))
        let table = try ObjectsTable.parse(Data(contentsOf: dir.appendingPathComponent("objects/objects.json")))
        let bin = try Data(contentsOf: dir.appendingPathComponent("objects/objects.bin"))
        let splat = (try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("scene.splat").path)[.size] as! NSNumber).intValue
        print("objects: \(table.objects.count) records (\(table.objects.filter { !$0.isStructure }.count) objects), objects.bin \(bin.count / 2) ids for \(splat / 32) splats")
        print("first: \(table.sorted.prefix(5).map { "\($0.name)#\($0.id)" }.joined(separator: ", "))")
        if let js = table.sorted.first?.flyToJS { print(js) }
    }
default:
    fail("unknown command \(args[1])")
}
