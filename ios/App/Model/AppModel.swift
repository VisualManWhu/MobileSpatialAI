import Foundation
import Recon3DCore
import SwiftUI
import UIKit

/// Files live in the app's Documents folder (visible in the Files app: "On My iPhone > Recon3D"):
///   captures/<id>.zip        capture packages
///   rooms/<id>/              scene.splat, scene.spz, objects/ (downloaded results)
///   rooms.json               the room list
enum Storage {
    static var docs: URL { FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0] }
    static func stagingDir(_ id: String) -> URL { docs.appendingPathComponent("staging/\(id)") }
    static func captureZip(_ id: String) -> URL {
        let d = docs.appendingPathComponent("captures")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d.appendingPathComponent("\(id).zip")
    }
    static func roomDir(_ id: String) -> URL {
        let d = docs.appendingPathComponent("rooms/\(id)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }
    static var roomsFile: URL { docs.appendingPathComponent("rooms.json") }

    /// e.g. "iPhone17,1 (Version 18.2 (Build 22C152), ARKit LiDAR)"; no UIKit, so callable from any queue.
    static var deviceName: String {
        var u = utsname()
        uname(&u)
        let machine = withUnsafeBytes(of: &u.machine) { raw in
            String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
        }
        return "\(machine) (\(ProcessInfo.processInfo.operatingSystemVersionString), ARKit LiDAR)"
    }
}

/// One capture and its server job.
struct Room: Codable, Identifiable, Equatable {
    var id: String  // capture id
    var name: String
    var createdAt: Date
    var frames: Int
    var durationS: Double
    var pathM: Double
    var zipBytes: Int64
    var mode: String = "precise"
    var uploadId: String?
    var jobId: String?
    var uploadProgress: Double?  // 0..1 while uploading
    var jobState: String?
    var jobProgress: Double = 0
    var jobMessage: String = ""
    var objectsState: String?
    var objectsProgress: Double = 0
    var objectsMessage: String = ""
    var objectsCount: Int = 0
    var objectsUpdatedAt: Double = 0
    var hasScene = false
    var hasSpz = false
    var objectsDownloadedAt: Double = 0
    var home: HomeView?
    var error: String?

    var zipURL: URL { Storage.captureZip(id) }
    var dir: URL { Storage.roomDir(id) }
    var sceneURL: URL { dir.appendingPathComponent("scene.splat") }
    var spzURL: URL { dir.appendingPathComponent("scene.spz") }
    var objectsDir: URL { dir.appendingPathComponent("objects") }

    var statusText: String {
        if let e = error { return e }
        if let p = uploadProgress { return String(format: "上传中 %.0f%%", p * 100) }
        guard jobId != nil else { return "未上传" }
        switch jobState {
        case "done":
            switch objectsState {
            case "queued", "running": return String(format: "%@ %.0f%%", objectsMessage.isEmpty ? "识别物体" : objectsMessage, objectsProgress * 100)
            case "done": return "完成 · \(objectsCount) 个物体"
            case "failed": return "重建完成；物体识别失败：\(objectsMessage)"
            default: return "重建完成"
            }
        case "failed": return "失败：\(jobMessage)"
        case nil: return "已上传"
        default: return String(format: "%@ %.0f%%", jobMessage, jobProgress * 100)
        }
    }

    var isActive: Bool {
        guard jobId != nil, error == nil else { return false }
        if jobState != "done" && jobState != "failed" { return true }
        return objectsState == "queued" || objectsState == "running"
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var rooms: [Room] = []
    @Published var serverText: String {
        didSet { UserDefaults.standard.set(serverText, forKey: "server") }
    }
    @Published var defaultMode: String {
        didSet { UserDefaults.standard.set(defaultMode, forKey: "mode") }
    }
    /// Render with spherical harmonics (scene.spz, sharper, ~70 MB more to load) when available.
    @Published var useSH: Bool {
        didSet { UserDefaults.standard.set(useSH, forKey: "useSH") }
    }
    @Published var healthText = ""

    private var uploads: [String: Task<Void, Never>] = [:]
    private var poller: Task<Void, Never>?
    private var refreshing = Set<String>()

    init() {
        serverText = UserDefaults.standard.string(forKey: "server") ?? "100.123.221.8:8765"
        defaultMode = UserDefaults.standard.string(forKey: "mode") ?? "precise"
        useSH = UserDefaults.standard.object(forKey: "useSH") as? Bool ?? true
        load()
        // A capture that was uploading when the app was killed continues from the server's offset.
        for i in rooms.indices where rooms[i].uploadProgress != nil { rooms[i].uploadProgress = nil }
        startPolling()
        for r in rooms where r.jobId == nil && r.uploadId != nil && r.error == nil { upload(r.id) }
    }

    var api: ApiClient? { ApiClient.baseURL(from: serverText).map { ApiClient(base: $0) } }

    // MARK: persistence

    private func load() {
        guard let d = try? Data(contentsOf: Storage.roomsFile) else { return }
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        rooms = (try? dec.decode([Room].self, from: d)) ?? []
    }

    private func save() {
        let enc = JSONEncoder()
        enc.dateEncodingStrategy = .iso8601
        if let d = try? enc.encode(rooms) { try? d.write(to: Storage.roomsFile, options: .atomic) }
    }

    func update(_ id: String, _ f: (inout Room) -> Void) {
        guard let i = rooms.firstIndex(where: { $0.id == id }) else { return }
        var r = rooms[i]
        f(&r)
        if r != rooms[i] {
            rooms[i] = r
            save()
        }
    }

    func room(_ id: String) -> Room? { rooms.first { $0.id == id } }

    // MARK: actions

    func checkServer() async {
        guard let api = api else {
            healthText = "地址格式不对"
            return
        }
        do {
            let h = try await api.health()
            healthText = "已连接：\(h.gpu)（\(h.profile)）"
        } catch {
            healthText = error.localizedDescription
        }
    }

    func addCapture(id: String, name: String, stats: CaptureWriter.Stats, zip: URL, home: HomeView?) {
        let size = (try? FileManager.default.attributesOfItem(atPath: zip.path)[.size] as? NSNumber)?.int64Value ?? 0
        rooms.insert(Room(id: id, name: name, createdAt: Date(), frames: stats.frames, durationS: stats.durationS,
                          pathM: stats.pathM, zipBytes: size, mode: defaultMode, home: home), at: 0)
        save()
        upload(id)
    }

    func upload(_ id: String) {
        guard uploads[id] == nil, let r = room(id), r.jobId == nil else { return }
        guard let api = api else {
            update(id) { $0.error = "请先在设置里填写服务器地址" }
            return
        }
        update(id) {
            $0.error = nil
            $0.uploadProgress = 0
        }
        uploads[id] = Task {
            defer { uploads[id] = nil }
            do {
                let file = r.zipURL
                let sha = try await Task.detached(priority: .userInitiated) { try FileHash.sha256Hex(of: file) }.value
                let job = try await api.upload(
                    file: file, sha256: sha, mode: r.mode, uploadId: r.uploadId,
                    onStarted: { uid in Task { @MainActor in self.update(id) { $0.uploadId = uid } } },
                    progress: { done, total in
                        Task { @MainActor in self.update(id) { $0.uploadProgress = Double(done) / Double(max(total, 1)) } }
                    })
                update(id) {
                    $0.jobId = job
                    $0.uploadProgress = nil
                    $0.jobState = "queued"
                    $0.jobMessage = "排队中"
                }
            } catch {
                update(id) {
                    $0.uploadProgress = nil
                    $0.error = "上传失败：\(error.localizedDescription)（点“上传”续传）"
                }
            }
        }
    }

    func retry(_ id: String) {
        update(id) { $0.error = nil }
        if room(id)?.jobId == nil { upload(id) }
    }

    /// Re-runs the same capture on the server in the other mode (fast <-> precise); results are replaced.
    func rerun(_ id: String, mode: String) async {
        guard let api = api, let job = room(id)?.jobId else { return }
        do {
            let new = try await api.rerun(job, mode: mode)
            update(id) {
                $0.jobId = new
                $0.mode = mode
                $0.jobState = "queued"
                $0.objectsState = nil
                $0.hasScene = false
                $0.hasSpz = false
                $0.objectsDownloadedAt = 0
            }
        } catch {
            update(id) { $0.error = error.localizedDescription }
        }
    }

    func requestObjects(_ id: String) async {
        guard let api = api, let job = room(id)?.jobId else { return }
        do {
            try await api.requestObjects(job)
            update(id) {
                $0.objectsState = "queued"
                $0.objectsProgress = 0
            }
        } catch {
            update(id) { $0.error = error.localizedDescription }
        }
    }

    func delete(_ id: String, onServer: Bool) async {
        uploads[id]?.cancel()
        if onServer, let api = api, let job = room(id)?.jobId { try? await api.deleteJob(job) }
        if let r = room(id) {
            try? FileManager.default.removeItem(at: r.zipURL)
            try? FileManager.default.removeItem(at: r.dir)
        }
        rooms.removeAll { $0.id == id }
        save()
    }

    // MARK: polling and downloads

    func startPolling() {
        poller?.cancel()
        poller = Task {
            while !Task.isCancelled {
                await refreshAll()
                try? await Task.sleep(nanoseconds: 5_000_000_000)
            }
        }
    }

    func refreshAll() async {
        for r in rooms where r.jobId != nil && r.error == nil && r.jobState != "failed" {
            if r.isActive || !r.hasScene || (r.objectsState == "done" && r.objectsDownloadedAt < r.objectsUpdatedAt) {
                await refresh(r.id)
            }
        }
    }

    func refresh(_ id: String) async {
        guard refreshing.insert(id).inserted else { return }
        defer { refreshing.remove(id) }
        guard let api = api, let job = room(id)?.jobId else { return }
        guard let s = try? await api.job(job) else { return }
        update(id) {
            $0.jobState = s.state
            $0.jobProgress = s.progress
            $0.jobMessage = s.message
            $0.objectsState = s.objects?.state
            $0.objectsProgress = s.objects?.progress ?? 0
            $0.objectsMessage = s.objects?.message ?? ""
            $0.objectsCount = s.objects?.count ?? 0
            $0.objectsUpdatedAt = s.objects?.updatedAt ?? 0
        }
        guard s.isDone, let r = room(id) else { return }
        // Results: the scene as soon as training is done, then objects (asked for automatically once).
        if !r.hasScene {
            do {
                guard try await api.download(job, "scene.splat", to: r.sceneURL) else { return }
                let spz = (try? await api.download(job, "scene.spz", to: r.spzURL)) ?? false
                update(id) {
                    $0.hasScene = true
                    $0.hasSpz = spz
                }
            } catch {
                return
            }
        }
        if s.objects?.state == "none" {
            await requestObjects(id)
        } else if s.objects?.state == "done", let o = s.objects, (room(id)?.objectsDownloadedAt ?? 0) < (o.updatedAt ?? 1) {
            let zip = r.dir.appendingPathComponent("objects.zip")
            do {
                guard try await api.download(job, "objects.zip", to: zip) else { return }
                let reader = try ZipReader(data: Data(contentsOf: zip))
                try? FileManager.default.removeItem(at: r.objectsDir)
                try reader.extractAll(to: r.objectsDir)
                update(id) { $0.objectsDownloadedAt = o.updatedAt ?? 1 }
            } catch {
                update(id) { $0.error = "物体表下载失败：\(error.localizedDescription)" }
            }
        }
    }
}
