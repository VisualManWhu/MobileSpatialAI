import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

// Recon3D server API (docs/api.md, prefix /api/v1): resumable upload, job status, objects, downloads.

public struct Health: Codable, Equatable {
    public let version: String
    public let gpu: String
    public let profile: String
}

public struct ObjectsStatus: Codable, Equatable {
    public let state: String  // none | queued | running | done | failed
    public let progress: Double
    public let message: String
    public let count: Int
    public let updatedAt: Double?

    enum CodingKeys: String, CodingKey {
        case state, progress, message, count
        case updatedAt = "updated_at"
    }
}

public struct JobStatus: Codable, Equatable {
    public let jobId: String
    public let state: String  // queued | training | exporting | done | failed | uploading
    public let progress: Double
    public let message: String
    public let mode: String?
    public let objects: ObjectsStatus?

    enum CodingKeys: String, CodingKey {
        case jobId = "job_id"
        case state, progress, message, mode, objects
    }

    public var isDone: Bool { state == "done" }
    public var isFailed: Bool { state == "failed" }
}

public struct ApiError: Error, LocalizedError, Equatable {
    public let status: Int
    public let detail: String
    public let received: Int64?

    public var errorDescription: String? { status == 0 ? detail : "服务端 \(status)：\(detail)" }
}

public final class ApiClient {
    public let base: URL  // e.g. http://100.123.221.8:8765
    let session: URLSession

    public init(base: URL, session: URLSession? = nil) {
        self.base = base
        if let s = session {
            self.session = s
        } else {
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 60
            cfg.timeoutIntervalForResource = 24 * 3600
            self.session = URLSession(configuration: cfg)
        }
    }

    /// Parses the base URL the user typed ("100.1.2.3:8765" or "http://host:8765/").
    public static func baseURL(from text: String) -> URL? {
        var t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { return nil }
        if !t.contains("://") { t = "http://" + t }
        while t.hasSuffix("/") { t.removeLast() }
        guard let u = URL(string: t), u.host != nil else { return nil }
        return u
    }

    func url(_ path: String) -> URL { URL(string: base.absoluteString + "/api/v1" + path)! }

    // MARK: requests

    func send(_ req: URLRequest, body: Data? = nil) async throws -> (Data, HTTPURLResponse) {
        try await withCheckedThrowingContinuation { cont in
            let done: (Data?, URLResponse?, Error?) -> Void = { data, resp, err in
                if let err = err {
                    cont.resume(throwing: ApiError(status: 0, detail: "连接失败：\(err.localizedDescription)", received: nil))
                } else if let http = resp as? HTTPURLResponse {
                    cont.resume(returning: (data ?? Data(), http))
                } else {
                    cont.resume(throwing: ApiError(status: 0, detail: "没有响应", received: nil))
                }
            }
            let task = body.map { session.uploadTask(with: req, from: $0, completionHandler: done) }
                ?? session.dataTask(with: req, completionHandler: done)
            task.resume()
        }
    }

    func check(_ data: Data, _ resp: HTTPURLResponse, ok: Set<Int>) throws {
        guard ok.contains(resp.statusCode) else {
            let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            let detail = (obj?["detail"] as? String) ?? String(data: data, encoding: .utf8) ?? ""
            let received = (obj?["received"] as? NSNumber)?.int64Value
            throw ApiError(status: resp.statusCode, detail: detail, received: received)
        }
    }

    func json<T: Decodable>(_ method: String, _ path: String, body: [String: Any]? = nil, ok: Set<Int> = [200]) async throws -> T {
        var req = URLRequest(url: url(path))
        req.httpMethod = method
        var payload: Data?
        if let b = body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            payload = try JSONSerialization.data(withJSONObject: b)
        }
        let (data, resp) = try await send(req, body: payload)
        try check(data, resp, ok: ok)
        return try JSONDecoder().decode(T.self, from: data)
    }

    // MARK: endpoints

    public func health() async throws -> Health { try await json("GET", "/health") }

    public func job(_ id: String) async throws -> JobStatus { try await json("GET", "/jobs/\(id)") }

    public func requestObjects(_ id: String) async throws {
        struct R: Decodable { let job_id: String }
        let _: R = try await json("POST", "/jobs/\(id)/objects", ok: [202])
    }

    public func rerun(_ id: String, mode: String) async throws -> String {
        struct R: Decodable { let job_id: String }
        let r: R = try await json("POST", "/jobs/\(id)/rerun", body: ["mode": mode], ok: [201])
        return r.job_id
    }

    public func deleteJob(_ id: String) async throws {
        var req = URLRequest(url: url("/jobs/\(id)"))
        req.httpMethod = "DELETE"
        let (data, resp) = try await send(req)
        try check(data, resp, ok: [204, 404])
    }

    /// Downloads `/jobs/{id}/{name}` (scene.splat, scene.spz, objects.zip) to `dest`, atomically.
    /// Returns false on 404 (e.g. no scene.spz on an older server).
    @discardableResult
    public func download(_ id: String, _ name: String, to dest: URL, progress: ((Double) -> Void)? = nil) async throws -> Bool {
        let req = URLRequest(url: url("/jobs/\(id)/\(name)"))
        let (tmp, resp): (URL, HTTPURLResponse) = try await withCheckedThrowingContinuation { cont in
            session.downloadTask(with: req) { file, resp, err in
                if let err = err {
                    cont.resume(throwing: ApiError(status: 0, detail: "下载失败：\(err.localizedDescription)", received: nil))
                    return
                }
                guard let file = file, let http = resp as? HTTPURLResponse else {
                    cont.resume(throwing: ApiError(status: 0, detail: "下载失败", received: nil))
                    return
                }
                // The temporary file is deleted when this handler returns: move it first.
                let keep = dest.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).part")
                do {
                    try FileManager.default.createDirectory(at: keep.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try FileManager.default.moveItem(at: file, to: keep)
                    cont.resume(returning: (keep, http))
                } catch {
                    cont.resume(throwing: error)
                }
            }.resume()
        }
        if resp.statusCode == 404 {
            try? FileManager.default.removeItem(at: tmp)
            return false
        }
        guard resp.statusCode == 200 else {
            let data = (try? Data(contentsOf: tmp)) ?? Data()
            try? FileManager.default.removeItem(at: tmp)
            try check(data, resp, ok: [200])
            return false
        }
        try? FileManager.default.removeItem(at: dest)
        try FileManager.default.moveItem(at: tmp, to: dest)
        progress?(1)
        return true
    }

    // MARK: resumable upload (POST /uploads, PUT chunks with Upload-Offset, POST finish)

    public struct UploadStart: Decodable {
        public let upload_id: String
        public let received: Int64
    }

    public func startUpload(size: Int64, sha256: String, mode: String) async throws -> UploadStart {
        try await json("POST", "/uploads", body: ["size": size, "sha256": sha256, "mode": mode], ok: [201])
    }

    public func uploadReceived(_ id: String) async throws -> Int64? {
        struct R: Decodable { let received: Int64 }
        do {
            let r: R = try await json("GET", "/uploads/\(id)")
            return r.received
        } catch let e as ApiError where e.status == 404 {
            return nil
        }
    }

    func putChunk(_ id: String, offset: Int64, data: Data) async throws -> Int64 {
        var req = URLRequest(url: url("/uploads/\(id)"))
        req.httpMethod = "PUT"
        req.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        req.setValue(String(offset), forHTTPHeaderField: "Upload-Offset")
        let (d, resp) = try await send(req, body: data)
        do {
            try check(d, resp, ok: [200])
        } catch let e as ApiError where e.status == 409 && e.received != nil {
            return e.received!  // offset mismatch / busy: continue from what the server has
        }
        struct R: Decodable { let received: Int64 }
        return try JSONDecoder().decode(R.self, from: d).received
    }

    public func finishUpload(_ id: String) async throws -> String {
        struct R: Decodable { let job_id: String }
        let r: R = try await json("POST", "/uploads/\(id)/finish", ok: [201])
        return r.job_id
    }

    /// Uploads `file` from `from` bytes on (resume), 4 MB per PUT, retrying network errors; returns the job id.
    /// `uploadId` nil starts a new upload; `onStarted` gets the id once known (store it to resume later).
    public func upload(file: URL, sha256: String, mode: String, uploadId: String?, chunk: Int = 4 << 20,
                       onStarted: (String) -> Void, progress: (Int64, Int64) -> Void) async throws -> String {
        let size = Int64((try FileManager.default.attributesOfItem(atPath: file.path)[.size] as? NSNumber)?.int64Value ?? 0)
        var id = uploadId
        var offset: Int64 = 0
        if let existing = id {
            if let r = try await uploadReceived(existing) {
                offset = r
            } else if let job = try? await job(existing), job.state != "uploading" {
                return existing  // finished earlier: the upload id is the job id
            } else {
                id = nil
            }
        }
        if id == nil {
            let s = try await startUpload(size: size, sha256: sha256, mode: mode)
            id = s.upload_id
            offset = s.received
        }
        let uid = id!
        onStarted(uid)
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var failures = 0
        while offset < size {
            try Task.checkCancellation()
            try handle.seek(toOffset: UInt64(offset))
            let data = try handle.read(upToCount: chunk) ?? Data()
            do {
                offset = try await putChunk(uid, offset: offset, data: data)
                failures = 0
                progress(offset, size)
            } catch let e as ApiError where e.status == 0 {
                failures += 1
                if failures > 8 { throw e }
                try await Task.sleep(nanoseconds: UInt64(min(30, 1 << failures)) * 1_000_000_000)
                if let r = try? await uploadReceived(uid) { offset = r }
            }
        }
        return try await finishUpload(uid)
    }
}
