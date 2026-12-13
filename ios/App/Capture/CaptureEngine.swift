import ARKit
import CoreImage
import ImageIO
import Foundation
import Recon3DCore
import UIKit

/// ARKit capture: world tracking with LiDAR scene depth; every frame is offered to the keyframe selector
/// (5 cm / 5 deg / 1 s, as the server's Stray converter), and kept frames are written to the capture package:
/// JPEG 1536x1152 (6 x the 256x192 depth, so the server's depth loss applies), 16-bit depth in mm, ARKit
/// confidence, camera.transform (OpenGL world_from_camera, the package's convention) and intrinsics scaled
/// to the JPEG. ARKit gives image, depth and pose of the same instant, so no frame offset can occur.
final class CaptureEngine: NSObject, ObservableObject, ARSessionDelegate {
    enum Phase: Equatable { case idle, recording, finishing, done(URL), failed(String) }

    static let imageSize = (w: 1536, h: 1152)

    @Published private(set) var phase: Phase = .idle
    @Published private(set) var keyframes = 0
    @Published private(set) var seconds: Double = 0
    @Published private(set) var pathM: Double = 0
    @Published private(set) var trackingText = "正在初始化…"
    @Published private(set) var trackingOK = false
    @Published private(set) var dropped = 0

    let session = ARSession()
    let captureId: String
    private let workQueue = DispatchQueue(label: "recon3d.capture.write", qos: .userInitiated)
    private let frameQueue = DispatchQueue(label: "recon3d.capture.frames", qos: .userInitiated)
    private let ciContext = CIContext(options: [.cacheIntermediates: false])
    private var selector = KeyframeSelector()
    private var writer: CaptureWriter?
    private var inFlight = 0  // frameQueue only
    private var recording = false  // frameQueue only
    private var startT: Double?
    private var lastPose: Pose?

    static var isSupported: Bool {
        ARWorldTrackingConfiguration.isSupported && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    }

    override init() {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        captureId = "ios-" + f.string(from: Date())
        super.init()
        session.delegate = self
        session.delegateQueue = frameQueue
    }

    func start() {
        let cfg = ARWorldTrackingConfiguration()
        cfg.frameSemantics = [.sceneDepth]
        cfg.worldAlignment = .gravity
        cfg.isAutoFocusEnabled = true
        // Highest-resolution 4:3 video format (1920x1440 on iPhone Pro); depth stays 256x192.
        if let f = ARWorldTrackingConfiguration.supportedVideoFormats
            .filter({ Int($0.imageResolution.width) == 1920 && Int($0.imageResolution.height) == 1440 })
            .max(by: { $0.framesPerSecond < $1.framesPerSecond }) {
            cfg.videoFormat = f
        }
        session.run(cfg, options: [.resetTracking, .removeExistingAnchors])
    }

    func pause() { session.pause() }

    func beginRecording() {
        frameQueue.async {
            guard !self.recording else { return }
            do {
                self.writer = try CaptureWriter(dir: Storage.stagingDir(self.captureId), imageSize: CaptureEngine.imageSize,
                                                depthSize: (256, 192))
            } catch {
                DispatchQueue.main.async { self.phase = .failed("无法创建拍摄目录：\(error.localizedDescription)") }
                return
            }
            self.selector.reset()
            self.startT = nil
            self.lastPose = nil
            self.keptPoses = []
            self.pathAccum = 0
            self.recording = true
            DispatchQueue.main.async {
                self.phase = .recording
                self.keyframes = 0
                self.seconds = 0
                self.pathM = 0
                UIApplication.shared.isIdleTimerDisabled = true
            }
        }
    }

    /// Stops recording, waits for the pending frames, then zips the package. `completion` on the main queue.
    func stopRecording(roomName: String, completion: @escaping (Result<(URL, CaptureWriter.Stats), Error>) -> Void) {
        frameQueue.async {
            self.recording = false
            DispatchQueue.main.async { self.phase = .finishing }
            self.workQueue.async {  // after every frame already queued for writing
                guard let w = self.writer else { return }
                self.writer = nil
                let zip = Storage.captureZip(self.captureId)
                do {
                    let s = try w.finish(zipURL: zip, captureId: self.captureId, roomId: roomName, device: Storage.deviceName)
                    DispatchQueue.main.async {
                        UIApplication.shared.isIdleTimerDisabled = false
                        self.phase = .done(zip)
                        completion(.success((zip, s)))
                    }
                } catch {
                    DispatchQueue.main.async {
                        UIApplication.shared.isIdleTimerDisabled = false
                        self.phase = .failed(error.localizedDescription)
                        completion(.failure(error))
                    }
                }
            }
        }
    }

    // MARK: ARSessionDelegate (frameQueue)

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let ok: Bool
        let text: String
        switch frame.camera.trackingState {
        case .normal:
            ok = true
            text = frame.sceneDepth == nil ? "没有 LiDAR 深度" : "跟踪正常"
        case .limited(let r):
            ok = false
            switch r {
            case .excessiveMotion: text = "移动太快，请放慢"
            case .insufficientFeatures: text = "画面缺少纹理，请对准有细节的地方"
            case .initializing, .relocalizing: text = "正在初始化…"
            @unknown default: text = "跟踪受限"
            }
        case .notAvailable:
            ok = false
            text = "跟踪不可用"
        }
        if ok != trackingOKCache || text != trackingTextCache {
            trackingOKCache = ok
            trackingTextCache = text
            DispatchQueue.main.async {
                self.trackingOK = ok
                self.trackingText = text
            }
        }
        guard recording, ok, let depth = frame.sceneDepth else { return }
        let pose = Pose(transform: frame.camera.transform)
        let t = frame.timestamp
        if startT == nil { startT = t }
        // Back-pressure: at most 2 keyframes being encoded; a busy frame is skipped without being recorded
        // as a keyframe, so the next frame is offered again.
        guard inFlight < 2 else { return }
        guard selector.offer(pose: pose, t: t) else { return }
        if let lp = lastPose { pathAccum += pose.distance(to: lp) }
        lastPose = pose
        keptPoses.append(pose)

        // Copy what the writer needs now: ARKit recycles these buffers.
        let k = Intrinsics(intrinsics: frame.camera.intrinsics)
            .scaled(from: (Int(frame.camera.imageResolution.width), Int(frame.camera.imageResolution.height)),
                    to: CaptureEngine.imageSize)
        let depthMM = DepthMap.millimetres(copyFloat32(depth.depthMap))
        let conf = depth.confidenceMap.map(copyUInt8)
        let image = CIImage(cvPixelBuffer: frame.capturedImage)
        let tNs = Int64((t * 1e9).rounded())
        let srcW = CGFloat(CVPixelBufferGetWidth(frame.capturedImage)), srcH = CGFloat(CVPixelBufferGetHeight(frame.capturedImage))
        inFlight += 1
        let elapsed = t - (startT ?? t)
        let path = pathAccum
        workQueue.async {
            defer { self.frameQueue.async { self.inFlight -= 1 } }
            let size = CaptureEngine.imageSize
            let scaled = image.transformed(by: CGAffineTransform(scaleX: CGFloat(size.w) / srcW, y: CGFloat(size.h) / srcH))
                .cropped(to: CGRect(x: 0, y: 0, width: size.w, height: size.h))
            guard let jpeg = self.ciContext.jpegRepresentation(
                of: scaled, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!,
                options: [kCGImageDestinationLossyCompressionQuality as CIImageRepresentationOption: 0.92]),
                let w = self.writer else {
                DispatchQueue.main.async { self.dropped += 1 }
                return
            }
            do {
                try w.addFrame(tNs: tNs, jpeg: jpeg, depthMM: depthMM, confidence: conf, pose: pose, intrinsics: k)
                let n = w.count
                DispatchQueue.main.async {
                    self.keyframes = n
                    self.seconds = elapsed
                    self.pathM = path
                }
            } catch {
                DispatchQueue.main.async { self.dropped += 1 }  // one lost keyframe; the capture goes on
            }
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        DispatchQueue.main.async { self.trackingText = "AR 会话出错：\(error.localizedDescription)" }
    }

    private var keptPoses: [Pose] = []  // frameQueue only

    /// Where the viewer starts for this capture (mean camera position, first view direction).
    var homeView: HomeView? { frameQueue.sync { HomeView.from(poses: keptPoses) } }

    private var trackingOKCache = false
    private var trackingTextCache = ""
    private var pathAccum = 0.0

    private func copyFloat32(_ pb: CVPixelBuffer) -> [Float] {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return [] }
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: Float32.self)
            for x in 0..<w { out[y * w + x] = row[x] }
        }
        return out
    }

    private func copyUInt8(_ pb: CVPixelBuffer) -> [UInt8] {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), bpr = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return [] }
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * bpr).assumingMemoryBound(to: UInt8.self)
            for x in 0..<w { out[y * w + x] = row[x] }
        }
        return out
    }
}

extension Pose {
    /// ARKit's simd_float4x4 is column-major, like the package's pose list.
    init(transform t: simd_float4x4) {
        let c = [t.columns.0, t.columns.1, t.columns.2, t.columns.3]
        self.init(columnMajor: c.flatMap { [Double($0.x), Double($0.y), Double($0.z), Double($0.w)] })
    }
}

extension Intrinsics {
    /// ARKit's 3x3 intrinsics (column-major: fx = [0][0], fy = [1][1], cx = [2][0], cy = [2][1]).
    init(intrinsics k: simd_float3x3) {
        self.init(fx: Double(k.columns.0.x), fy: Double(k.columns.1.y), cx: Double(k.columns.2.x), cy: Double(k.columns.2.y))
    }
}
