import Foundation

/// world_from_camera, 16 values column-major, OpenGL camera convention (camera looks down -Z, +Y up):
/// exactly ARKit's `ARCamera.transform`, and what ARCore's `Camera.getPose()` gives on the Pixel app, so the
/// server reads both the same way (docs/capture-format.md).
public struct Pose: Equatable {
    public var m: [Double]

    public init(columnMajor m: [Double]) {
        precondition(m.count == 16, "pose needs 16 values")
        self.m = m
    }

    public static let identity = Pose(columnMajor: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

    public var position: (Double, Double, Double) { (m[12], m[13], m[14]) }

    /// R[row][col] of the 3x3 rotation.
    public func r(_ row: Int, _ col: Int) -> Double { m[col * 4 + row] }

    public func distance(to o: Pose) -> Double {
        let (x, y, z) = position, (a, b, c) = o.position
        return ((x - a) * (x - a) + (y - b) * (y - b) + (z - c) * (z - c)).squareRoot()
    }

    /// cos of the rotation angle between the two orientations: (trace(Ra^T Rb) - 1) / 2.
    public func cosAngle(to o: Pose) -> Double {
        var tr = 0.0
        for i in 0..<3 { for k in 0..<3 { tr += r(k, i) * o.r(k, i) } }
        return (tr - 1) / 2
    }
}

/// Pinhole intrinsics in pixels.
public struct Intrinsics: Equatable {
    public var fx, fy, cx, cy: Double

    public init(fx: Double, fy: Double, cx: Double, cy: Double) {
        self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
    }

    /// Intrinsics of the image resized from `from` to `to` pixels (pixel-centre convention: u + 0.5 scales).
    public func scaled(from: (w: Int, h: Int), to: (w: Int, h: Int)) -> Intrinsics {
        let sx = Double(to.w) / Double(from.w), sy = Double(to.h) / Double(from.h)
        return Intrinsics(fx: fx * sx, fy: fy * sy, cx: (cx + 0.5) * sx - 0.5, cy: (cy + 0.5) * sy - 0.5)
    }

    /// Element-wise median. ARKit reports slightly different focal lengths per frame (1331-1350 px on an
    /// iPhone 16 Pro); one set for the whole capture makes the server's precise mode build one COLMAP camera
    /// (feature extraction 38 s instead of 23 min).
    public static func median(_ list: [Intrinsics]) -> Intrinsics? {
        guard !list.isEmpty else { return nil }
        func med(_ v: [Double]) -> Double {
            let s = v.sorted()
            return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
        }
        return Intrinsics(fx: med(list.map(\.fx)), fy: med(list.map(\.fy)), cx: med(list.map(\.cx)), cy: med(list.map(\.cy)))
    }
}

/// Greedy keyframe choice, same rule as the server's Stray converter: keep a frame once the camera moved
/// `minMove` metres, turned `minRotDeg`, or `maxGap` seconds passed since the last kept one.
public struct KeyframeSelector {
    public var minMove: Double
    public var minRotDeg: Double
    public var maxGap: Double
    private var last: (pose: Pose, t: Double)?

    public init(minMove: Double = 0.05, minRotDeg: Double = 5, maxGap: Double = 1.0) {
        self.minMove = minMove; self.minRotDeg = minRotDeg; self.maxGap = maxGap
    }

    /// True (and remembers the frame) when this frame should be kept. `t` in seconds.
    public mutating func offer(pose: Pose, t: Double) -> Bool {
        guard let l = last else {
            last = (pose, t)
            return true
        }
        let cosMin = cos(minRotDeg * .pi / 180)
        if pose.distance(to: l.pose) >= minMove || pose.cosAngle(to: l.pose) <= cosMin || t - l.t >= maxGap {
            last = (pose, t)
            return true
        }
        return false
    }

    public mutating func reset() { last = nil }
}

/// ARKit depth confidence (ARConfidenceLevel low / medium / high = 0 / 1 / 2) as the package's 8-bit map:
/// 0 / 127 / 255, so the server's CONF_MIN = 0.5 seeds Gaussians from high-confidence pixels only.
public enum ConfidenceMap {
    public static func encode(_ levels: [UInt8]) -> [UInt8] {
        levels.map { $0 >= 2 ? 255 : ($0 == 1 ? 127 : 0) }
    }
}

/// Metric depth (metres, Float32, as ARKit's sceneDepth) to the package's millimetres (UInt16, 0 = invalid).
public enum DepthMap {
    public static func millimetres(_ metres: [Float]) -> [UInt16] {
        metres.map { m in
            guard m.isFinite, m > 0 else { return 0 }
            let mm = (m * 1000).rounded()
            return mm >= 65535 ? 0 : UInt16(mm)
        }
    }
}
