import Foundation

/// Where the viewer's camera starts: the mean camera position and the first frame's view direction, in the
/// scene world frame (ARKit world, +Y up, same as scene.splat). Same as the Android app's HomeView.
public struct HomeView: Codable, Equatable {
    public var x, y, z, lx, ly, lz: Double

    public init(x: Double, y: Double, z: Double, lx: Double, ly: Double, lz: Double) {
        self.x = x; self.y = y; self.z = z; self.lx = lx; self.ly = ly; self.lz = lz
    }

    public static func from(poses: [Pose]) -> HomeView? {
        guard let first = poses.first else { return nil }
        var sx = 0.0, sy = 0.0, sz = 0.0
        for p in poses { sx += p.m[12]; sy += p.m[13]; sz += p.m[14] }
        let n = Double(poses.count)
        var lx = -first.m[8], ly = -first.m[9], lz = -first.m[10]
        if (lx * lx + lz * lz).squareRoot() < 1e-4 { lx = 0; ly = 0; lz = -1 }
        let h = HomeView(x: sx / n, y: sy / n, z: sz / n, lx: lx, ly: ly, lz: lz)
        return [h.x, h.y, h.z, h.lx, h.ly, h.lz].allSatisfy(\.isFinite) ? h : nil
    }

    /// Query-string suffix for the viewer page.
    public var query: String {
        func f(_ v: Double) -> String { String(format: "%.4f", v) }
        return "&home=\(f(x)),\(f(y)),\(f(z))&look=\(f(lx)),\(f(ly)),\(f(lz))"
    }
}

/// One row of objects.json (docs/api.md, objects table v3; ids need not be contiguous after the two-step pass).
public struct SceneObject: Codable, Equatable, Identifiable {
    public let id: Int
    public let label: String
    public let labelZh: String?
    public let level: String?
    public let views: Int?
    public let center: [Double]
    public let bbox: Box?
    public let size: [Double]?
    public let gaussianCount: Int?

    public struct Box: Codable, Equatable {
        public let min: [Double]
        public let max: [Double]
    }

    enum CodingKeys: String, CodingKey {
        case id, label, level, views, center, bbox, size
        case labelZh = "label_zh"
        case gaussianCount = "gaussian_count"
    }

    public var name: String { (labelZh?.isEmpty == false ? labelZh! : label) }

    /// The viewer call that flies to this object and highlights it (viewer.js window.flyToObject).
    public var flyToJS: String? {
        guard center.count == 3, let b = bbox, b.min.count == 3, b.max.count == 3 else { return nil }
        func v(_ c: [Double]) -> String { "{\"x\":\(c[0]),\"y\":\(c[1]),\"z\":\(c[2])}" }
        return "window.flyToObject(\(id), \(v(center)), \(v(b.min)), \(v(b.max)))"
    }
    public var isStructure: Bool { level == "structure" }
}

public struct ObjectsTable: Decodable {
    public let objects: [SceneObject]

    public static func parse(_ data: Data) throws -> ObjectsTable {
        try JSONDecoder().decode(ObjectsTable.self, from: data)
    }

    /// Objects first (by name, then id), structure last.
    public var sorted: [SceneObject] {
        objects.sorted { a, b in
            if a.isStructure != b.isStructure { return !a.isStructure }
            if a.name != b.name { return a.name < b.name }
            return a.id < b.id
        }
    }
}
