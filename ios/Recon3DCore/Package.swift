// swift-tools-version:5.9
// Platform-independent part of the Recon3D iOS app: capture package writer (PNG, ZIP, keyframes,
// intrinsics), server API client and viewer helpers. Builds and tests on Linux too
// (`swift test`), so everything here is checked without a Mac; the app target adds ARKit / UI.
import PackageDescription

let package = Package(
    name: "Recon3DCore",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "Recon3DCore", targets: ["Recon3DCore"]),
    ],
    targets: [
        .target(name: "Recon3DCore"),
        // Linux test tool: builds a capture package from raw frame dumps with the same code the app
        // uses, and uploads it with the app's API client (server end-to-end check without an iPhone).
        .executableTarget(name: "r3d-pack", dependencies: ["Recon3DCore"]),
        .testTarget(name: "Recon3DCoreTests", dependencies: ["Recon3DCore"]),
    ]
)
