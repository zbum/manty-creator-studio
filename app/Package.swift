// swift-tools-version: 6.0
// MantyBlur test app (Phase 1.5): pick people, track, render, review — on top of the Python engine.
import PackageDescription

let package = Package(
    name: "MantyBlur",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "MantyBlur",
            path: "Sources/MantyBlur",
            linkerSettings: [.linkedFramework("AVKit"), .linkedFramework("AVFoundation")]
        ),
        .testTarget(
            name: "MantyBlurTests",
            dependencies: ["MantyBlur"],
            path: "Tests/MantyBlurTests",
            linkerSettings: [.linkedFramework("AVKit"), .linkedFramework("AVFoundation")]
        ),
    ],
    swiftLanguageModes: [.v5]
)
