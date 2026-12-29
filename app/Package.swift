// swift-tools-version: 6.0
// Manty Creator Studio: tools for travel video creators (auto mosaic, audio separation, …) on top
// of the local Python engine.
import PackageDescription

let package = Package(
    name: "MantyCreatorStudio",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "MantyCreatorStudio",
            path: "Sources/MantyCreatorStudio",
            linkerSettings: [.linkedFramework("AVKit"), .linkedFramework("AVFoundation")]
        ),
        .testTarget(
            name: "MantyCreatorStudioTests",
            dependencies: ["MantyCreatorStudio"],
            path: "Tests/MantyCreatorStudioTests",
            linkerSettings: [.linkedFramework("AVKit"), .linkedFramework("AVFoundation")]
        ),
    ],
    swiftLanguageModes: [.v5]
)
