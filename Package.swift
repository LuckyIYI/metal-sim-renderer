// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MetalSimRenderer",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "MetalSimRenderer", targets: ["MetalSimRenderer"]),
    ],
    targets: [
        .target(
            name: "MetalSimRenderer",
            path: "Sources/MetalSimRenderer"
        ),
        .executableTarget(
            name: "material-preview",
            dependencies: ["MetalSimRenderer"],
            path: "Examples/Materials",
            exclude: ["README.md", "fetch-example.py"]
        ),
        .testTarget(
            name: "MetalSimRendererTests",
            dependencies: ["MetalSimRenderer"],
            path: "Tests/MetalSimRendererTests"
        ),
    ],
    swiftLanguageVersions: [.v5]
)
