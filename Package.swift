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
            name: "MetalSimOIDN3",
            path: "Sources/MetalSimOIDN3",
            linkerSettings: [.linkedFramework("Metal")]
        ),
        .target(
            name: "MetalSimRenderer",
            dependencies: ["MetalSimOIDN3"],
            path: "Sources/MetalSimRenderer",
            resources: [.copy("OIDN3Weights")]
        ),
        .executableTarget(
            name: "material-preview",
            dependencies: ["MetalSimRenderer"],
            path: "Examples/Materials",
            exclude: ["README.md", "fetch-example.py"]
        ),
        .testTarget(
            name: "MetalSimRendererTests",
            dependencies: ["MetalSimRenderer", "MetalSimOIDN3"],
            path: "Tests/MetalSimRendererTests"
        ),
    ],
    swiftLanguageVersions: [.v5],
    cxxLanguageStandard: .cxx17
)
