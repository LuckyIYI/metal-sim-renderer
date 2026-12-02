# metal-sim-renderer

A solver-agnostic Metal renderer for physics simulations on Apple platforms (`MetalSimRenderer`), with zero external package dependencies.

## Features

- **PBR raster pipeline (`.lightweight`, default):** directional shadows, temporally accumulated GTAO, contact shadows, and optional screen-space reflections.
- **Ray-traced HQ mode (`.qualityBeta`):** Metal ray-traced shadows, reflections, diffuse bounce, area lights, HDR environment maps, and MetalFX denoising/upscaling (falls back to `.lightweight` automatically on unsupported GPUs).
- **Primitives & meshes:** analytic boxes, spheres, capsules, and tori, plus indexed rigid meshes with PBR material libraries and textures.
- **Zero-copy GPU pose binding:** update per-frame poses from CPU arrays (`setPoses`) or bind simulator-owned GPU buffers directly (`bindPoseBuffers`).
- **Batched environments:** render many parallel worlds in a single shared view with per-world offsets (`worldCount > 1` or `GPUSimEnvironmentBatch`).
- **Interactive & headless output:** attach to an `MTKView` (`GPUSimRenderer`) or render offscreen to pixels / PNG (`GPUSimHeadlessRenderer`).
- **Conventions:** right-handed, **+Z up**, metres by default, quaternions as `simd_quatf` (`float4(x, y, z, w)` with `w` real in GPU buffers).

## Quick Start

Add the package dependency (macOS 14+ / iOS 17+, Swift 5.10+):

```swift
.package(url: "https://github.com/LuckyIYI/metal-sim-renderer", branch: "main")
```

```swift
import MetalKit
import MetalSimRenderer
import simd

@MainActor
func render(mtkView: MTKView, positions: [SIMD3<Float>], rotations: [simd_quatf]) async throws {
    let device = MTLCreateSystemDefaultDevice()!

    // 1. Author geometry once (body indices match your simulator).
    let scene = try GPUSimPoseScene(
        device: device,
        bodiesPerWorld: 2,
        primitives: [
            .init(body: 0, shape: .box(size: SIMD3(0.4, 0.4, 0.4)), color: SIMD3(0.85, 0.30, 0.20)),
            .init(body: 1, shape: .sphere(radius: 0.22), color: SIMD3(0.20, 0.50, 0.90)),
        ],
        meshes: [
            .init(body: 1, mesh: .cylinder(radius: 0.08, length: 0.6),
                  localPosition: SIMD3(0, 0, 0.3), color: SIMD3(0.7, 0.4, 0.8),
                  roughness: 0.3, metallic: 0.5),
        ])

    // 2. Supply poses each frame (CPU arrays or zero-copy GPU buffers).
    try scene.setPoses(positions: positions, rotations: rotations)
    // Or: try scene.bindPoseBuffers(positions: simPosBuf, rotations: simRotBuf); scene.posesDidChange()

    // 3a. Interactive view (retain `renderer`; MTKView.delegate is weak).
    let renderer = try GPUSimRenderer(device: device, scene: scene)
    renderer.configure(mtkView)

    // 3b. Or headless offscreen rendering.
    let headless = try GPUSimHeadlessRenderer(device: device, scene: scene, width: 640, height: 400)
    headless.renderer.setCamera(position: SIMD3(1.6, -2.4, 1.5), target: SIMD3(0, 0, 0.25))
    let frame = try await headless.render(frames: 4)
    try frame.writePNG(to: URL(fileURLWithPath: "/tmp/scene.png"))
}
```

See [Documentation/API.md](Documentation/API.md) for the full API reference.

## Build & Test

```sh
swift build
swift test
swift run -c release material-preview --room --frames 16 --output /tmp/room.png
```
