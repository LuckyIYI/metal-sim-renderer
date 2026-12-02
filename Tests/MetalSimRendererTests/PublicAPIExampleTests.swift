import Foundation
import Metal
import MetalKit
import MetalSimRenderer  // public API only: this file mirrors Documentation/PoseScene.md
import XCTest
import simd

@MainActor
final class PublicAPIExampleTests: XCTestCase {
    /// The usage example from Documentation/PoseScene.md, kept compiling and running.
    func testDocumentedPoseSceneExample() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal is unavailable") }

        // 1. Describe the geometry once. Body indices are the simulator's.
        let scene = try GPUSimPoseScene(
            device: device,
            bodiesPerWorld: 4,
            primitives: [
                .init(body: 0, shape: .box(size: SIMD3(0.4, 0.4, 0.4)), color: SIMD3(0.85, 0.30, 0.20)),
                .init(body: 1, shape: .sphere(radius: 0.22), color: SIMD3(0.20, 0.50, 0.90)),
                .init(body: 2, shape: .capsule(length: 0.5, radius: 0.12), color: SIMD3(0.30, 0.75, 0.35)),
                .init(body: 3, shape: .box(size: SIMD3(0.25, 0.6, 0.25)), color: SIMD3(0.90, 0.80, 0.30)),
            ],
            meshes: [
                .init(body: 3, mesh: .cylinder(radius: 0.08, length: 0.9),
                      localPosition: SIMD3(0, 0, 0.45), color: SIMD3(0.7, 0.4, 0.8),
                      roughness: 0.3, metallic: 0.5),
            ])

        // 2a. Poses from the CPU (z up, metres, quaternions with w real).
        let positions: [SIMD3<Float>] = [
            SIMD3(-0.7, 0.1, 0.2), SIMD3(0.0, 0.4, 0.22), SIMD3(0.65, 0.0, 0.12), SIMD3(0.1, -0.5, 0.125),
        ]
        let rotations: [simd_quatf] = [
            simd_quatf(angle: 0.5, axis: SIMD3(0, 0, 1)),
            simd_quatf(angle: 0, axis: SIMD3(0, 0, 1)),
            simd_quatf(angle: .pi / 2, axis: SIMD3(1, 0, 0)),
            simd_quatf(angle: -0.4, axis: SIMD3(0, 0, 1)),
        ]
        try scene.setPoses(positions: positions, rotations: rotations)

        // 2b. Or share the simulator's GPU buffers (float4 positions,
        // float4 (x, y, z, w) rotations), then signal each new step.
        let packedPositions = positions.map { SIMD4($0, 0) }
        let packedRotations = rotations.map(\.vector)
        let simPositions = try XCTUnwrap(device.makeBuffer(
            bytes: packedPositions, length: packedPositions.count * 16, options: .storageModeShared))
        let simRotations = try XCTUnwrap(device.makeBuffer(
            bytes: packedRotations, length: packedRotations.count * 16, options: .storageModeShared))
        try scene.bindPoseBuffers(positions: simPositions, rotations: simRotations)
        scene.posesDidChange()
        scene.contentBounds = GPUSimContentBounds(center: SIMD3(0, 0, 0.3), radius: 1.2)

        // 3a. Attach to a view (a window-backed MTKView in an app).
        let renderer = try GPUSimRenderer(device: device, scene: scene)
        let view = MTKView(frame: CGRect(x: 0, y: 0, width: 320, height: 240), device: device)
        renderer.configure(view)  // installs the renderer as the (weak) delegate
        XCTAssertTrue(view.delegate === renderer)

        // 3b. Or render offscreen and read the pixels back.
        let headless = try GPUSimHeadlessRenderer(device: device, scene: scene, width: 640, height: 400)
        headless.renderer.setCamera(position: SIMD3(1.6, -2.4, 1.5), target: SIMD3(0, 0, 0.25))
        let frame = try await headless.render(frames: 4)
        XCTAssertEqual(frame.width, 640)
        XCTAssertEqual(frame.height, 400)
        let png = try frame.pngData()
        XCTAssertEqual(Array(png.prefix(4)), [0x89, 0x50, 0x4E, 0x47])
        if let directory = ProcessInfo.processInfo.environment["METAL_SIM_RENDERER_PNG_DIR"] {
            try frame.writePNG(to: URL(fileURLWithPath: directory).appendingPathComponent("pose-scene-example.png"))
        }
    }
}
