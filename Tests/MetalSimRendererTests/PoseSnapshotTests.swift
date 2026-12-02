import Metal
import XCTest
import simd
@testable import MetalSimRenderer

/// Frames read a snapshot of the poses taken when they are encoded, so pose writes right after a
/// draw call (while that frame may still run on the GPU) never reach it, and the draw call does
/// not wait for the GPU.
@MainActor
final class PoseSnapshotTests: XCTestCase {
    func testPoseWritesAfterADrawDoNotReachThatFrame() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal is unavailable") }
        let scene = try PoseSceneFixture.scene(device: device)
        let headless = GPUSimHeadlessRenderer(renderer: try GPUSimRenderer(device: device, scene: scene),
                                              width: 160, height: 96)
        headless.renderer.options = .lightweight
        PoseSceneFixture.configure(headless.renderer)
        let first = PoseSceneFixture.positions()
        let moved = first.map { $0 + SIMD3(0, 0, 0.6) }
        let rotations = PoseSceneFixture.rotations()

        try scene.setPoses(positions: first, rotations: rotations)
        let expected = try headless.renderSynchronously(frames: 1)
        try scene.setPoses(positions: moved, rotations: rotations)
        let other = try headless.renderSynchronously(frames: 1)
        XCTAssertNotEqual(expected.pixels, other.pixels, "the two poses must look different")

        // Pipelined: the draw call returns before the GPU finishes, then the poses change at once.
        XCTAssertFalse(scene.renderSceneRequiresFrameRetirement)
        try scene.setPoses(positions: first, rotations: rotations)
        let frame = try await headless.render(frames: 1, beforeFrame: { _ in }) // warm the pipelined path
        XCTAssertEqual(frame.pixels, expected.pixels)
        var captured: [UInt8]?
        let handler = headless.renderer.frameCompletionHandler
        headless.renderer.frameCompletionHandler = { texture, number in
            handler?(texture, number)
            var bytes = [UInt8](repeating: 0, count: 160 * 96 * 4)
            bytes.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: 160 * 4, from: MTLRegionMake2D(0, 0, 160, 96), mipmapLevel: 0)
            }
            captured = bytes
        }
        headless.view.draw()
        try scene.setPoses(positions: moved, rotations: rotations)
        let deadline = Date().addingTimeInterval(10)
        while captured == nil, Date() < deadline { try await Task.sleep(nanoseconds: 1_000_000) }
        XCTAssertEqual(captured, expected.pixels, "the frame shows the poses it was encoded with")
    }
}
