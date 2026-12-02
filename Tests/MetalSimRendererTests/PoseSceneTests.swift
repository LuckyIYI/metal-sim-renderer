import Foundation
import ImageIO
import Metal
import XCTest
import simd
@testable import MetalSimRenderer

/// A few boxes, spheres, capsules and a cylinder mesh on the ground plane.
@MainActor
enum PoseSceneFixture {
    static let bodies = 5

    static func primitives() -> [GPUSimPoseScene.Primitive] {
        [
            .init(body: 0, shape: .box(size: SIMD3(0.6, 0.6, 0.6)), color: SIMD3(0.85, 0.32, 0.22)),
            .init(body: 1, shape: .sphere(radius: 0.35), color: SIMD3(0.25, 0.55, 0.85)),
            .init(body: 2, shape: .capsule(length: 0.6, radius: 0.2), color: SIMD3(0.35, 0.75, 0.35)),
            .init(body: 3, shape: .box(size: SIMD3(0.3, 0.9, 0.3)),
                  localPosition: SIMD3(0, 0, 0.1), color: SIMD3(0.9, 0.8, 0.3)),
            .init(body: nil, shape: .box(size: SIMD3(3.2, 0.1, 0.05)),
                  localPosition: SIMD3(0, -1.0, 0.025), color: SIMD3(0.5, 0.5, 0.55)),
        ]
    }

    static func meshes() -> [GPUSimPoseScene.Mesh] {
        [.init(body: 4, mesh: .cylinder(radius: 0.25, length: 0.7), color: SIMD3(0.7, 0.4, 0.8),
               roughness: 0.3, metallic: 0.2)]
    }

    static func positions(time: Float = 0) -> [SIMD3<Float>] {
        [SIMD3(-1.0, 0.2, 0.3), SIMD3(-0.1, 0.3, 0.35 + 0.1 * time), SIMD3(0.8, 0.2, 0.5),
         SIMD3(0.2, -0.5, 0.15), SIMD3(1.3, -0.4, 0.35)]
    }

    static func rotations(time: Float = 0) -> [simd_quatf] {
        [simd_quatf(angle: 0.4 + time, axis: SIMD3(0, 0, 1)),
         simd_quatf(angle: 0, axis: SIMD3(0, 0, 1)),
         simd_quatf(angle: 1.2, axis: SIMD3(1, 0, 0)),
         simd_quatf(angle: -0.3, axis: SIMD3(0, 0, 1)),
         simd_quatf(angle: 0.3, axis: normalize(SIMD3(1, 1, 0)))]
    }

    static func scene(device: MTLDevice, worldCount: Int = 1) throws -> GPUSimPoseScene {
        try GPUSimPoseScene(device: device, bodiesPerWorld: bodies, primitives: primitives(),
                            meshes: meshes(), worldCount: worldCount)
    }

    static func configure(_ renderer: GPUSimRenderer) {
        renderer.automaticallyFramesScene = false
        renderer.setCamera(position: SIMD3(1.6, -3.6, 2.2), target: SIMD3(0.1, 0, 0.3))
    }
}

@MainActor
final class PoseSceneTests: XCTestCase {
    private func device() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal is unavailable") }
        return device
    }

    private func render(_ scene: GPUSimPoseScene, width: Int = 192, height: Int = 128,
                        options: GPUSimRenderOptions = .lightweight) throws -> GPUSimFramePixels {
        let headless = try GPUSimHeadlessRenderer(device: scene.renderDevice, scene: scene,
                                                  width: width, height: height)
        headless.renderer.options = options
        PoseSceneFixture.configure(headless.renderer)
        return try headless.renderSynchronously(frames: 2)
    }

    func testCPUAndGPUBufferPosesRenderTheSameImage() throws {
        let device = try device()
        let positions = PoseSceneFixture.positions()
        let rotations = PoseSceneFixture.rotations()

        let cpu = try PoseSceneFixture.scene(device: device)
        try cpu.setPoses(positions: positions, rotations: rotations)
        let cpuFrame = try render(cpu)

        let gpu = try PoseSceneFixture.scene(device: device)
        let packedPositions = positions.map { SIMD4($0, 1) }
        // Unnormalized rotations must render like their normalized values.
        let packedRotations = rotations.map { $0.vector * 3 }
        guard let positionBuffer = device.makeBuffer(
                bytes: [SIMD4<Float>(repeating: 9)] + packedPositions,
                length: (packedPositions.count + 1) * 16, options: .storageModeShared),
              let rotationBuffer = device.makeBuffer(
                bytes: packedRotations, length: packedRotations.count * 16, options: .storageModeShared)
        else { return XCTFail("could not allocate pose buffers") }
        try gpu.bindPoseBuffers(positions: positionBuffer, rotations: rotationBuffer, positionsOffset: 16)
        XCTAssertTrue(gpu.usesBoundPoseBuffers)
        XCTAssertNil(gpu.renderContentBounds, "bound GPU poses are never read on the CPU")
        gpu.contentBounds = cpu.renderContentBounds
        let gpuFrame = try render(gpu)

        XCTAssertEqual(cpuFrame.width, 192)
        XCTAssertEqual(cpuFrame.height, 128)
        XCTAssertEqual(cpuFrame.pixels, gpuFrame.pixels, "CPU and GPU pose paths must produce identical pixels")
        XCTAssertGreaterThan(Set(stride(from: 0, to: cpuFrame.pixels.count, by: 4).map {
            cpuFrame.pixels[$0] }).count, 16, "the fixture must render visible content")

        // Moving a body through the bound buffer changes the image.
        positionBuffer.contents().advanced(by: 16).storeBytes(of: SIMD4<Float>(-1, 0.2, 1.6, 0), as: SIMD4<Float>.self)
        let before = gpu.stateRevision
        gpu.posesDidChange()
        XCTAssertGreaterThan(gpu.stateRevision, before)
        XCTAssertNotEqual(try render(gpu).pixels, gpuFrame.pixels)
    }

    func testMultiWorldInstancingMatchesFlattenedScene() throws {
        let device = try device()
        let worlds = 3
        let offsets = (0..<worlds).map { SIMD3<Float>(0, Float($0) * 1.8 - 1.8, 0) }
        let batched = try GPUSimPoseScene(
            device: device, bodiesPerWorld: PoseSceneFixture.bodies,
            primitives: PoseSceneFixture.primitives(), meshes: PoseSceneFixture.meshes(),
            worldCount: worlds)
        XCTAssertEqual(batched.renderBodyCount, worlds * PoseSceneFixture.bodies)
        XCTAssertEqual(batched.renderRigidInstanceCount, worlds * PoseSceneFixture.primitives().count)
        XCTAssertEqual(batched.rigidMeshRenderSurface?.instanceCount, worlds)
        XCTAssertEqual(batched.rigidMeshRenderSurface?.bodiesPerInstance, PoseSceneFixture.bodies)
        XCTAssertFalse(batched.renderSupportsRayTracing)
        batched.worldOffsets = offsets
        var positions: [SIMD3<Float>] = [], rotations: [simd_quatf] = []
        for world in 0..<worlds {
            positions += PoseSceneFixture.positions(time: Float(world)).map { $0 }
            rotations += PoseSceneFixture.rotations(time: Float(world))
        }
        try batched.setPoses(positions: positions, rotations: rotations)

        // The same content authored as one world with every body explicit.
        let b = PoseSceneFixture.bodies
        var primitives: [GPUSimPoseScene.Primitive] = []
        var meshes: [GPUSimPoseScene.Mesh] = []
        for world in 0..<worlds {
            for var p in PoseSceneFixture.primitives() {
                if let body = p.body { p.body = body + world * b } else { p.localPosition += offsets[world] }
                primitives.append(p)
            }
            for var m in PoseSceneFixture.meshes() { m.body += world * b; meshes.append(m) }
        }
        // Keep the flattened draw order identical: world-fixed primitives
        // were interleaved above exactly as the batched kernel writes them.
        let flat = try GPUSimPoseScene(device: device, bodiesPerWorld: worlds * b,
                                       primitives: primitives, meshes: meshes)
        let flatPositions = positions.enumerated().map { $0.element + offsets[$0.offset / b] }
        try flat.setPoses(positions: flatPositions, rotations: rotations)

        let batchedBounds = try XCTUnwrap(batched.renderContentBounds)
        let flatBounds = try XCTUnwrap(flat.renderContentBounds)
        XCTAssertLessThan(simd_distance(batchedBounds.center, flatBounds.center), 1e-4)
        XCTAssertEqual(batchedBounds.radius, flatBounds.radius, accuracy: 1e-4)
        let batchedFrame = try render(batched)
        let flatFrame = try render(flat)
        let differing = zip(batchedFrame.pixels, flatFrame.pixels).filter { abs(Int($0) - Int($1)) > 2 }.count
        XCTAssertLessThanOrEqual(differing, batchedFrame.pixels.count / 1000,
                                 "instanced worlds must render like explicit copies")
    }

    func testBodyAppearanceIsEncodedIntoPublicInstanceABI() throws {
        let device = try device()
        let scene = try GPUSimPoseScene(device: device, bodiesPerWorld: 1, primitives: [
            .init(body: 0, shape: .box(size: SIMD3(repeating: 0.2)))])
        try scene.setPose(body: 0, position: SIMD3(0, 0, 1), rotation: simd_quatf(angle: 0, axis: SIMD3(0, 0, 1)))
        guard let queue = device.makeCommandQueue(),
              let command = queue.makeCommandBuffer(),
              let instances = device.makeBuffer(length: MemoryLayout<GPUSimRenderInstance>.stride,
                                                options: .storageModeShared),
              let appearances = device.makeBuffer(length: MemoryLayout<GPUSimRenderAppearance>.stride,
                                                  options: .storageModeShared)
        else { return XCTFail("could not allocate Metal test resources") }
        appearances.contents().bindMemory(to: GPUSimRenderAppearance.self, capacity: 1).pointee =
            GPUSimRenderAppearance(color: SIMD3(0.1, 0.3, 0.7), emissive: SIMD3(3, 2, 1))
        try scene.encodeRenderInstances(command, instances: instances, colorMode: .bodyIndex,
                                        appearanceOverrides: appearances)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let instance = instances.contents().bindMemory(to: GPUSimRenderInstance.self, capacity: 1).pointee
        XCTAssertEqual(instance.color, SIMD4(0.1, 0.3, 0.7, 0))
        XCTAssertEqual(instance.material, SIMD4(3, 2, 1, 1))
        XCTAssertEqual(instance.model.columns.3, SIMD4(0, 0, 1, 1))
        XCTAssertEqual(instance.model.columns.0.x, 0.2, accuracy: 1e-6)
        XCTAssertEqual(instance.parameters.w, 1, "body-attached primitives are dynamic shadow casters")
    }

    func testPrimitiveTransformsMatchTheAuxiliaryInstanceBuilder() throws {
        let device = try device()
        let local = simd_quatf(angle: 0.7, axis: normalize(SIMD3(1, 2, 3)))
        let pose = simd_quatf(angle: -1.1, axis: normalize(SIMD3(0, 1, 1)))
        let shapes: [GPUSimRenderPrimitive] = [.box(size: SIMD3(0.3, 0.4, 0.5)), .sphere(radius: 0.25),
                                               .capsule(length: 0.5, radius: 0.1),
                                               .torus(majorRadius: 0.3, minorRadius: 0.05)]
        let scene = try GPUSimPoseScene(device: device, bodiesPerWorld: 1, primitives: shapes.map {
            .init(body: 0, shape: $0, localPosition: SIMD3(0.1, 0.2, 0.3), localRotation: local,
                  color: SIMD3(0.2, 0.4, 0.6), emissive: SIMD3(0.5, 0, 0))
        })
        let position = SIMD3<Float>(1, -2, 0.5)
        try scene.setPoses(positions: [position], rotations: [pose])
        guard let queue = device.makeCommandQueue(), let command = queue.makeCommandBuffer(),
              let instances = device.makeBuffer(length: shapes.count * MemoryLayout<GPUSimRenderInstance>.stride,
                                                options: .storageModeShared)
        else { return XCTFail("could not allocate Metal test resources") }
        try scene.encodeRenderInstances(command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
        command.commit()
        command.waitUntilCompleted()
        let output = instances.contents().bindMemory(to: GPUSimRenderInstance.self, capacity: shapes.count)
        for (i, shape) in shapes.enumerated() {
            let expected = GPUSimRenderInstance(
                primitive: shape, position: position + pose.act(SIMD3(0.1, 0.2, 0.3)), rotation: pose * local,
                color: SIMD3(0.2, 0.4, 0.6), emissive: SIMD3(0.5, 0, 0), castsShadow: true)
            for c in 0..<4 {
                XCTAssertLessThan(simd_distance(output[i].model[c], expected.model[c]), 1e-5, "shape \(i) column \(c)")
            }
            XCTAssertEqual(output[i].color, expected.color)
            XCTAssertEqual(output[i].parameters, expected.parameters)
            XCTAssertEqual(output[i].material, expected.material)
        }
    }

    func testValidationAndRevisions() throws {
        let device = try device()
        XCTAssertThrowsError(try GPUSimPoseScene(device: device, bodiesPerWorld: 1, primitives: [
            .init(body: 1, shape: .sphere(radius: 1))]))
        XCTAssertThrowsError(try GPUSimPoseScene(device: device, bodiesPerWorld: 1, primitives: [], meshes: [
            .init(body: 0, mesh: GPUSimTriangleMesh(vertices: [.zero], triangles: [(0, 0, 3)]))]))
        let scene = try PoseSceneFixture.scene(device: device, worldCount: 2)
        XCTAssertEqual(scene.poseCount, 10)
        XCTAssertThrowsError(try scene.setPoses(positions: PoseSceneFixture.positions(),
                                                rotations: PoseSceneFixture.rotations()))
        let revision = scene.stateRevision
        XCTAssertThrowsError(try scene.setPose(body: 0, world: 1, position: SIMD3(.nan, 0, 0),
                                               rotation: simd_quatf(vector: SIMD4(0, 0, 0, 1))))
        XCTAssertThrowsError(try scene.setPose(body: 0, position: .zero, rotation: simd_quatf(vector: .zero)))
        XCTAssertEqual(scene.stateRevision, revision, "rejected poses do not advance the revision")
        try scene.setPose(body: 2, world: 1, position: SIMD3(1, 2, 3), rotation: simd_quatf(angle: 1, axis: SIMD3(0, 0, 1)))
        XCTAssertGreaterThan(scene.stateRevision, revision)
        XCTAssertEqual(scene.cpuPose(body: 2, world: 1).position, SIMD3(1, 2, 3))
        XCTAssertEqual(scene.renderStateRevision, scene.stateRevision)
        guard let small = device.makeBuffer(length: 16, options: .storageModeShared) else { return XCTFail() }
        XCTAssertThrowsError(try scene.bindPoseBuffers(positions: small, rotations: small))
        XCTAssertFalse(scene.usesBoundPoseBuffers)
        let mesh = GPUSimTriangleMesh(vertices: [.zero, SIMD3(1, 0, 0), SIMD3(0, 1, 0)], triangles: [(0, 1, 2)])
        XCTAssertEqual(mesh.normals, Array(repeating: SIMD3(0, 0, 1), count: 3), "missing normals are computed")
    }
}

@MainActor
final class HeadlessRenderingTests: XCTestCase {
    func testHeadlessRendererProducesPixelsAndPNG() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal is unavailable") }
        let scene = try PoseSceneFixture.scene(device: device)
        try scene.setPoses(positions: PoseSceneFixture.positions(), rotations: PoseSceneFixture.rotations())
        let headless = try GPUSimHeadlessRenderer(device: device, scene: scene, width: 320, height: 200)
        PoseSceneFixture.configure(headless.renderer)
        var updates: [Int] = []
        let frame = try await headless.render(frames: 3) { index in
            updates.append(index)
            try scene.setPoses(positions: PoseSceneFixture.positions(time: Float(index)),
                               rotations: PoseSceneFixture.rotations(time: Float(index)))
        }
        XCTAssertEqual(updates, [0, 1, 2])
        XCTAssertEqual(frame.width, 320)
        XCTAssertEqual(frame.height, 200)
        XCTAssertEqual(frame.pixels.count, 320 * 200 * 4)
        XCTAssertEqual(frame.rgbaBytes.count, frame.pixels.count)
        let center = frame.rgba(x: 160, y: 100)
        XCTAssertEqual(center.w, 255)

        let directory = ProcessInfo.processInfo.environment["METAL_SIM_RENDERER_PNG_DIR"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) } ?? FileManager.default.temporaryDirectory
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("pose-scene.png")
        try frame.writePNG(to: url)
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        XCTAssertEqual(image.width, 320)
        XCTAssertEqual(image.height, 200)

        // The synchronous entry point agrees with the async one for a still scene.
        let again = try headless.renderSynchronously()
        let still = try await headless.render()
        XCTAssertEqual(again.pixels, still.pixels)
        XCTAssertGreaterThan(still.frameNumber, again.frameNumber)
    }
}
