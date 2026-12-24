import Metal
import MetalKit
import MetalSimOIDN3
import simd
import XCTest
@testable import MetalSimRenderer

@MainActor
final class OIDN3ReconstructionTests: XCTestCase {
    private func device(oidn3: Bool = true) throws -> MTLDevice {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        guard GPUSimRenderer.supportsHQ(device: device) else { throw XCTSkip("HQ unavailable") }
        guard !oidn3 || GPUSimRenderer.supportsOIDN3(device: device) else { throw XCTSkip("OIDN 3 unavailable") }
        return device
    }

    /// A block, a ball that passes in front of it, and a metal cylinder on the built-in floor.
    private func scene(_ device: MTLDevice) throws -> GPUSimPoseScene {
        try GPUSimPoseScene(device: device, bodiesPerWorld: 2, primitives: [
            .init(body: 0, shape: .box(size: SIMD3(1.2, 1.2, 0.5)), localPosition: SIMD3(0, 0, 0.25), color: SIMD3(0.75, 0.73, 0.7)),
            .init(body: 0, shape: .torus(majorRadius: 0.35, minorRadius: 0.09), localPosition: SIMD3(0, 0, 0.95), color: SIMD3(0.2, 0.55, 0.3)),
            .init(body: 1, shape: .sphere(radius: 0.35), color: SIMD3(0.85, 0.25, 0.15)),
        ], meshes: [
            .init(body: 0, mesh: .cylinder(radius: 0.15, length: 1.2), localPosition: SIMD3(-0.9, 0.6, 0.6),
                  color: SIMD3(0.9, 0.7, 0.3), roughness: 0.2, metallic: 1),
        ])
    }

    private func makeHeadless(_ device: MTLDevice, _ scene: GPUSimPoseScene, _ denoiser: GPUSimDenoiser,
                          width: Int = 320, height: Int = 180) throws -> GPUSimHeadlessRenderer {
        let renderer = try GPUSimRenderer(device: device, scene: scene)
        renderer.automaticallyFramesScene = false
        renderer.options = .qualityBeta
        renderer.options.reconstructionScale = 0.5
        renderer.options.denoiser = denoiser
        return GPUSimHeadlessRenderer(renderer: renderer, width: width, height: height)
    }

    /// Camera and ball at a frame of an orbit; the image moves by several pixels per frame.
    private func pose(_ renderer: GPUSimRenderer, _ scene: GPUSimPoseScene, frame: Int) throws {
        let t = Float(frame) / 60, a = 2 * t - 2.7
        let still = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        try scene.setPoses(positions: [.zero, SIMD3(3 * t - 1.6, -1, 0.35)], rotations: [still, still])
        renderer.setCamera(position: SIMD3(3.4 * cos(a), 3.4 * sin(a), 1.7), target: SIMD3(0, 0, 0.4), up: SIMD3(0, 0, 1))
    }

    /// Sums linear HDR textures on the GPU.
    private final class Sum {
        let queue: MTLCommandQueue, pipeline: MTLComputePipelineState, buffer: MTLBuffer, count: Int
        init(_ device: MTLDevice, _ pixels: Int) throws {
            let source = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void add(texture2d<float,access::read> t [[texture(0)]], device float4* o [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
                o[p.y*t.get_width()+p.x] += t.read(p);
            }
            """
            let library = try device.makeLibrary(source: source, options: nil)
            pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "add")))
            queue = try XCTUnwrap(device.makeCommandQueue()); count = pixels
            buffer = try XCTUnwrap(device.makeBuffer(length: pixels * 16, options: .storageModeShared))
            memset(buffer.contents(), 0, buffer.length)
        }
        func add(_ texture: MTLTexture) throws {
            XCTAssertEqual(texture.width * texture.height, count)
            let command = try XCTUnwrap(queue.makeCommandBuffer()), e = try XCTUnwrap(command.makeComputeCommandEncoder())
            e.setComputePipelineState(pipeline); e.setTexture(texture, index: 0); e.setBuffer(buffer, offset: 0, index: 0)
            e.dispatchThreads(MTLSize(width: texture.width, height: texture.height, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            e.endEncoding(); command.commit(); command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }
        /// Returns the mean of `n` textures and starts over.
        func take(_ n: Int) -> [SIMD3<Float>] {
            defer { memset(buffer.contents(), 0, buffer.length) }
            let values = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            return (0..<count).map { SIMD3(values[$0].x, values[$0].y, values[$0].z) / Float(n) }
        }
    }

    func testDenoiserResolvesWithSupportAndLightingMode() {
        XCTAssertEqual(GPUSimRenderOptions().denoiser, .metalFX)
        XCTAssertEqual(GPUSimRenderOptions.qualityBeta.denoiser, .metalFX)
        var options = GPUSimRenderOptions.qualityBeta
        options.denoiser = .oidn3; options.edgeAntialiasing = true
        let resolved = options.resolved(supportsHQ: true, supportsOIDN3: true)
        XCTAssertTrue(resolved.usesOIDN3)
        XCTAssertFalse(resolved.edgeAntialiasing)
        let unsupported = options.resolved(supportsHQ: true, supportsOIDN3: false)
        XCTAssertEqual(unsupported.denoiser, .metalFX)
        XCTAssertEqual(unsupported.lightingMode, .qualityBeta)
        XCTAssertFalse(options.resolved(supportsHQ: false, supportsOIDN3: true).usesOIDN3, "Fast has no denoiser")
        options.rayTracingDenoising = false
        XCTAssertFalse(options.resolved(supportsHQ: true, supportsOIDN3: true).usesOIDN3, "The raw image has no denoiser")
    }

    func testOtherModesDoNotLoadOIDN3() throws {
        let device = try device(oidn3: false), scene = try scene(device)
        let headless = try makeHeadless(device, scene, .metalFX), renderer = headless.renderer
        try pose(renderer, scene, frame: 0)
        _ = try headless.renderSynchronously(frames: 2)
        XCTAssertEqual(renderer.activeDenoiser, .metalFX)
        renderer.options.denoiser = .oidn3; renderer.options.rayTracingDenoising = false
        _ = try headless.renderSynchronously()
        XCTAssertNil(renderer.activeDenoiser)
        renderer.options.lightingMode = .lightweight; renderer.options.rayTracingDenoising = true
        _ = try headless.renderSynchronously()
        XCTAssertNil(renderer.activeDenoiser)
        XCTAssertFalse(renderer.hasLoadedOIDN3)
        renderer.options.lightingMode = .qualityBeta
        _ = try headless.renderSynchronously()
        let supported = GPUSimRenderer.supportsOIDN3(device: device)
        XCTAssertEqual(renderer.activeDenoiser, supported ? .oidn3 : .metalFX)
        XCTAssertEqual(renderer.hasLoadedOIDN3, supported)
    }

    /// The last of 40 frames with moving camera and ball against the average of
    /// 128 unfiltered frames of that moment.
    func testMovingFrameMatchesLongAverage() throws {
        let device = try device(), scene = try scene(device), width = 320, height = 180
        let sum = try Sum(device, width * height)
        for angularRadius: Float in [0, 0.05] {
            let headless = try makeHeadless(device, scene, .oidn3), renderer = headless.renderer
            renderer.options.sunAngularRadius = angularRadius
            _ = try headless.renderSynchronously(frames: 40) { try self.pose(renderer, scene, frame: $0) }
            XCTAssertEqual(renderer.activeDenoiser, .oidn3)
            try sum.add(XCTUnwrap(renderer.oidn3).output)
            let result = sum.take(1)
            let inputSum = try Sum(device, renderer.targetSize.x * renderer.targetSize.y)
            try inputSum.add(XCTUnwrap(renderer.screenSpace.visibility)); let visibility = inputSum.take(1).map(\.y)
            try inputSum.add(XCTUnwrap(renderer.screenSpace.directVisibilityRaw)); let traced = inputSum.take(1).map(\.x)
            XCTAssertEqual(visibility, traced, "The network must get the sun visibility as traced")
            XCTAssertGreaterThan(Set(traced).count, 1)
            renderer.options.reconstructionScale = 1
            for _ in 0..<128 {
                _ = try headless.renderSynchronously()
                try sum.add(XCTUnwrap(renderer.screenSpace.sceneColor))
            }
            let reference = sum.take(128)
            func mean(_ image: [SIMD3<Float>]) -> SIMD3<Float> { image.reduce(.zero, +) / Float(image.count) }
            let brightness = mean(result) / mean(reference)
            // Compare as displayed, without the tone curve: clamped square roots.
            func shown(_ c: SIMD3<Float>) -> SIMD3<Float> { simd_clamp(c, .zero, .one).squareRoot() }
            let error = zip(result, reference).reduce(Float(0)) { $0 + simd_length_squared(shown($1.0) - shown($1.1)) / 3 }
            let psnr = -10 * log10(error / Float(width * height))
            print("OIDN 3, sun radius \(angularRadius): brightness \(brightness), PSNR \(psnr) dB")
            for channel in 0..<3 { XCTAssertEqual(brightness[channel], 1, accuracy: 0.01) }
            // About 35 dB. Reversed motion gives 34, no history 33 and reversed jitter 30.
            XCTAssertGreaterThan(psnr, 34.5)
        }
    }

    /// Dark objects against the sky and in fog must not get a bright outline: no
    /// pixel may be much brighter than all reference pixels around it.
    func testEdgesAgainstSkyAndFogHaveNoBrightOutline() throws {
        let device = try device(), width = 320, height = 180, sum = try Sum(device, width * height)
        for scale: Float in [1, 100] {
            let scene = try GPUSimPoseScene(device: device, bodiesPerWorld: 1, primitives: [
                .init(body: 0, shape: .box(size: SIMD3(0.6, 0.6, 1.6) * scale), localPosition: SIMD3(-0.6, 0, 0) * scale, color: SIMD3(0.05, 0.05, 0.06)),
                .init(body: 0, shape: .torus(majorRadius: 0.5 * scale, minorRadius: 0.15 * scale), localPosition: SIMD3(0.7, 0, 0) * scale, color: SIMD3(0.1, 0.5, 0.2)),
            ])
            let headless = try makeHeadless(device, scene, .oidn3), renderer = headless.renderer
            renderer.sceneLengthScale = scale
            renderer.options.showsGroundPlane = false
            _ = try headless.renderSynchronously(frames: 20) {
                let a = 0.02 * Float($0) - 1.8
                renderer.setCamera(position: SIMD3(3 * cos(a), 3 * sin(a), 0.6) * scale, target: .zero, up: SIMD3(0, 0, 1))
            }
            try sum.add(XCTUnwrap(renderer.oidn3).output)
            let result = sum.take(1)
            renderer.options.reconstructionScale = 1; renderer.options.rayTracingDenoising = false
            for _ in 0..<32 {
                _ = try headless.renderSynchronously()
                try sum.add(XCTUnwrap(renderer.screenSpace.sceneColor))
            }
            let reference = sum.take(32)
            func shown(_ c: SIMD3<Float>) -> SIMD3<Float> { simd_clamp(c, .zero, .one).squareRoot() }
            var excess: Float = 0
            for y in 2..<height - 2 { for x in 2..<width - 2 {
                var limit = SIMD3<Float>.zero
                for j in y - 2...y + 2 { for i in x - 2...x + 2 { limit = simd_max(limit, shown(reference[j * width + i])) } }
                excess = max(excess, (shown(result[y * width + x]) - limit).max())
            } }
            print("OIDN 3, edges at scale \(scale): \(excess) above the reference")
            XCTAssertLessThan(excess, 0.1)
        }
    }

    /// A frame without history equals the first frame of a new renderer, bit for bit.
    func testSwitchCutAndTopologyChangeRestartHistory() throws {
        let device = try device(), scene = try scene(device), sum = try Sum(device, 320 * 180)
        func output(_ headless: GPUSimHeadlessRenderer) throws -> [SIMD3<Float>] {
            headless.renderer.frameIdx = 100 // same noise
            try pose(headless.renderer, scene, frame: 30)
            _ = try headless.renderSynchronously()
            try sum.add(XCTUnwrap(headless.renderer.oidn3).output)
            return sum.take(1)
        }
        let expected = try output(makeHeadless(device, scene, .oidn3))
        func check(_ name: String, matches: Bool = true, first: GPUSimDenoiser = .oidn3,
                   before: (GPUSimRenderer) -> Void = { _ in }, change: (GPUSimRenderer) -> Void) throws {
            let headless = try makeHeadless(device, scene, first)
            before(headless.renderer)
            _ = try headless.renderSynchronously(frames: 3) { try self.pose(headless.renderer, scene, frame: 10 * $0) }
            change(headless.renderer)
            XCTAssertEqual(try output(headless) == expected, matches, name)
        }
        try check("history changes the image", matches: false) { _ in }
        try check("switch", first: .metalFX) { $0.options.denoiser = .oidn3 }
        try check("camera cut") { $0.resetTemporalHistory() }
        let marker = GPUSimRenderInstance(model: matrix_identity_float4x4, color: SIMD4(1, 1, 1, 0), parameters: SIMD4(0, 0, 1, 1))
        try check("topology", before: { $0.auxiliaryInstances = [marker] }) { $0.auxiliaryInstances = [] }
        let headless = try makeHeadless(device, scene, .oidn3)
        _ = try headless.renderSynchronously()
        headless.renderer.options.denoiser = .metalFX
        _ = try headless.renderSynchronously()
        XCTAssertNil(headless.renderer.oidn3, "Working memory goes with the last use")
    }

    func testUnusableSizesAndWeightsThrow() throws {
        let device = try device(), program = try OIDN3Program(device: device)
        for output in [SIMD2(32, 32), SIMD2(200, 64), SIMD2(64, 8194)] {
            XCTAssertThrowsError(try OIDN3Reconstruction(program: program, device: device, inputSize: SIMD2(64, 64), outputSize: output))
        }
        XCTAssertNoThrow(try OIDN3Program.weights(in: OIDN3Program.resourceDirectories))
        XCTAssertThrowsError(try OIDN3Program.weights(in: [FileManager.default.temporaryDirectory]), "An app without the resource bundle must not crash")
        let library = try device.makeLibrary(source: "", options: nil)
        XCTAssertThrowsError(try MSROIDN3Model(library: library, weights: Data(repeating: 7, count: 100)))
    }

    func testOutputTooLargeForOIDN3UsesMetalFX() throws {
        let device = try device(), scene = try scene(device)
        let headless = try makeHeadless(device, scene, .oidn3, width: OIDN3Reconstruction.maximumOutputSide + 64, height: 64)
        try pose(headless.renderer, scene, frame: 0)
        _ = try headless.renderSynchronously()
        XCTAssertEqual(headless.renderer.activeDenoiser, .metalFX)
        XCTAssertFalse(headless.renderer.hasLoadedOIDN3)
    }

    private final class DeformingScene: GPUSimRenderableScene {
        let renderDevice: MTLDevice
        let softRenderSurface: GPUSimSoftRenderSurface?
        let skinnedRenderSurface: GPUSimSkinnedRenderSurface?
        var renderBodyCount: Int { 0 }
        var renderRigidInstanceCount: Int { 0 }
        var rendererStateIsValid: Bool { true }
        var renderSceneRequiresFrameRetirement: Bool { false }
        var renderCameraHint: GPUSimRenderCameraHint { .init() }
        var rigidMeshRenderSurface: GPUSimRigidMeshRenderSurface? { nil }
        var convexDebugRenderSurface: GPUSimConvexDebugRenderSurface? { nil }
        init(_ device: MTLDevice) throws {
            func buffer<T>(_ values: [T]) throws -> MTLBuffer {
                try values.withUnsafeBytes { try XCTUnwrap(device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)) }
            }
            let corners: [SIMD4<Float>] = [SIMD4(-1, -0.5, 0.6, 0), SIMD4(0, -0.5, 0.6, 0), SIMD4(-0.5, 0.8, 1.2, 0)]
            let normal = SIMD4<Float>(0, -0.4, 0.9, 0), triangle = try buffer([UInt32(0), 1, 2])
            renderDevice = device
            softRenderSurface = try .init(triangles: triangle, triangleCount: 1, positions: buffer(corners),
                                          normals: buffer([normal, normal, normal]))
            skinnedRenderSurface = try .init(triangles: triangle, triangleCount: 1, vertices: buffer(corners.map {
                GPUSimSkinRenderVertex(position: $0 + SIMD4(1.2, 0, 0, 0), normal: normal)
            }))
        }
        func encodeRenderInstances(_ commandBuffer: MTLCommandBuffer, instances: MTLBuffer,
                                   colorMode: GPUSimRenderColorMode, appearanceOverrides: MTLBuffer?) throws {}
    }

    /// Soft, skinned and auxiliary geometry, with resizes and switches while
    /// frames are in flight, against the same frames drawn one by one.
    func testFramesInFlightEqualSynchronousFrames() async throws {
        let device = try device(), scene = try DeformingScene(device), sum = try Sum(device, 200 * 150)
        var images: [[SIMD3<Float>]] = []
        for synchronous in [true, false] {
            let renderer = try GPUSimRenderer(device: device, scene: scene)
            renderer.automaticallyFramesScene = false
            renderer.completesFramesSynchronously = synchronous
            renderer.options = .qualityBeta; renderer.options.denoiser = .oidn3; renderer.options.sunAngularRadius = 0.03
            let view = MTKView(frame: CGRect(x: 0, y: 0, width: 200, height: 150), device: device)
            renderer.configure(view)
            view.isPaused = true; view.autoResizeDrawable = false
            let frames = 24, finished = expectation(description: "last frame"); var completed = 0
            renderer.frameCompletionHandler = { _, _ in completed += 1; if completed == frames { finished.fulfill() } }
            for i in 0..<frames {
                view.drawableSize = 8..<16 ~= i ? CGSize(width: 300, height: 200) : CGSize(width: 200, height: 150)
                renderer.options.denoiser = i == 11 ? .metalFX : .oidn3
                renderer.auxiliaryInstances = [.init(primitive: .sphere(radius: 0.2), position: SIMD3(0.03 * Float(i), -1, 0.4), color: SIMD3(0.8, 0.2, 0.2))]
                let a = 0.03 * Float(i) - 1.6
                renderer.setCamera(position: SIMD3(3 * cos(a), 3 * sin(a), 1.8), target: SIMD3(0, 0, 0.5), up: SIMD3(0, 0, 1))
                view.draw()
                XCTAssertNil(renderer.runtimeFailure)
            }
            await fulfillment(of: [finished], timeout: 20)
            try sum.add(XCTUnwrap(renderer.oidn3).output)
            images.append(sum.take(1))
        }
        XCTAssertGreaterThan(Set(images[0].map(\.x)).count, 100)
        XCTAssertTrue(images[0] == images[1])
    }

    func testOddSmallAndChangingSizes() throws {
        let device = try device(), scene = try scene(device)
        for (width, height) in [(301, 203), (65, 127), (32, 18)] {
            let headless = try makeHeadless(device, scene, .oidn3, width: width, height: height), renderer = headless.renderer
            for scale: Float in [0.5, 0.67, 1] {
                renderer.options.reconstructionScale = scale
                let frame = try headless.renderSynchronously(frames: 3) { try self.pose(renderer, scene, frame: $0) }
                XCTAssertEqual(renderer.oidn3?.outputSize, SIMD2(width, height))
                let sum = try Sum(device, width * height)
                try sum.add(XCTUnwrap(renderer.oidn3).output)
                XCTAssertTrue(sum.take(1).allSatisfy { ($0.x + $0.y + $0.z).isFinite && $0.min() >= 0 })
                XCTAssertGreaterThan(frame.rgba(x: width / 2, y: height - 1).x, 40, "floor in front of the camera")
            }
        }
    }
}
