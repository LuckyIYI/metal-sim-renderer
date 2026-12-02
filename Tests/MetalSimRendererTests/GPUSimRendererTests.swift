import Metal
import MetalKit
import XCTest
#if os(macOS)
import AppKit
#endif
@testable import MetalSimRenderer

@MainActor
private final class MinimalRenderSource: GPUSimRendererSource {
    var renderScene: (any GPUSimRenderableScene)?
    var failures: [String] = []
    var completedFrames = 0
    func rendererDidCompleteFrame() { completedFrames += 1 }
    func rendererDidFail(_ message: String) { failures.append(message) }
}

@MainActor
private final class RecoverableRenderScene: GPUSimRenderableScene {
    let renderDevice: MTLDevice
    var fail = false
    var retires = true
    var encodes = 0
    init(_ device: MTLDevice) { renderDevice = device }
    var renderBodyCount: Int { 0 }
    var renderRigidInstanceCount: Int { 0 }
    var rendererStateIsValid: Bool { true }
    var renderSceneRequiresFrameRetirement: Bool { retires }
    var renderCameraHint: GPUSimRenderCameraHint { .init(distance: 10, target: .zero, azimuth: 0, elevation: 0.5) }
    var softRenderSurface: GPUSimSoftRenderSurface? { nil }
    var skinnedRenderSurface: GPUSimSkinnedRenderSurface? { nil }
    var rigidMeshRenderSurface: GPUSimRigidMeshRenderSurface? { nil }
    var convexDebugRenderSurface: GPUSimConvexDebugRenderSurface? { nil }
    func encodeRenderInstances(_ commandBuffer: MTLCommandBuffer, instances: MTLBuffer,
                               colorMode: GPUSimRenderColorMode, appearanceOverrides: MTLBuffer?) throws {
        encodes += 1
        if fail { throw NSError(domain: "scene-switch-test", code: 1) }
    }
}

@MainActor
final class GPUSimRendererTests: XCTestCase {
    #if os(macOS)
    func testNewSceneRecoversRendererAndIgnoresQueuedOldFailure() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal is unavailable")
        }
        _ = NSApplication.shared
        let window = NSWindow(contentRect: NSRect(x: 50, y: 50, width: 160, height: 120),
                              styleMask: [.borderless], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }
        let view = MTKView(frame: window.contentView!.bounds, device: device)
        view.isPaused = true
        window.contentView = view
        window.orderFrontRegardless()
        let source = MinimalRenderSource()
        let bad = RecoverableRenderScene(device)
        bad.fail = true
        source.renderScene = bad
        let renderer = try GPUSimRenderer(device: device, source: source)
        renderer.configure(view)
        CATransaction.flush()
        try XCTSkipUnless(view.currentDrawable != nil, "Scene-switch test needs a window-backed Metal drawable")
        view.draw()
        XCTAssertNotNil(renderer.runtimeFailure)
        view.draw()
        XCTAssertEqual(bad.encodes, 1, "A failed scene must remain stopped")
        source.renderScene = nil // Asynchronous app rebuild gap.
        view.draw()
        let good = RecoverableRenderScene(device)
        source.renderScene = good // Same camera revision, fresh scene.
        var completed = 0
        renderer.frameCompletionHandler = { _, _ in completed += 1 }
        view.draw()
        XCTAssertNil(renderer.runtimeFailure)
        XCTAssertEqual(good.encodes, 1)
        XCTAssertEqual(completed, 1)
        // The first failure's deferred notification must not pause this scene.
        await Task.yield()
        XCTAssertTrue(source.failures.isEmpty)
        view.draw()
        XCTAssertEqual(completed, 2)
        let pipelined = RecoverableRenderScene(device)
        pipelined.retires = false
        source.renderScene = pipelined
        view.draw()
        source.renderScene = good
        // A completed old GPU frame must not call into the replacement scene,
        // even before the renderer observes that replacement on its next draw.
        try await Task.sleep(nanoseconds: 100_000_000)
        XCTAssertEqual(completed, 2)
        XCTAssertTrue(source.failures.isEmpty)
        view.draw()
        XCTAssertEqual(completed, 3)
        XCTAssertEqual(source.completedFrames, 3)
        // Frame timing must also work without asking for image readbacks.
        renderer.frameCompletionHandler = nil
        view.draw()
        XCTAssertEqual(source.completedFrames, 4)
        XCTAssertEqual(completed, 3)
        renderer.frameCompletionHandler = { _, _ in completed += 1 }

        renderer.source = nil
        try renderer.setScene(bad)
        view.draw()
        XCTAssertNotNil(renderer.runtimeFailure)
        try renderer.setScene(bad, resetCamera: false)
        XCTAssertNotNil(renderer.runtimeFailure, "Same failed scene is not an implicit retry")
        try renderer.setScene(good)
        view.draw()
        XCTAssertNil(renderer.runtimeFailure)
        XCTAssertEqual(completed, 4)
    }
    #endif
    func testNormalDiagnosticBypassesEveryHDRRoute() {
        for options in [GPUSimRenderOptions.lightweight, .qualityBeta,
                        GPUSimRenderOptions(screenSpaceReflections: true)] {
            var exposed = options
            exposed.displayExposure = 4
            let diagnostic = exposed.diagnosticOptions(enabled: true)
            XCTAssertFalse(diagnostic.usesHDR)
            XCTAssertFalse(diagnostic.usesRayTracing)
            XCTAssertEqual(diagnostic.reconstruction, .legacy)
            XCTAssertFalse(diagnostic.ambientOcclusion)
            XCTAssertFalse(diagnostic.contactShadows)
            XCTAssertFalse(diagnostic.edgeAntialiasing)
            XCTAssertEqual(exposed.diagnosticOptions(enabled: false), exposed)
        }
    }

    func testDefaultOptionsAreMinimal() {
        XCTAssertEqual(GPUSimRenderOptions(), GPUSimRenderOptions(
            colorMode: .bodyIndex,
            showConvexCollisionGeometry: false,
            convexCollisionWireframe: true
        ))
        XCTAssertEqual(MemoryLayout<GPUSimRenderInstance>.stride, 112)
        XCTAssertEqual(MemoryLayout<GPUSimRenderAppearance>.stride, 32)
        XCTAssertEqual(MemoryLayout<GPUSimSkinRenderVertex>.stride, 32)
        XCTAssertEqual(MemoryLayout<GPUSimRigidMeshRenderVertex>.stride, 64)
        // Mirrors MSL `MaterialRecord`; the GPU indexes records[id-1] by this stride.
        XCTAssertEqual(MemoryLayout<GPUSimMaterialLibrary.Record>.stride, 144)
    }

    func testLiveSourceDefaultsRequireOnlyAScene() {
        let source = MinimalRenderSource()
        XCTAssertNil(source.renderScene)
        XCTAssertEqual(source.rendererOptions, GPUSimRenderOptions())
        XCTAssertEqual(source.rendererBodyAppearances, [:])
        XCTAssertTrue(source.rendererAuxiliaryInstances.isEmpty)
        XCTAssertEqual(source.rendererSceneRevision, 0)
        source.rendererWillDrawFrame()
        source.rendererDidFail("ignored by default")
    }

    func testRendererConfiguresRequiredViewFormats() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal is unavailable")
        }
        let renderer = try GPUSimRenderer(device: device)
        let view = MTKView(frame: .zero, device: device)
        renderer.configure(view, preferredFramesPerSecond: 45)

        XCTAssertEqual(view.colorPixelFormat, GPUSimRenderer.colorFormat)
        XCTAssertEqual(view.depthStencilPixelFormat, .invalid)
        XCTAssertEqual(view.sampleCount, 1)
        XCTAssertEqual(view.preferredFramesPerSecond, 45)
        XCTAssertTrue(view.delegate === renderer)
    }

    func testCenterRayIsFiniteAndForwardFacing() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal is unavailable")
        }
        let renderer = try GPUSimRenderer(device: device)
        let ray = renderer.ray(
            at: CGPoint(x: 320, y: 180),
            in: CGSize(width: 640, height: 360)
        )

        XCTAssertTrue(ray.origin.x.isFinite)
        XCTAssertTrue(ray.origin.y.isFinite)
        XCTAssertTrue(ray.origin.z.isFinite)
        XCTAssertGreaterThan(dot(ray.dir, renderer.target - renderer.eyePosition), 0)
    }

    func testApplicationCameraPoseAndMatrixOverride() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal is unavailable")
        }
        let renderer = try GPUSimRenderer(device: device)
        let position = F3(1, -2, 3)
        let target = F3(1.5, 0, 2.5)
        renderer.setCamera(position: position, target: target)

        XCTAssertFalse(renderer.automaticallyFramesScene)
        XCTAssertEqual(renderer.cameraPose?.position, position)
        XCTAssertEqual(renderer.cameraPose?.target, target)
        XCTAssertEqual(renderer.eyePosition, position)

        let view = renderer.viewMatrix
        renderer.setCamera(viewMatrix: view, focusDistance: length(target - position))
        XCTAssertEqual(renderer.eyePosition.x, position.x, accuracy: 1e-5)
        XCTAssertEqual(renderer.eyePosition.y, position.y, accuracy: 1e-5)
        XCTAssertEqual(renderer.eyePosition.z, position.z, accuracy: 1e-5)
        renderer.useOrbitCamera()
        XCTAssertNil(renderer.cameraPose)
    }

    func testAuxiliaryPrimitiveBuilderCarriesAlphaAndEmission() {
        let instance = GPUSimRenderInstance(
            primitive: .sphere(radius: 0.25),
            position: F3(1, 2, 3),
            color: F3(0.2, 0.4, 0.8),
            emissive: F3(2, 1, 0),
            opacity: 0.35)

        XCTAssertEqual(instance.color, SIMD4(0.2, 0.4, 0.8, 1))
        XCTAssertEqual(instance.parameters.z, 0.25)
        XCTAssertEqual(instance.material, SIMD4(2, 1, 0, 0.35))
        XCTAssertEqual(instance.model.columns.3, SIMD4(1, 2, 3, 1))
    }

    func testAuxiliaryRenderOrderPartitionsOpaqueAndSortsTranslucent() {
        func instance(
            _ primitive: GPUSimRenderPrimitive,
            z: Float,
            opacity: Float
        ) -> GPUSimRenderInstance {
            GPUSimRenderInstance(
                primitive: primitive,
                position: F3(0, 0, z),
                color: F3(repeating: 0.5),
                opacity: opacity)
        }

        let order = GPUSimRenderer.auxiliaryRenderOrder([
            instance(.sphere(radius: 1), z: 1, opacity: 0.5),
            instance(.box(size: F3(repeating: 1)), z: 2, opacity: 1),
            instance(.capsule(length: 1, radius: 0.1), z: 9, opacity: 0),
            instance(.torus(majorRadius: 1, minorRadius: 0.1),
                     z: 5, opacity: 0.5),
        ], viewedFrom: .zero)

        XCTAssertEqual(order.opaque.map(\.color.w), [0])
        XCTAssertEqual(order.translucent.map(\.color.w), [2, 1],
                       "translucent primitive types must retain global far-to-near order")
    }
}
