import Metal
import simd
@testable import MetalSimRenderer

/// Builds a ``GPUSimPoseScene`` the way the renderer's tests used to build
/// solver scenes: each body carries one box primitive of `size` (as a solver
/// renders a body's own collider) and meshes are attached in body-local space.
struct TestSceneBuilder {
    private(set) var primitives: [GPUSimPoseScene.Primitive] = []
    private(set) var meshes: [GPUSimPoseScene.Mesh] = []
    private(set) var positions: [SIMD3<Float>] = []

    @discardableResult
    mutating func addBody(size: SIMD3<Float>, position: SIMD3<Float>) -> Int {
        let body = positions.count
        positions.append(position)
        primitives.append(.init(body: body, shape: .box(size: size)))
        return body
    }

    mutating func addRigidMesh(_ mesh: GPUSimPoseScene.Mesh) { meshes.append(mesh) }

    @MainActor
    func build(device: MTLDevice) throws -> GPUSimPoseScene {
        let scene = try GPUSimPoseScene(device: device, bodiesPerWorld: positions.count,
                                        primitives: primitives, meshes: meshes)
        try scene.setPoses(positions: positions,
                           rotations: Array(repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: positions.count))
        return scene
    }
}
