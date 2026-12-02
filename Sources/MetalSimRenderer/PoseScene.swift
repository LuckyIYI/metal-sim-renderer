import Metal
import simd

/// A renderer-owned triangle mesh in object-local coordinates.
///
/// `triangles` index `vertices`. When `normals` does not have one entry per
/// vertex, smooth area-weighted normals are computed from the triangles.
public struct GPUSimTriangleMesh {
    public var vertices: [SIMD3<Float>]
    public var normals: [SIMD3<Float>]
    public var triangles: [(Int, Int, Int)]

    public init(vertices: [SIMD3<Float>], normals: [SIMD3<Float>] = [],
                triangles: [(Int, Int, Int)]) {
        self.vertices = vertices
        self.normals = normals.count == vertices.count
            ? normals : Self.smoothNormals(vertices: vertices, triangles: triangles)
        self.triangles = triangles
    }

    /// Area-weighted vertex normals; a vertex with no area gets +Z.
    public static func smoothNormals(vertices: [SIMD3<Float>],
                                     triangles: [(Int, Int, Int)]) -> [SIMD3<Float>] {
        var out = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        for (a, b, c) in triangles where vertices.indices.contains(a)
            && vertices.indices.contains(b) && vertices.indices.contains(c) {
            let n = cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            out[a] += n; out[b] += n; out[c] += n
        }
        for i in out.indices {
            let l2 = length_squared(out[i])
            out[i] = l2 > 1e-20 ? out[i] * rsqrt(l2) : SIMD3(0, 0, 1)
        }
        return out
    }

    /// A closed cylinder centred on the origin with its axis along local +Z.
    /// The renderer has no analytic cylinder, so cylinders are meshes.
    public static func cylinder(radius: Float, length: Float, segments: Int = 32) -> GPUSimTriangleMesh {
        precondition(radius > 0 && length > 0 && segments >= 3)
        var v: [SIMD3<Float>] = [], n: [SIMD3<Float>] = [], t: [(Int, Int, Int)] = []
        let h = length * 0.5
        for i in 0..<segments {
            let a = Float(i) / Float(segments) * 2 * .pi
            let d = SIMD3<Float>(cos(a), sin(a), 0)
            v += [d * radius - SIMD3(0, 0, h), d * radius + SIMD3(0, 0, h)]
            n += [d, d]
        }
        for i in 0..<segments {
            let j = (i + 1) % segments
            t += [(2 * i, 2 * j, 2 * j + 1), (2 * i, 2 * j + 1, 2 * i + 1)]
        }
        for (z, sign) in [(-h, Float(-1)), (h, Float(1))] {
            let center = v.count
            v.append(SIMD3(0, 0, z)); n.append(SIMD3(0, 0, sign))
            for i in 0..<segments {
                let a = Float(i) / Float(segments) * 2 * .pi
                v.append(SIMD3(cos(a) * radius, sin(a) * radius, z)); n.append(SIMD3(0, 0, sign))
            }
            for i in 0..<segments {
                let p = center + 1 + i, q = center + 1 + (i + 1) % segments
                t.append(sign > 0 ? (center, p, q) : (center, q, p))
            }
        }
        return GPUSimTriangleMesh(vertices: v, normals: n, triangles: t)
    }
}

/// A solver-neutral scene whose bodies are driven by poses the host supplies.
///
/// Geometry (primitives and meshes attached to bodies) is fixed when the scene
/// is created; only poses change afterwards. Poses come either from CPU arrays
/// (``setPoses(positions:rotations:)``) or from GPU buffers the host binds once
/// and keeps writing (``bindPoseBuffers(positions:rotations:positionsOffset:rotationsOffset:)``).
/// Both paths go through the same GPU kernel, so they render identically.
///
/// Conventions:
/// - World is right-handed with **+Z up** (the renderer's orbit camera, sun
///   and ground plane assume Z up). A Y-up host should rotate its poses.
/// - Units are arbitrary but consistent; defaults assume metres. For small
///   SI scenes set ``GPUSimRenderer/sceneLengthScale``.
/// - Quaternions are `simd_quatf`; in GPU buffers a rotation is a `float4`
///   `(x, y, z, w)` with **w the real part** (the layout of `simd_quatf.vector`).
///   They are normalized when rendered; a zero quaternion renders as identity.
/// - A position in a GPU buffer is a `float4` whose `w` is ignored.
/// - Body `b` of world `w` is element `w * bodiesPerWorld + b` of the pose arrays.
/// - Colors are sRGB albedo in 0...1; emission is linear HDR radiance.
///
/// Batched simulators: give `worldCount > 1`. Geometry is authored once per
/// world and instanced across worlds; ``worldOffsets`` spreads worlds apart
/// for presentation only. All worlds share one camera and one image; this is
/// not per-world camera rendering. Ray-traced (HQ) lighting needs `worldCount == 1`.
///
/// Frames do not wait for each other: when a frame is encoded, the scene
/// copies the current poses into a frame-owned snapshot (one of a ring of
/// ``snapshotCount``, at least the renderer's frames in flight), and the GPU
/// reads only that snapshot. CPU pose updates may therefore follow a draw
/// call immediately. Bound buffers in shared storage are snapshotted on the
/// CPU at encode time, so the host may rewrite them as soon as the draw call
/// returns; bound buffers in private storage are copied on the GPU at the
/// start of the frame, so the host must not write them until that frame
/// completes.
@MainActor
public final class GPUSimPoseScene: GPUSimRenderableScene {
    /// An analytic shape attached to a body.
    public struct Primitive {
        /// Owning body within one world, or nil for geometry fixed in the
        /// world frame (still repeated and offset per world).
        public var body: Int?
        /// Box `size` is full extents. Capsule `length` is the distance
        /// between hemisphere centres, along the local Z axis. Torus lies in
        /// the local XY plane.
        public var shape: GPUSimRenderPrimitive
        public var localPosition: SIMD3<Float>
        public var localRotation: simd_quatf
        /// sRGB albedo in 0...1.
        public var color: SIMD3<Float>
        /// Linear HDR emitted radiance.
        public var emissive: SIMD3<Float>

        public init(body: Int?, shape: GPUSimRenderPrimitive,
                    localPosition: SIMD3<Float> = .zero,
                    localRotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                    color: SIMD3<Float> = SIMD3(0.58, 0.60, 0.66),
                    emissive: SIMD3<Float> = .zero) {
            self.body = body
            self.shape = shape
            self.localPosition = localPosition
            self.localRotation = localRotation
            self.color = color
            self.emissive = emissive
        }
    }

    /// A triangle mesh rigidly attached to a body. Static meshes attach to a
    /// body whose pose never changes (for example a simulator's world body).
    public struct Mesh {
        public var body: Int
        public var mesh: GPUSimTriangleMesh
        public var localPosition: SIMD3<Float>
        public var localRotation: simd_quatf
        /// sRGB albedo in 0...1, multiplied by a material's base color.
        public var color: SIMD3<Float>
        /// Clamped to 0.02...1.
        public var roughness: Float
        /// Clamped to 0...1.
        public var metallic: Float
        /// Empty, or one UV per vertex (top-left origin).
        public var textureCoordinates: [SIMD2<Float>]
        /// One-based index into the renderer's ``GPUSimMaterialLibrary``;
        /// 0 uses `color`, `roughness` and `metallic`.
        public var materialID: UInt32

        public init(body: Int, mesh: GPUSimTriangleMesh,
                    localPosition: SIMD3<Float> = .zero,
                    localRotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                    color: SIMD3<Float> = SIMD3(0.24, 0.28, 0.34),
                    roughness: Float = 0.45, metallic: Float = 0,
                    textureCoordinates: [SIMD2<Float>] = [], materialID: UInt32 = 0) {
            self.body = body
            self.mesh = mesh
            self.localPosition = localPosition
            self.localRotation = localRotation
            self.color = color
            self.roughness = roughness
            self.metallic = metallic
            self.textureCoordinates = textureCoordinates
            self.materialID = materialID
        }
    }

    public enum Failure: Error, Equatable {
        case invalidBody(primitive: Int?, mesh: Int?, body: Int)
        case invalidMesh(Int, String)
        case invalidPrimitive(Int)
        case poseCount(expected: Int, got: Int)
        case invalidPose(index: Int)
        case poseBuffer(String)
        case worldOffsetCount(expected: Int, got: Int)
        case allocation
        case encoder
    }

    /// Bodies in one world.
    public let bodiesPerWorld: Int
    /// Number of worlds sharing this geometry.
    public let worldCount: Int
    /// Total pose entries: `worldCount * bodiesPerWorld`.
    public var poseCount: Int { worldCount * bodiesPerWorld }
    public let primitiveCount: Int
    public let meshCount: Int

    /// Default framing used when the renderer adopts this scene. Nil derives
    /// one from ``contentBounds`` or the current CPU poses.
    public var cameraHint: GPUSimRenderCameraHint?
    /// Bounds used to fit the directional-shadow volume. Nil derives them
    /// from the current CPU poses; with bound GPU poses (which the CPU never
    /// reads) nil means camera-driven shadow fitting.
    public var contentBounds: GPUSimContentBounds?
    /// Presentation-only translation per world (`worldCount` entries).
    public var worldOffsets: [SIMD3<Float>] {
        didSet {
            precondition(worldOffsets.count == worldCount, "worldOffsets needs one entry per world")
            writeOffsets()
            stateRevision &+= 1
        }
    }
    /// Advances whenever poses or world offsets change. The renderer uses it
    /// to skip redundant ray-tracing updates.
    public private(set) var stateRevision: UInt64 = 1
    /// True while poses are read from host-bound GPU buffers.
    public var usesBoundPoseBuffers: Bool { boundPositions != nil }

    public let renderDevice: MTLDevice

    private let primitiveTable: MTLBuffer
    private let localBounds: [(body: Int?, center: SIMD3<Float>, radius: Float)]
    private let meshVertices: MTLBuffer?
    private let meshIndices: MTLBuffer?
    private let meshIndexCount: Int
    private let cpuPositions: MTLBuffer
    private let cpuRotations: MTLBuffer
    private var boundPositions: (buffer: MTLBuffer, offset: Int)?
    private var boundRotations: (buffer: MTLBuffer, offset: Int)?
    private let renderPositions: MTLBuffer
    private let renderRotations: MTLBuffer
    /// Frame-owned copies of the pose source, written at encode time.
    private let snapshots: [(positions: MTLBuffer, rotations: MTLBuffer)]
    private var nextSnapshot = 0
    private let offsets: MTLBuffer

    /// Pose snapshots in the ring: one per frame the renderer keeps in flight.
    public static let snapshotCount = 3
    private let posePipeline: MTLComputePipelineState
    private let primitivePipeline: MTLComputePipelineState

    /// Creates a scene. Every body starts at the identity pose.
    /// - Parameters:
    ///   - bodiesPerWorld: bodies addressable by `Primitive.body` / `Mesh.body`.
    ///   - worldCount: worlds instanced from the same geometry.
    public init(device: MTLDevice, bodiesPerWorld: Int, primitives: [Primitive],
                meshes: [Mesh] = [], worldCount: Int = 1,
                cameraHint: GPUSimRenderCameraHint? = nil,
                contentBounds: GPUSimContentBounds? = nil) throws {
        precondition(bodiesPerWorld >= 0 && worldCount >= 1)
        precondition(worldCount * max(bodiesPerWorld, 1) < Int(UInt32.max)
                     && worldCount * max(primitives.count, 1) < Int(UInt32.max))
        renderDevice = device
        self.bodiesPerWorld = bodiesPerWorld
        self.worldCount = worldCount
        self.cameraHint = cameraHint
        self.contentBounds = contentBounds
        primitiveCount = primitives.count
        meshCount = meshes.count
        worldOffsets = Array(repeating: .zero, count: worldCount)

        var table: [PrimitiveRecord] = []
        var bounds: [(body: Int?, center: SIMD3<Float>, radius: Float)] = []
        for (index, primitive) in primitives.enumerated() {
            if let body = primitive.body, !(0..<bodiesPerWorld).contains(body) {
                throw Failure.invalidBody(primitive: index, mesh: nil, body: body)
            }
            let q = primitive.localRotation
            guard q.vector.x.isFinite, q.vector.y.isFinite, q.vector.z.isFinite, q.vector.w.isFinite,
                  length_squared(q.vector) > 1e-12,
                  primitive.localPosition.x.isFinite, primitive.localPosition.y.isFinite,
                  primitive.localPosition.z.isFinite else {
                throw Failure.invalidPrimitive(index)
            }
            // Reuse the public instance builder so the per-shape scale,
            // parameters and bounding radius match auxiliary primitives.
            let reference = GPUSimRenderInstance(
                primitive: primitive.shape, position: .zero, color: primitive.color)
            let scale = SIMD3(length(reference.model.columns.0),
                              length(reference.model.columns.1),
                              length(reference.model.columns.2))
            let bodyBits = Float(bitPattern: primitive.body.map(UInt32.init) ?? UInt32.max)
            table.append(PrimitiveRecord(
                localPosition: SIMD4(primitive.localPosition, bodyBits),
                localRotation: q.normalized.vector,
                scaleKind: SIMD4(scale, reference.color.w),
                parameters: SIMD4(reference.parameters.x, reference.parameters.y,
                                  reference.parameters.z, primitive.body == nil ? 0 : 1),
                color: SIMD4(primitive.color, 0),
                emissive: SIMD4(primitive.emissive, 0)))
            bounds.append((primitive.body, primitive.localPosition, reference.parameters.z))
        }

        var vertices: [GPUSimRigidMeshRenderVertex] = []
        var indices: [UInt32] = []
        for (index, mesh) in meshes.enumerated() {
            guard (0..<bodiesPerWorld).contains(mesh.body) else {
                throw Failure.invalidBody(primitive: nil, mesh: index, body: mesh.body)
            }
            let m = mesh.mesh
            guard m.normals.count == m.vertices.count else {
                throw Failure.invalidMesh(index, "normal count differs from vertex count")
            }
            guard mesh.textureCoordinates.isEmpty || mesh.textureCoordinates.count == m.vertices.count else {
                throw Failure.invalidMesh(index, "texture coordinate count differs from vertex count")
            }
            guard mesh.materialID <= 16_777_216 else { throw Failure.invalidMesh(index, "material ID out of range") }
            guard mesh.roughness.isFinite, mesh.metallic.isFinite else {
                throw Failure.invalidMesh(index, "roughness and metallic must be finite")
            }
            let rotation = mesh.localRotation.normalized
            let bodyBits = Float(bitPattern: UInt32(mesh.body))
            let color = SIMD4(mesh.color, min(max(mesh.metallic, 0), 1))
            let base = UInt32(vertices.count)
            var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
            for i in m.vertices.indices {
                let p = mesh.localPosition + rotation.act(m.vertices[i])
                let normal = normalize(rotation.act(m.normals[i]))
                let uv = mesh.textureCoordinates.isEmpty ? SIMD2<Float>.zero : mesh.textureCoordinates[i]
                vertices.append(GPUSimRigidMeshRenderVertex(
                    positionBody: SIMD4(p, bodyBits),
                    normal: SIMD4(normal, min(max(mesh.roughness, 0.02), 1)),
                    color: color,
                    uvMaterial: SIMD4(uv.x, uv.y, Float(mesh.materialID), 0)))
                lo = simd_min(lo, p); hi = simd_max(hi, p)
            }
            for (a, b, c) in m.triangles {
                for k in [a, b, c] {
                    guard m.vertices.indices.contains(k) else {
                        throw Failure.invalidMesh(index, "triangle index \(k) out of range")
                    }
                    indices.append(base + UInt32(k))
                }
            }
            if !m.vertices.isEmpty {
                bounds.append((mesh.body, (lo + hi) * 0.5, length(hi - lo) * 0.5))
            }
        }
        localBounds = bounds
        meshIndexCount = indices.count

        func buffer(_ length: Int, _ options: MTLResourceOptions) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(length, 16), options: options) else {
                throw Failure.allocation
            }
            return b
        }
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            guard !values.isEmpty else { return try buffer(16, .storageModeShared) }
            guard let b = values.withUnsafeBytes({
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }) else { throw Failure.allocation }
            return b
        }
        primitiveTable = try buffer(table)
        primitiveTable.label = "Pose scene primitives"
        if indices.isEmpty {
            meshVertices = nil; meshIndices = nil
        } else {
            meshVertices = try buffer(vertices)
            meshIndices = try buffer(indices)
            meshVertices?.label = "Pose scene mesh vertices"
            meshIndices?.label = "Pose scene mesh indices"
        }
        let poseBytes = worldCount * bodiesPerWorld * 16
        cpuPositions = try buffer(poseBytes, .storageModeShared)
        cpuRotations = try buffer(poseBytes, .storageModeShared)
        renderPositions = try buffer(poseBytes, .storageModePrivate)
        renderRotations = try buffer(poseBytes, .storageModePrivate)
        renderPositions.label = "Pose scene render positions"
        snapshots = try (0..<Self.snapshotCount).map { index in
            let positions = try buffer(poseBytes, .storageModeShared)
            let rotations = try buffer(poseBytes, .storageModeShared)
            positions.label = "Pose scene snapshot positions \(index)"
            rotations.label = "Pose scene snapshot rotations \(index)"
            return (positions, rotations)
        }
        renderRotations.label = "Pose scene render rotations"
        offsets = try buffer(worldCount * 16, .storageModeShared)

        let library = try device.makeLibrary(source: poseSceneShaderSource, options: nil)
        guard let pose = library.makeFunction(name: "pose_scene_poses"),
              let primitive = library.makeFunction(name: "pose_scene_primitives") else {
            throw Failure.encoder
        }
        posePipeline = try device.makeComputePipelineState(function: pose)
        primitivePipeline = try device.makeComputePipelineState(function: primitive)

        let identity = SIMD4<Float>(0, 0, 0, 1)
        let rotations = cpuRotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))
        let positions = cpuPositions.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))
        for i in 0..<poseCount { rotations[i] = identity; positions[i] = .zero }
        writeOffsets()
    }

    // MARK: Poses

    /// Replaces every pose from CPU arrays of `poseCount` entries and switches
    /// back from bound GPU buffers if necessary. Rotations need not be
    /// normalized but must be finite and nonzero.
    public func setPoses(positions: [SIMD3<Float>], rotations: [simd_quatf]) throws {
        guard positions.count == poseCount else { throw Failure.poseCount(expected: poseCount, got: positions.count) }
        guard rotations.count == poseCount else { throw Failure.poseCount(expected: poseCount, got: rotations.count) }
        try validate(positions: positions.lazy.map { SIMD4($0, 0) }, rotations: rotations.lazy.map(\.vector))
        let p = cpuPositions.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))
        let r = cpuRotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))
        for i in 0..<poseCount {
            p[i] = SIMD4(positions[i], 0)
            r[i] = rotations[i].vector
        }
        didWriteCPUPoses()
    }

    /// Packed variant of ``setPoses(positions:rotations:)`` using the GPU
    /// layout: position `xyz` (w ignored) and rotation `(x, y, z, w)`.
    public func setPoses(packedPositions: [SIMD4<Float>], packedRotations: [SIMD4<Float>]) throws {
        guard packedPositions.count == poseCount else { throw Failure.poseCount(expected: poseCount, got: packedPositions.count) }
        guard packedRotations.count == poseCount else { throw Failure.poseCount(expected: poseCount, got: packedRotations.count) }
        try validate(positions: packedPositions, rotations: packedRotations)
        packedPositions.withUnsafeBytes { cpuPositions.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        packedRotations.withUnsafeBytes { cpuRotations.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        didWriteCPUPoses()
    }

    /// Sets one body's pose in the CPU arrays (switching back from bound buffers).
    public func setPose(body: Int, world: Int = 0, position: SIMD3<Float>, rotation: simd_quatf) throws {
        guard (0..<bodiesPerWorld).contains(body), (0..<worldCount).contains(world) else {
            throw Failure.invalidBody(primitive: nil, mesh: nil, body: body)
        }
        let index = world * bodiesPerWorld + body
        try validate(positions: [SIMD4(position, 0)], rotations: [rotation.vector], base: index)
        cpuPositions.contents().bindMemory(to: SIMD4<Float>.self, capacity: poseCount)[index] = SIMD4(position, 0)
        cpuRotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: poseCount)[index] = rotation.vector
        didWriteCPUPoses()
    }

    /// Reads poses directly from host-owned GPU buffers of packed `float4`
    /// positions and `(x, y, z, w)` rotations, `poseCount` entries each,
    /// starting at the given byte offsets. No copy is made on the CPU; the
    /// buffers are read on the GPU each frame. Call ``posesDidChange()`` after
    /// the host writes new poses so ray-traced caches refresh.
    public func bindPoseBuffers(positions: MTLBuffer, rotations: MTLBuffer,
                                positionsOffset: Int = 0, rotationsOffset: Int = 0) throws {
        let bytes = poseCount * 16
        for (name, buffer, offset) in [("positions", positions, positionsOffset), ("rotations", rotations, rotationsOffset)] {
            guard buffer.device.registryID == renderDevice.registryID else {
                throw Failure.poseBuffer("\(name) buffer belongs to another device")
            }
            guard offset >= 0, offset % 16 == 0, offset + bytes <= buffer.length else {
                throw Failure.poseBuffer("\(name) buffer needs \(bytes) bytes at a 16-byte aligned offset \(offset); it has \(buffer.length)")
            }
        }
        boundPositions = (positions, positionsOffset)
        boundRotations = (rotations, rotationsOffset)
        stateRevision &+= 1
    }

    /// Stops reading bound buffers; the CPU poses last set are used again.
    public func unbindPoseBuffers() {
        boundPositions = nil
        boundRotations = nil
        stateRevision &+= 1
    }

    /// Records that the bound GPU pose buffers were rewritten.
    public func posesDidChange() { stateRevision &+= 1 }

    private func validate<P: Sequence, R: Sequence>(positions: P, rotations: R, base: Int = 0) throws
    where P.Element == SIMD4<Float>, R.Element == SIMD4<Float> {
        for (i, p) in positions.enumerated() where !(p.x.isFinite && p.y.isFinite && p.z.isFinite) {
            throw Failure.invalidPose(index: base + i)
        }
        for (i, q) in rotations.enumerated() {
            let n = length_squared(q)
            guard n.isFinite, n > 1e-12 else { throw Failure.invalidPose(index: base + i) }
        }
    }

    private func didWriteCPUPoses() {
        boundPositions = nil
        boundRotations = nil
        stateRevision &+= 1
    }

    private func writeOffsets() {
        let o = offsets.contents().bindMemory(to: SIMD4<Float>.self, capacity: worldCount)
        for (i, offset) in worldOffsets.enumerated() { o[i] = SIMD4(offset, 0) }
    }

    /// The CPU-side pose of one body (the last values set from the CPU).
    public func cpuPose(body: Int, world: Int = 0) -> (position: SIMD3<Float>, rotation: simd_quatf) {
        let i = world * bodiesPerWorld + body
        let p = cpuPositions.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))[i]
        let r = cpuRotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: max(poseCount, 1))[i]
        return (SIMD3(p.x, p.y, p.z), simd_quatf(vector: r))
    }

    // MARK: GPUSimRenderableScene

    public var renderBodyCount: Int { poseCount }
    public var renderRigidInstanceCount: Int { primitiveCount * worldCount }
    public var renderGeometryRevision: UInt64 { 0 }
    public var renderStateRevision: UInt64? { stateRevision }
    public var rendererStateIsValid: Bool { true }
    public var renderSupportsRayTracing: Bool { worldCount == 1 }
    /// Every frame reads its own pose snapshot, so frames need not retire
    /// before the draw call returns.
    public var renderSceneRequiresFrameRetirement: Bool { false }
    public var softRenderSurface: GPUSimSoftRenderSurface? { nil }
    public var skinnedRenderSurface: GPUSimSkinnedRenderSurface? { nil }
    public var convexDebugRenderSurface: GPUSimConvexDebugRenderSurface? { nil }

    public var rigidMeshRenderSurface: GPUSimRigidMeshRenderSurface? {
        guard let meshVertices, let meshIndices else { return nil }
        return GPUSimRigidMeshRenderSurface(
            vertices: meshVertices, indices: meshIndices, indexCount: meshIndexCount,
            positions: renderPositions, rotations: renderRotations,
            instanceCount: worldCount, bodiesPerInstance: worldCount > 1 ? bodiesPerWorld : 0)
    }

    public var renderContentBounds: GPUSimContentBounds? {
        if let contentBounds { return contentBounds }
        guard !usesBoundPoseBuffers, !localBounds.isEmpty else { return nil }
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude), hi = -lo
        for world in 0..<worldCount {
            for item in localBounds {
                var center = item.center
                if let body = item.body {
                    let pose = cpuPose(body: body, world: world)
                    center = pose.position + pose.rotation.normalized.act(center)
                }
                center += worldOffsets[world]
                lo = simd_min(lo, center - item.radius)
                hi = simd_max(hi, center + item.radius)
            }
        }
        return GPUSimContentBounds(center: (lo + hi) * 0.5, radius: length(hi - lo) * 0.5)
    }

    public var renderCameraHint: GPUSimRenderCameraHint {
        if let cameraHint { return cameraHint }
        guard let bounds = renderContentBounds else { return GPUSimRenderCameraHint() }
        return GPUSimRenderCameraHint(distance: max(bounds.radius * 2.8, 0.5), target: bounds.center)
    }

    public func encodeRenderInstances(_ commandBuffer: MTLCommandBuffer, instances: MTLBuffer,
                                      colorMode: GPUSimRenderColorMode,
                                      appearanceOverrides: MTLBuffer?) throws {
        _ = colorMode // pose scenes carry no constraint-graph colors
        let stride = MemoryLayout<GPUSimRenderInstance>.stride
        guard instances.length >= renderRigidInstanceCount * stride else {
            throw Failure.poseBuffer("instance buffer is too small")
        }
        if let appearanceOverrides,
           appearanceOverrides.length < poseCount * MemoryLayout<GPUSimRenderAppearance>.stride {
            throw Failure.poseBuffer("appearance buffer is too small")
        }
        guard poseCount > 0 || renderRigidInstanceCount > 0 else { return }
        let snapshot = try takeSnapshot(into: commandBuffer)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else { throw Failure.encoder }
        encoder.label = "Pose scene instances"
        let positions = (buffer: snapshot.positions, offset: 0)
        let rotations = (buffer: snapshot.rotations, offset: 0)
        var counts = SIMD4<UInt32>(UInt32(bodiesPerWorld), UInt32(worldCount),
                                   UInt32(primitiveCount), appearanceOverrides == nil ? 0 : 1)
        encoder.setBuffer(positions.buffer, offset: positions.offset, index: 0)
        encoder.setBuffer(rotations.buffer, offset: rotations.offset, index: 1)
        encoder.setBuffer(offsets, offset: 0, index: 2)
        encoder.setBytes(&counts, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
        if poseCount > 0 {
            encoder.setComputePipelineState(posePipeline)
            encoder.setBuffer(renderPositions, offset: 0, index: 4)
            encoder.setBuffer(renderRotations, offset: 0, index: 5)
            encoder.dispatchThreads(MTLSize(width: bodiesPerWorld, height: worldCount, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        if renderRigidInstanceCount > 0 {
            encoder.setComputePipelineState(primitivePipeline)
            encoder.setBuffer(primitiveTable, offset: 0, index: 4)
            encoder.setBuffer(instances, offset: 0, index: 5)
            encoder.setBuffer(appearanceOverrides ?? primitiveTable, offset: 0, index: 6)
            encoder.dispatchThreads(MTLSize(width: primitiveCount, height: worldCount, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        encoder.endEncoding()
    }
}

extension GPUSimPoseScene {
    /// Copies the current pose source into the next frame-owned snapshot: on the CPU for host
    /// arrays and shared bound buffers, with a blit at the start of `commandBuffer` otherwise.
    fileprivate func takeSnapshot(into commandBuffer: MTLCommandBuffer) throws -> (positions: MTLBuffer, rotations: MTLBuffer) {
        let snapshot = snapshots[nextSnapshot]
        nextSnapshot = (nextSnapshot + 1) % snapshots.count
        let bytes = poseCount * 16
        guard bytes > 0 else { return snapshot }
        let sources = [(boundPositions ?? (cpuPositions, 0), snapshot.positions),
                       (boundRotations ?? (cpuRotations, 0), snapshot.rotations)]
        var blit: MTLBlitCommandEncoder?
        for (source, target) in sources {
            if source.buffer.storageMode == .shared {
                target.contents().copyMemory(from: source.buffer.contents() + source.offset, byteCount: bytes)
            } else {
                if blit == nil {
                    guard let encoder = commandBuffer.makeBlitCommandEncoder() else { throw Failure.encoder }
                    encoder.label = "Pose scene snapshot"
                    blit = encoder
                }
                blit?.copy(from: source.buffer, sourceOffset: source.offset, to: target, destinationOffset: 0, size: bytes)
            }
        }
        blit?.endEncoding()
        return snapshot
    }
}

/// GPU layout of one authored primitive. Must match `PosePrimitive` below.
private struct PrimitiveRecord {
    /// xyz: local position; w: owning body as UInt32 bits (UInt32.max = world).
    var localPosition: SIMD4<Float>
    /// (x, y, z, w) unit quaternion.
    var localRotation: SIMD4<Float>
    /// xyz: model scale; w: shape kind (0 box, 1 sphere, 2 torus, 3 capsule).
    var scaleKind: SIMD4<Float>
    /// Instance parameters (dimensions, bounding radius, dynamic flag).
    var parameters: SIMD4<Float>
    var color: SIMD4<Float>
    var emissive: SIMD4<Float>
}

private let poseSceneShaderSource = """
#include <metal_stdlib>
using namespace metal;
struct Instance { float4x4 model; float4 color; float4 params; float4 material; };
struct Appearance { float4 albedo; float4 emissive; };
struct PosePrimitive {
    float4 localPosition; float4 localRotation; float4 scaleKind;
    float4 params; float4 color; float4 emissive;
};
// counts: x bodies per world, y worlds, z primitives per world, w has appearance
inline float4 unitQuat(float4 q) {
    float n = dot(q, q);
    return (isfinite(n) && n > 1e-12f) ? q * rsqrt(n) : float4(0, 0, 0, 1);
}
inline float3 rotateVector(float4 q, float3 v) {
    return v + 2.0f * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
inline float4 multiplyQuat(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
kernel void pose_scene_poses(device const float4* positions [[buffer(0)]],
                             device const float4* rotations [[buffer(1)]],
                             device const float4* offsets [[buffer(2)]],
                             constant uint4& counts [[buffer(3)]],
                             device float4* outPositions [[buffer(4)]],
                             device float4* outRotations [[buffer(5)]],
                             uint2 id [[thread_position_in_grid]]) {
    if (id.x >= counts.x || id.y >= counts.y) return;
    uint i = id.y * counts.x + id.x;
    outPositions[i] = float4(positions[i].xyz + offsets[id.y].xyz, 0);
    outRotations[i] = unitQuat(rotations[i]);
}
kernel void pose_scene_primitives(device const float4* positions [[buffer(0)]],
                                  device const float4* rotations [[buffer(1)]],
                                  device const float4* offsets [[buffer(2)]],
                                  constant uint4& counts [[buffer(3)]],
                                  device const PosePrimitive* primitives [[buffer(4)]],
                                  device Instance* instances [[buffer(5)]],
                                  device const Appearance* appearances [[buffer(6)]],
                                  uint2 id [[thread_position_in_grid]]) {
    if (id.x >= counts.z || id.y >= counts.y) return;
    PosePrimitive p = primitives[id.x];
    uint body = as_type<uint>(p.localPosition.w);
    float3 position = float3(0);
    float4 rotation = float4(0, 0, 0, 1);
    uint poseIndex = id.y * counts.x + body;
    bool attached = body != 0xffffffffu;
    if (attached) {
        position = positions[poseIndex].xyz;
        rotation = unitQuat(rotations[poseIndex]);
    }
    float4 world = unitQuat(multiplyQuat(rotation, p.localRotation));
    float3 origin = position + rotateVector(rotation, p.localPosition.xyz) + offsets[id.y].xyz;
    float3 s = p.scaleKind.xyz;
    Instance result;
    result.model = float4x4(float4(rotateVector(world, float3(1, 0, 0)) * s.x, 0),
                            float4(rotateVector(world, float3(0, 1, 0)) * s.y, 0),
                            float4(rotateVector(world, float3(0, 0, 1)) * s.z, 0),
                            float4(origin, 1));
    float3 color = p.color.rgb;
    float3 emissive = p.emissive.rgb;
    if (attached && counts.w != 0) {
        Appearance a = appearances[poseIndex];
        if (a.albedo.w > 0.0f) color = a.albedo.rgb;
        emissive += a.emissive.rgb;
    }
    result.color = float4(color, p.scaleKind.w);
    result.params = p.params;
    result.material = float4(emissive, 1);
    instances[id.y * counts.z + id.x] = result;
}
"""
