#if os(macOS)
  import AppKit
  import MetalKit
  import ImageIO
  import MetalSimRenderer
  import simd

  typealias F3 = SIMD3<Float>

  /// Bodies at fixed poses carrying primitives and meshes; built into a
  /// GPUSimPoseScene. The preview has no simulation, so poses never change.
  struct PreviewScene {
    var positions: [F3] = []
    var primitives: [GPUSimPoseScene.Primitive] = []
    var meshes: [GPUSimPoseScene.Mesh] = []
    /// A body with a tiny box at its origin, as the original scene had.
    mutating func addBody(position: F3) -> Int {
      positions.append(position)
      primitives.append(.init(body: positions.count - 1, shape: .box(size: F3(repeating: 0.001))))
      return positions.count - 1
    }
    mutating func addBox(body: Int, size: F3, localPosition: F3, color: F3) {
      primitives.append(.init(body: body, shape: .box(size: size), localPosition: localPosition, color: color))
    }
    mutating func addRigidMesh(_ mesh: GPUSimPoseScene.Mesh) { meshes.append(mesh) }
    @MainActor func build(device: MTLDevice) throws -> GPUSimPoseScene {
      let scene = try GPUSimPoseScene(
        device: device, bodiesPerWorld: positions.count, primitives: primitives, meshes: meshes)
      try scene.setPoses(
        positions: positions,
        rotations: Array(repeating: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), count: positions.count))
      return scene
    }
  }

  @MainActor
  func run() async throws {
    let args = CommandLine.arguments
    func value(_ key: String) -> String? {
      guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
      return args[i + 1]
    }
    guard let device = MTLCreateSystemDefaultDevice() else { fatalError("Metal unavailable") }
    var scene = PreviewScene()
    let room = args.contains("--room")
    if room {
      // A closed interior lit only by a ceiling panel: the case where an
      // unoccluded ambient term and a shadow floor are most visible.
      let shell = scene.addBody(position: .zero)
      func surface(_ size: F3, _ at: F3, _ color: F3) {
        scene.addBox(body: shell, size: size, localPosition: at, color: color)
      }
      let wall = F3(0.83, 0.81, 0.78), side = F3(0.62, 0.66, 0.72)
      surface(F3(4.4, 4.4, 0.2), F3(0, 0, -0.1), F3(0.55, 0.52, 0.50))   // floor
      surface(F3(4.4, 4.4, 0.2), F3(0, 0, 2.7), wall)                     // ceiling
      surface(F3(0.2, 4.4, 2.8), F3(-2.2, 0, 1.3), side)                  // left
      surface(F3(0.2, 4.4, 2.8), F3(2.2, 0, 1.3), F3(0.72, 0.45, 0.38))   // right
      surface(F3(4.4, 0.2, 2.8), F3(0, 2.2, 1.3), wall)                   // back
      surface(F3(4.4, 0.2, 2.8), F3(0, -2.2, 1.3), wall)                  // behind camera
      // Objects on the floor, at the sizes an interior shot actually frames.
      let props = scene.addBody(position: .zero)
      scene.addBox(body: props, size: F3(repeating: 0.7), localPosition: F3(-0.75, 0.55, 0.35),
        color: F3(0.80, 0.78, 0.74))
      scene.addBox(body: props, size: F3(0.9, 0.35, 0.9), localPosition: F3(0.95, 1.3, 0.45),
        color: F3(0.70, 0.25, 0.20))
    }
    let body = scene.addBody(position: value("--asset") == nil ? F3(0, 0, -5) : .zero)
    var materials: [GPUSimSurfaceMaterial] = []
    var programs: [GPUSimMaterialProgram] = []
    if room {
      // One ball per lighting feature: a polished metal, a tinted dielectric
      // and a plain rough diffuse, so a single frame shows what HQ does with
      // each. Spheres are meshes because only meshes carry a material.
      func ball(_ center: F3, _ radius: Float, _ segments: Int = 64) -> GPUSimTriangleMesh {
        var points: [F3] = [], normals: [F3] = [], triangles: [(Int, Int, Int)] = []
        let rings = segments / 2
        for ring in 0...rings {
          let phi = Float(ring) / Float(rings) * .pi
          for segment in 0...segments {
            let theta = Float(segment) / Float(segments) * 2 * .pi
            let n = F3(sin(phi) * cos(theta), sin(phi) * sin(theta), cos(phi))
            normals.append(n)
            points.append(center + n * radius)
          }
        }
        for ring in 0..<rings {
          for segment in 0..<segments {
            let a = ring * (segments + 1) + segment
            triangles.append((a, a + segments + 1, a + 1))
            triangles.append((a + 1, a + segments + 1, a + segments + 2))
          }
        }
        return GPUSimTriangleMesh(vertices: points, normals: normals, triangles: triangles)
      }
      var metal = GPUSimSurfaceMaterial()
      metal.baseColor = F3(0.95, 0.93, 0.88)
      metal.metallic = 1
      metal.roughness = 0.12
      var glass = GPUSimSurfaceMaterial()
      glass.roughness = 0.05
      glass.previewOptics.transmission = 1
      glass.previewOptics.indexOfRefraction = 1.5
      // The ball is 0.6 m across, so absorbing to its own colour over a metre
      // leaves it clearly tinted and still see-through.
      glass.previewOptics.attenuationDistance = 1.0
      var matte = GPUSimSurfaceMaterial()
      matte.roughness = 0.9
      materials = [metal, glass, matte]
      let shells = scene.addBody(position: .zero)
      for (index, placement) in [
        (F3(0.55, 0.25, 0.32), Float(0.32), F3(repeating: 1)),
        (F3(-0.3, -0.25, 0.3), Float(0.3), F3(0.24, 0.72, 0.38)),
        (F3(0.42, -0.62, 0.24), Float(0.24), F3(0.85, 0.72, 0.30)),
      ].enumerated() {
        scene.addRigidMesh(
          GPUSimPoseScene.Mesh(
            body: shells, mesh: ball(placement.0, placement.1), color: placement.2,
            materialID: UInt32(index + 1)))
      }
    } else if let path = value("--asset") {
      let asset = try GPUSimAssetImporter.load(url: URL(fileURLWithPath: path), device: device)
      for part in asset.parts { scene.addRigidMesh(part.rigidMesh(body: body)) }
      materials = asset.materials
      for message in asset.diagnostics { print(message) }
    } else {
      var material = GPUSimSurfaceMaterial()
      func texture(_ flag: String, srgb: Bool) throws -> MTLTexture? {
        guard let path = value(flag) else { return nil }
        return try GPUSimMaterialLibrary.loadTexture(
          device: device, url: URL(fileURLWithPath: path), sRGB: srgb)
      }
      material.baseColorTexture = try texture("--base-color", srgb: true)
      material.roughnessTexture = try texture("--roughness", srgb: false)
      material.normalTexture = try texture("--normal", srgb: false)
      // Top-left UVs: a +Y tangent normal map must invert its green axis.
      material.invertNormalGreen = args.contains("--normal-gl")
      material.roughness = material.roughnessTexture == nil ? 0.4 : 1
      if args.contains("--procedural") {
        programs = [
          .init(
            body: """
              // Caller-owned demonstration, not a built-in engine material.
              float stripe = smoothstep(0.35,0.65,0.5+0.5*sin(context.uv.x*24));
              surface.color = mix(float3(0.025,0.1,0.2),float3(0.7,0.35,0.035),stripe);
              surface.roughness = mix(0.15,0.75,stripe);
              """)
        ]
        material.program = 1
      }
      materials = [material]
      let mesh = GPUSimTriangleMesh(
        vertices: [F3(-1, -1, 5), F3(1, -1, 5), F3(1, 1, 5), F3(-1, 1, 5)],
        normals: Array(repeating: F3(0, 0, 1), count: 4), triangles: [(0, 1, 2), (0, 2, 3)])
      if !room {
        scene.addRigidMesh(
          GPUSimPoseScene.Mesh(
            body: body, mesh: mesh, color: F3(repeating: 1),
            textureCoordinates: [SIMD2(0, 1), SIMD2(1, 1), SIMD2(1, 0), SIMD2(0, 0)], materialID: 1))
      }
    }
    let environment: GPUSimEnvironmentLight?
    if let path = value("--environment") {
      let texture = try GPUSimMaterialLibrary.loadTexture(
        device: device, url: URL(fileURLWithPath: path), sRGB: args.contains("--environment-srgb"))
      environment = try GPUSimEnvironmentLight(device: device, texture: texture)
    } else { environment = nil }
    let resources = try GPUSimMaterialLibrary(
      device: device, materials: materials, programs: programs)
    let poseScene = try scene.build(device: device)
    let environmentCount = max(1,min(4096,Int(value("--environments") ?? "1") ?? 1))
    let spacing = max(0.1,Float(value("--spacing") ?? "3") ?? 3)
    let columns = Int(ceil(sqrt(Double(environmentCount)*1.5)))
    let rows = (environmentCount+columns-1)/columns
    let renderScene: any GPUSimRenderableScene
    if environmentCount > 1 {
      renderScene = try GPUSimEnvironmentBatch(environments:(0..<environmentCount).map { i in
        .init(scene:poseScene,offset:F3((Float(i%columns)-Float(columns-1)*0.5)*spacing,
                                    (Float(i/columns)-Float(rows-1)*0.5)*spacing,0))
      })
    } else { renderScene = poseScene }
    let renderer = try GPUSimRenderer(device: device, scene: renderScene, materials: resources, environment: environment)
    renderer.automaticallyFramesScene = false
    renderer.options = environmentCount > 1 || args.contains("--fast") ? .lightweight : .qualityBeta
    renderer.options.showsGroundPlane = false
    renderer.options.rayTracingDenoising = !args.contains("--no-denoise")
    switch value("--denoiser") {
    case nil, "metalfx": break
    case "oidn3": renderer.options.denoiser = .oidn3
    case let name?: fatalError("--denoiser \(name): expected metalfx or oidn3")
    }
    switch value("--quality") {
    case "high": renderer.options.rayTracingQuality = .high
    case "balanced": renderer.options.rayTracingQuality = .balanced
    default: break
    }
    if room {
      renderer.options.areaLights = [try GPUSimAreaLight(
        position: F3(0, 0.3, 2.55), normal: F3(0, 0, -1), up: F3(0, 1, 0),
        size: SIMD2(1.4, 1.0), radiance: F3(14, 13, 11.5))]
      renderer.options.sunIntensity = 0
    } else if args.contains("--area-light") {
      renderer.options.areaLights = [try GPUSimAreaLight(
        position: F3(1, -1, 3), normal: F3(-1, 1, -3),
        size: SIMD2(2, 2), radiance: F3(8, 7, 6), shape: .disk)]
      renderer.options.sunIntensity = 0
    }
    renderer.options.sunDirection = normalize(F3(-0.6, 0.25, -0.6))
    renderer.setCamera(position: F3(0, -1.5, 2.6), target: .zero, up: F3(0, 0, 1))
    if room {
      // The back wall sits just behind the camera, so the frame is widened with
      // the lens rather than by backing away from the scene.
      renderer.verticalFieldOfView = 62
      renderer.setCamera(position: F3(-0.1, -1.95, 1.5), target: F3(0.15, 0.6, 0.5), up: F3(0, 0, 1))
    }
    if environmentCount > 1 {
      let extent = Float(max(columns,rows))*spacing
      renderer.setCamera(position:F3(extent*0.2,-extent*0.6,extent),target:.zero,up:F3(0,0,1))
    }
    let width = 1024
    let height = 768
    let headless = GPUSimHeadlessRenderer(renderer: renderer, width: width, height: height)
    let frames = max(1, Int(value("--frames") ?? "32") ?? 32)
    _ = try await headless.render()  // warm-up frame, not timed
    let start = Date()
    var gpuMilliseconds = 0.0
    var frame: GPUSimFramePixels?
    for _ in 0..<frames {
      frame = try await headless.render()
      gpuMilliseconds += renderer.lastFrameGPUMilliseconds
    }
    let elapsed = Date().timeIntervalSince(start)
    print("Lighting mode: \(renderer.activeLightingMode); denoiser: \(renderer.activeDenoiser.map { "\($0)" } ?? "none"); mean GPU time: \(String(format: "%.3f", gpuMilliseconds / Double(frames))) ms")
    let output = URL(fileURLWithPath: value("--output") ?? "/tmp/material-preview.png")
    try frame!.writePNG(to: output)
    print(
      "\(output.path): \(frames) frames, \(String(format:"%.2f",elapsed*1000/Double(frames))) ms/frame including synchronized readback; \(resources.textureBytes) texture bytes"
    )
  }
  @main
  struct MaterialPreview {
    @MainActor static func main() async throws { try await run() }
  }
#else
  @main
  struct MaterialPreview {
    static func main() {
      print("material-preview runs on macOS; MetalSimRenderer material APIs also support iOS.")
    }
  }
#endif
