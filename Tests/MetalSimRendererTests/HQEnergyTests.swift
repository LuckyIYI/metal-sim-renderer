import Metal
import XCTest
import simd

@testable import MetalSimRenderer

/// Energy, sampling and light-transport checks for the HQ estimators. Each one
/// compares the shipped shader against an independent analytic value rather
/// than against a stored image.
@MainActor
final class HQEnergyTests: XCTestCase {
  private func device() throws -> MTLDevice {
    let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    guard device.supportsRaytracing else { throw XCTSkip("Metal ray tracing unavailable") }
    return device
  }

  private func run(
    device: MTLDevice, source: String, function: String, outputBytes: Int,
    inputs: [(Int, MTLBuffer)] = [], threads: Int
  ) throws -> MTLBuffer {
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: function)))
    let output = try XCTUnwrap(device.makeBuffer(length: outputBytes, options: .storageModeShared))
    let command = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
    let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    for (index, buffer) in inputs { encoder.setBuffer(buffer, offset: 0, index: index) }
    encoder.setBuffer(output, offset: 0, index: 9)
    encoder.dispatchThreads(
      MTLSize(width: threads, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: min(threads, 64), height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
    return output
  }

  /// A white furnace: a perfectly reflective lobe under uniform unit radiance
  /// must return exactly that radiance. The single-scattering estimator loses
  /// energy as roughness grows; the Kulla-Conty factor is what restores it.
  func testCompensatedGGXLobeConservesEnergyInAWhiteFurnace() throws {
    let device = try device()
    let source = """
      kernel void furnace_energy(device float2* out [[buffer(9)]], uint i [[thread_position_in_grid]]) {
          uint row = i/4096u, sample = i%4096u;
          float rough = float(row%8u+1u)/8.0, cosine = float(row/8u+1u)/8.0;
          float alpha = rough*rough;
          float3 V = float3(sqrt(max(0.0,1-cosine*cosine)),0,cosine);
          uint bits = reverse_bits(sample);
          float2 xi = float2((float(sample)+0.5)/4096.0,float(bits)*2.3283064365386963e-10);
          float3 H = rtGlossyNormal(V,alpha,xi), L = reflect(-V,H);
          float lambdaV = rtSmithLambda(V.z,alpha);
          float single = L.z > 0 ? (1+lambdaV)/(1+lambdaV+rtSmithLambda(L.z,alpha)) : 0;
          // F0 = 1 makes the lobe a perfect mirror, so a closed estimator
          // returns one. Compensation scales by the reciprocal directional albedo.
          float compensated = single*ggxEnergyCompensation(float3(1),V.z,rough).x;
          out[i] = float2(single,compensated);
      }
      """
    let rows = 64
    let output = try run(
      device: device, source: source, function: "furnace_energy",
      outputBytes: rows * 4096 * MemoryLayout<SIMD2<Float>>.stride, threads: rows * 4096)
    let samples = output.contents().assumingMemoryBound(to: SIMD2<Float>.self)
    var worstSingle = Float(0), worstCompensated = Float(0)
    for row in 0..<rows {
      var single = Float(0), compensated = Float(0)
      for k in 0..<4096 {
        single += samples[row * 4096 + k].x
        compensated += samples[row * 4096 + k].y
      }
      single /= 4096
      compensated /= 4096
      worstSingle = max(worstSingle, abs(single - 1))
      worstCompensated = max(worstCompensated, abs(compensated - 1))
    }
    XCTAssertGreaterThan(
      worstSingle, 0.2, "Uncompensated single scattering should visibly lose energy")
    XCTAssertLessThan(
      worstCompensated, 0.06,
      "Compensated GGX must return the furnace radiance across roughness and view angle")
  }

  /// The two strategies that can find an emitter must partition every
  /// direction. If the weights did not sum to one, an emitter would be either
  /// double counted or partly lost depending on roughness.
  func testLightAndBSDFStrategyWeightsSumToOneForEveryDirection() throws {
    let device = try device()
    let source = """
      kernel void mis_weights(device float4* out [[buffer(9)]], uint i [[thread_position_in_grid]]) {
          float rough = float(i%16u+1u)/16.0;
          float theta = float((i/16u)%16u+1u)/17.0*M_PI_F*0.5;
          float lightDensity = float((i/256u)%8u+1u)*0.25;
          float3 N = float3(0,0,1), V = normalize(float3(0.6,0,0.8));
          float3 L = float3(sin(theta),0,cos(theta));
          float bsdfSamples = 2;
          float light = areaSpecularWeight(1,N,V,L,rough,lightDensity,bsdfSamples);
          float bsdf = misBalance(bsdfSamples*ggxVNDFPdf(N,V,L,rough*rough),lightDensity);
          out[i] = float4(light,bsdf,light+bsdf,ggxVNDFPdf(N,V,L,rough*rough));
      }
      """
    let count = 2048
    let output = try run(
      device: device, source: source, function: "mis_weights",
      outputBytes: count * MemoryLayout<SIMD4<Float>>.stride, threads: count)
    let values = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    for i in 0..<count {
      XCTAssertEqual(values[i].z, 1, accuracy: 1e-5, "Balance-heuristic weights must partition")
      XCTAssertGreaterThanOrEqual(values[i].x, 0)
      XCTAssertGreaterThanOrEqual(values[i].y, 0)
      XCTAssertGreaterThanOrEqual(values[i].w, 0)
    }
  }

  /// The density used for MIS has to be the density of the sampler that draws
  /// the competing ray. Binning the sampler's own directions and comparing each
  /// bin against the density checks exactly that agreement; a mismatched density
  /// would silently rebalance the two strategies instead of failing loudly.
  func testVisibleNormalDensityMatchesTheSamplerThatDrawsIt() throws {
    let device = try device()
    let bands = 32, azimuths = 32, bins = 32 * 32
    let samples = 1 << 20
    let source = """
      constant uint kBands = \(bands), kAzimuths = \(azimuths), kSamples = \(samples);
      // A bin of the uniform solid-angle grid: equal cosine bands by equal azimuths.
      inline uint vndfBin(float3 L) {
          if (L.z <= 0) return 0xffffffffu;
          uint band = min(uint(L.z*float(kBands)),kBands-1u);
          float phi = atan2(L.y,L.x); if (phi < 0) phi += 2*M_PI_F;
          uint azimuth = min(uint(phi/(2*M_PI_F)*float(kAzimuths)),kAzimuths-1u);
          return band*kAzimuths+azimuth;
      }
      kernel void vndf_density(device float* out [[buffer(9)]], uint i [[thread_position_in_grid]]) {
          uint row = i/kSamples, sample = i%kSamples;
          float rough = 0.25+0.25*float(row), alpha = rough*rough;
          float3 V = normalize(float3(0.5,0,0.866));
          uint bits = reverse_bits(sample);
          float2 xi = float2((float(sample)+0.5)/float(kSamples),float(bits)*2.3283064365386963e-10);
          float3 H = rtGlossyNormal(V,alpha,xi), L = reflect(-V,H);
          out[i] = float(vndfBin(L));
          // Reuse the leading threads of each row to average the density over
          // every bin of that same grid. A bin's mean, not its centre value,
          // is what an empirical count estimates.
          if (sample < kBands*kAzimuths) {
              uint band = sample/kAzimuths, azimuth = sample%kAzimuths;
              float mean = 0;
              for (uint sz = 0; sz < 8u; ++sz) for (uint sp = 0; sp < 8u; ++sp) {
                  float z = (float(band)+(float(sz)+0.5)/8.0)/float(kBands);
                  float phi = (float(azimuth)+(float(sp)+0.5)/8.0)/float(kAzimuths)*2*M_PI_F;
                  float r = sqrt(max(0.0,1-z*z));
                  mean += ggxVNDFPdf(float3(0,0,1),V,float3(r*cos(phi),r*sin(phi),z),alpha)/64.0;
              }
              out[(row+4u)*kSamples+sample] = mean;
          }
      }
      """
    let rows = 4
    let output = try run(
      device: device, source: source, function: "vndf_density",
      outputBytes: 2 * rows * samples * 4, threads: rows * samples)
    let values = output.contents().assumingMemoryBound(to: Float.self)
    // Each bin of the grid spans an equal 2*pi/bins of solid angle.
    let binSolidAngle = 2 * Double.pi / Double(bins)
    for row in 0..<rows {
      var counts = [Int](repeating: 0, count: bins)
      for k in 0..<samples {
        let bin = values[row * samples + k]
        if bin.isFinite, bin >= 0, Int(bin) < bins { counts[Int(bin)] += 1 }
      }
      var compared = 0
      for bin in 0..<bins where counts[bin] >= 300 {
        let empirical = Double(counts[bin]) / (Double(samples) * binSolidAngle)
        let analytic = Double(values[(row + rows) * samples + bin])
        XCTAssertEqual(
          empirical / max(analytic, 1e-9), 1, accuracy: 0.08,
          "Density and sampler disagree at roughness \(0.25 + 0.25 * Double(row))")
        compared += 1
      }
      XCTAssertGreaterThan(
        compared, 10,
        "The comparison must cover the body of the lobe at roughness \(0.25 + 0.25 * Double(row))")
    }
  }

  /// Owen scrambling must not disturb the uniform marginal (or the estimators
  /// become biased) and must keep the stratification that makes it worth using.
  func testOwenScrambledSobolIsUniformStratifiedAndBeatsHashNoise() throws {
    let device = try device()
    let source = """
      kernel void sobol_probe(device float4* out [[buffer(9)]], uint i [[thread_position_in_grid]]) {
          uint2 pixel = uint2(i%64u,(i/64u)%64u);
          uint index = i/4096u;
          float2 sobol = rtSobolSample(pixel,index,7u);
          float2 hash = float2(screenNoise(pixel+uint2(index*103u,index*71u)),
                               screenNoise(pixel+uint2(index*53u+231u,index*97u+17u)));
          out[i] = float4(sobol,hash);
      }
      """
    let indices = 64
    let pixels = 4096
    let output = try run(
      device: device, source: source, function: "sobol_probe",
      outputBytes: indices * pixels * MemoryLayout<SIMD4<Float>>.stride, threads: indices * pixels)
    let values = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)

    for i in 0..<(indices * pixels) {
      XCTAssertTrue(values[i].x >= 0 && values[i].x < 1)
      XCTAssertTrue(values[i].y >= 0 && values[i].y < 1)
    }
    // Every pixel's own 64-point sequence must fill all 64 strata on each axis
    // and all 64 cells of the 8x8 grid: that is the low-discrepancy property.
    for pixel in stride(from: 0, to: pixels, by: 97) {
      var rows = Set<Int>(), columns = Set<Int>(), cells = Set<Int>()
      for index in 0..<indices {
        let s = values[index * pixels + pixel]
        rows.insert(Int(s.x * 64))
        columns.insert(Int(s.y * 64))
        cells.insert(Int(s.x * 8) + 8 * Int(s.y * 8))
      }
      XCTAssertEqual(rows.count, 64, "Sobol' fills every stratum of its first dimension")
      XCTAssertEqual(columns.count, 64, "Sobol' fills every stratum of its second dimension")
      XCTAssertEqual(cells.count, 64, "The pair must fill the 8x8 grid exactly once")
    }
    // Neighbouring pixels must walk different sequences, or spatial filtering
    // would find the same error at every pixel and never average it away.
    var identical = 0
    for pixel in 0..<(pixels - 1) where values[pixel] == values[pixel + 1] { identical += 1 }
    XCTAssertLessThan(identical, 8, "Per-pixel seeds must decorrelate neighbours")

    // Unbiasedness and variance, on an integrand with a sloped boundary.
    func statistics(_ component: (SIMD4<Float>) -> Float, _ other: (SIMD4<Float>) -> Float)
      -> (bias: Double, mse: Double)
    {
      var bias = 0.0, mse = 0.0
      for pixel in 0..<pixels {
        var estimate = 0.0
        for index in 0..<indices {
          let s = values[index * pixels + pixel]
          if Double(other(s)) < 0.25 + 0.5 * Double(component(s)) { estimate += 1.0 / Double(indices) }
        }
        bias += estimate - 0.5
        mse += (estimate - 0.5) * (estimate - 0.5)
      }
      return (bias / Double(pixels), mse / Double(pixels))
    }
    let sobol = statistics({ $0.x }, { $0.y })
    let hash = statistics({ $0.z }, { $0.w })
    XCTAssertLessThan(abs(sobol.bias), 0.004, "Owen scrambling preserves the uniform marginal")
    XCTAssertLessThan(
      sobol.mse, hash.mse * 0.5,
      "The low-discrepancy sequence must beat hash noise at the same sample count")
  }

  /// A closed box with no lights: every path ends in the terminating ambient,
  /// so its radiance is that ambient attenuated by one albedo per vertex. This
  /// is the geometric falloff that makes the leaked term small at depth.
  func testEachDiffuseVertexAttenuatesTheTerminatingAmbient() throws {
    let device = try device()
    var scene = TestSceneBuilder()
    let body = scene.addBody(
      size: F3(repeating: 0.01), position: F3(0, 0, -40))
    // An inward-facing cube of side four, so every bounce direction hits a wall.
    // Mesh vertices are body-local, so the cube is authored around the body and
    // lands on the world origin once that body's position is applied. Each wall
    // needs its own four vertices: shared corners would give every face the same
    // normal, and bounce rays would leave through the sides.
    var corners: [F3] = []
    var normals: [F3] = []
    var faces: [(Int, Int, Int)] = []
    for axis in 0..<3 {
      for side in [Float(-1), 1] {
        var inward = F3(repeating: 0)
        inward[axis] = -side
        let u = F3(repeating: 0).replacing(axis: (axis + 1) % 3, with: 1)
        let v = F3(repeating: 0).replacing(axis: (axis + 2) % 3, with: 1)
        let center = F3(repeating: 0).replacing(axis: axis, with: side) * 2 + F3(0, 0, 40)
        let start = corners.count
        for (du, dv) in [(Float(-1), Float(-1)), (1, -1), (1, 1), (-1, 1)] {
          corners.append(center + u * (2 * du) + v * (2 * dv))
          normals.append(inward)
        }
        faces.append((start, start + 1, start + 2))
        faces.append((start, start + 2, start + 3))
      }
    }
    let base: Float = 0.8
    let mesh = GPUSimTriangleMesh(vertices: corners, normals: normals, triangles: faces)
    scene.addRigidMesh(GPUSimPoseScene.Mesh(body: body, mesh: mesh, color: F3(repeating: base)))
    let poseScene = try scene.build(device: device)
    let resources = try GPUSimMaterialLibrary(device: device)
    let world = try RayTracingScene.shared(scene: poseScene, materials: resources)
    try world.prepare(scene: poseScene, revision: 0, auxiliary: [], ground: false)

    let source = """
      kernel void diffuse_depth(instance_acceleration_structure scene [[buffer(0)]],constant Uniforms& U [[buffer(1)]],
          device const RTVertex* vertices [[buffer(2)]],device const RTObject* objects [[buffer(3)]],
          device const RTInstance* instances [[buffer(4)]],device const RenderInstance* rigid [[buffer(5)]],
          device const RenderAppearance* overrides [[buffer(6)]],device float4* out [[buffer(9)]],
          constant MaterialResources& materials [[buffer(10)]], uint i [[thread_position_in_grid]]) {
          uint bounces = i/1024u+1u, sample = i%1024u;
          uint2 pixel = uint2(sample%32u,sample/32u);
          float3 N = float3(0,0,1);
          float3 direction = rtCosineDirection(N,rtSobolSample(pixel,0u,3u));
          out[i] = float4(rtDiffusePath(float3(0,0,-1.9),direction,0.001,bounces,pixel,sample,
              scene,U,vertices,objects,instances,rigid,rigid,overrides,0,materials),1);
      }
      """
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: "diffuse_depth")))
    let command = try XCTUnwrap(world.queue.makeCommandBuffer())
    let instances = try XCTUnwrap(
      device.makeBuffer(
        length: poseScene.renderRigidInstanceCount * MemoryLayout<GPUSimRenderInstance>.stride,
        options: .storageModeShared))
    try poseScene.encodeRenderInstances(
      command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
    try world.encodeUpdate(
      command: command, scene: poseScene, instances: instances, auxiliary: nil, appearances: nil)
    let u = try XCTUnwrap(
      device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared))
    memset(u.contents(), 0, u.length)
    let values = u.contents().assumingMemoryBound(to: Uniforms.self)
    values.pointee.screen = SIMD4(64, 64, 1000, 1)
    values.pointee.lightDir = SIMD4(0, 0, -1, 0)
    // No sun, no emitters, no analytic ground: the terminating ambient is the
    // only light in the box, which is what makes the prediction exact.
    values.pointee.rayScene = SIMD4(0, 0, 0, 0)
    values.pointee.rayTracing = SIMD4(1, 0, 0, 1)
    let depths = 3, perDepth = 1024
    let output = try XCTUnwrap(
      device.makeBuffer(
        length: depths * perDepth * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared))
    let e = try XCTUnwrap(command.makeComputeCommandEncoder())
    e.setComputePipelineState(pipeline)
    e.setAccelerationStructure(world.structure, bufferIndex: 0)
    e.useResource(world.structure, usage: .read)
    e.setBuffer(u, offset: 0, index: 1)
    e.setBuffer(world.vertices, offset: 0, index: 2)
    e.setBuffer(world.objects, offset: 0, index: 3)
    e.setBuffer(world.descriptors, offset: 0, index: 4)
    e.setBuffer(instances, offset: 0, index: 5)
    var appearance = GPUSimRenderAppearance()
    e.setBytes(&appearance, length: MemoryLayout<GPUSimRenderAppearance>.stride, index: 6)
    e.setBuffer(output, offset: 0, index: 9)
    resources.bind(e)
    e.dispatchThreads(
      MTLSize(width: depths * perDepth, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")

    let samples = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    var means = [Float]()
    for depth in 0..<depths {
      var total = Float(0)
      for k in 0..<perDepth { total += samples[depth * perDepth + k].x }
      means.append(total / Float(perDepth))
      XCTAssertGreaterThan(means[depth], 0, "A closed box still receives its terminating estimate")
    }
    // RayTracingScene stores the sRGB-approximated linear albedo of the mesh.
    let albedo = base * base * (0.7 + 0.3 * base)
    // With no light in the box the only term is the terminating ambient, so a
    // path of k vertices returns albedo^k times the sky irradiance seen along
    // the last normal. That irradiance is the analytic ground-to-sky ramp,
    // bounded by its two endpoints on the red channel.
    let darkest = 0.20, brightest = 0.30
    XCTAssertGreaterThan(
      Double(means[0]), Double(albedo) * darkest * 0.98,
      "One vertex returns exactly one albedo times the terminating irradiance")
    XCTAssertLessThan(Double(means[0]), Double(albedo) * brightest * 1.02)
    for depth in 1..<depths {
      let ratio = Double(means[depth] / means[depth - 1])
      XCTAssertGreaterThan(
        ratio, Double(albedo) * darkest / brightest * 0.98,
        "Every further vertex multiplies the terminating ambient by another albedo")
      XCTAssertLessThan(ratio, Double(albedo) * brightest / darkest * 1.02)
    }
  }

  /// Occluded sunlight used to keep a sixteen percent floor, which lifted every
  /// HQ shadow and flattened interior contrast.
  func testOccludedSunCarriesNoDirectLight() throws {
    let device = try device()
    var scene = TestSceneBuilder()
    let body = scene.addBody(
      size: F3(repeating: 0.01), position: F3(0, 0, -20))
    let mesh = GPUSimTriangleMesh(
      vertices: [F3(-4, -4, 22), F3(4, -4, 22), F3(4, 4, 22), F3(-4, 4, 22)],
      normals: Array(repeating: F3(0, 0, 1), count: 4), triangles: [(0, 1, 2), (0, 2, 3)])
    scene.addRigidMesh(GPUSimPoseScene.Mesh(body: body, mesh: mesh, color: F3(repeating: 1)))
    let poseScene = try scene.build(device: device)
    let resources = try GPUSimMaterialLibrary(device: device)
    let world = try RayTracingScene.shared(scene: poseScene, materials: resources)
    try world.prepare(scene: poseScene, revision: 0, auxiliary: [], ground: false)
    let source = """
      kernel void sun_visibility(instance_acceleration_structure scene [[buffer(0)]],constant Uniforms& U [[buffer(1)]],
          device float4* out [[buffer(9)]]) {
          out[0]=float4(rtVisibility(float3(0,0,0),float3(0,0,1),float3(0,0,1),0.0002,U,scene));
          out[1]=float4(rtVisibility(float3(6,0,0),float3(0,0,1),float3(0,0,1),0.0002,U,scene));
      }
      """
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: "sun_visibility")))
    let command = try XCTUnwrap(world.queue.makeCommandBuffer())
    let instances = try XCTUnwrap(
      device.makeBuffer(
        length: poseScene.renderRigidInstanceCount * MemoryLayout<GPUSimRenderInstance>.stride,
        options: .storageModeShared))
    try poseScene.encodeRenderInstances(
      command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
    try world.encodeUpdate(
      command: command, scene: poseScene, instances: instances, auxiliary: nil, appearances: nil)
    let u = try XCTUnwrap(
      device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared))
    memset(u.contents(), 0, u.length)
    let output = try XCTUnwrap(device.makeBuffer(length: 32, options: .storageModeShared))
    let e = try XCTUnwrap(command.makeComputeCommandEncoder())
    e.setComputePipelineState(pipeline)
    e.setAccelerationStructure(world.structure, bufferIndex: 0)
    e.useResource(world.structure, usage: .read)
    e.setBuffer(u, offset: 0, index: 1)
    e.setBuffer(output, offset: 0, index: 9)
    e.dispatchThreads(
      MTLSize(width: 1, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
    let values = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    XCTAssertEqual(values[0].x, 0, "A blocked sun ray carries no direct light")
    XCTAssertEqual(values[1].x, 1, "An unobstructed receiver keeps full sunlight")
  }

  /// A bounce ray that lands on an emitter must come back black. The emitter's
  /// own radiance is next-event estimated at every vertex, and the background
  /// behind it is hidden, so counting either here would add light twice.
  func testEmittersOccludeDiffuseBounceRays() throws {
    let device = try device()
    var scene = TestSceneBuilder()
    scene.addBody(size: F3(repeating: 0.01), position: F3(0, 0, -50))
    let poseScene = try scene.build(device: device)
    let resources = try GPUSimMaterialLibrary(device: device)
    let world = try RayTracingScene.shared(scene: poseScene, materials: resources)
    try world.prepare(scene: poseScene, revision: 0, auxiliary: [], ground: false)
    let source = """
      kernel void emitter_occlusion(instance_acceleration_structure scene [[buffer(0)]],constant Uniforms& U [[buffer(1)]],
          device const RTVertex* vertices [[buffer(2)]],device const RTObject* objects [[buffer(3)]],
          device const RTInstance* instances [[buffer(4)]],device const RenderInstance* rigid [[buffer(5)]],
          device const RenderAppearance* overrides [[buffer(6)]],device float4* out [[buffer(9)]],
          constant MaterialResources& materials [[buffer(10)]]) {
          // Straight up into the emitter, and straight down into empty sky.
          out[0]=float4(rtDiffusePath(float3(0),float3(0,0,1),0.001,1u,uint2(0),0u,
              scene,U,vertices,objects,instances,rigid,rigid,overrides,0,materials),1);
          out[1]=float4(rtDiffusePath(float3(0),float3(0,0,-1),0.001,1u,uint2(0),0u,
              scene,U,vertices,objects,instances,rigid,rigid,overrides,0,materials),1);
          // Neighbouring path vertices must not share a sampling identity.
          out[2]=float4(rtSobolSample(rtVertexSeed(uint2(9,4),0u),0u,0xa11u),
                        rtSobolSample(rtVertexSeed(uint2(9,4),1u),0u,0xa11u));
      }
      """
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: "emitter_occlusion")))
    let command = try XCTUnwrap(world.queue.makeCommandBuffer())
    let instances = try XCTUnwrap(
      device.makeBuffer(
        length: poseScene.renderRigidInstanceCount * MemoryLayout<GPUSimRenderInstance>.stride,
        options: .storageModeShared))
    try poseScene.encodeRenderInstances(
      command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
    try world.encodeUpdate(
      command: command, scene: poseScene, instances: instances, auxiliary: nil, appearances: nil)
    let u = try XCTUnwrap(
      device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared))
    memset(u.contents(), 0, u.length)
    let values = u.contents().assumingMemoryBound(to: Uniforms.self)
    values.pointee.screen = SIMD4(64, 64, 1000, 1)
    values.pointee.lightDir = SIMD4(0, 0, -1, 0)
    // No sun, no analytic ground: the emitter and the sky are the only light.
    values.pointee.rayScene = SIMD4(0, 0, 0, 0)
    values.pointee.rayTracing = SIMD4(1, 0, 0, 1)
    values.pointee.areaSettings = SIMD4(1, 1, 0, 0)
    values.pointee.areaLights.0 = try GPUSimAreaLight(
      position: F3(0, 0, 3), normal: F3(0, 0, -1), up: F3(0, 1, 0), size: SIMD2(4, 4),
      radiance: F3(repeating: 25)
    ).record
    let output = try XCTUnwrap(device.makeBuffer(length: 48, options: .storageModeShared))
    let e = try XCTUnwrap(command.makeComputeCommandEncoder())
    e.setComputePipelineState(pipeline)
    e.setAccelerationStructure(world.structure, bufferIndex: 0)
    e.useResource(world.structure, usage: .read)
    e.setBuffer(u, offset: 0, index: 1)
    e.setBuffer(world.vertices, offset: 0, index: 2)
    e.setBuffer(world.objects, offset: 0, index: 3)
    e.setBuffer(world.descriptors, offset: 0, index: 4)
    e.setBuffer(instances, offset: 0, index: 5)
    var appearance = GPUSimRenderAppearance()
    e.setBytes(&appearance, length: MemoryLayout<GPUSimRenderAppearance>.stride, index: 6)
    e.setBuffer(output, offset: 0, index: 9)
    resources.bind(e)
    e.dispatchThreads(
      MTLSize(width: 1, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
    let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    XCTAssertEqual(
      max(result[0].x, max(result[0].y, result[0].z)), 0, accuracy: 1e-7,
      "An emitter blocks the background and adds no radiance of its own to a bounce ray")
    XCTAssertGreaterThan(
      result[1].x, 0.1, "A bounce ray that misses everything still collects the environment")
    XCTAssertNotEqual(
      SIMD2(result[2].x, result[2].y), SIMD2(result[2].z, result[2].w),
      "Consecutive path vertices must draw different emitter samples")
  }

  /// Coloured glass. A ray crossing a slab whose thickness equals the material's
  /// attenuation distance must leave carrying exactly the surface's own colour,
  /// on top of the two Fresnel transmissions and the background it ends on.
  func testTransmissionAbsorbsTowardTheSurfaceColourOverItsAttenuationDistance() throws {
    let device = try device()
    var scene = TestSceneBuilder()
    let body = scene.addBody(
      size: F3(repeating: 0.01), position: F3(0, 0, -40))
    // An outward-normalled cube of side four, centred on the world origin once
    // the body's position is applied, so an axial ray travels exactly four
    // units of glass between its two faces.
    var corners: [F3] = []
    var normals: [F3] = []
    var faces: [(Int, Int, Int)] = []
    for axis in 0..<3 {
      for side in [Float(-1), 1] {
        var outward = F3(repeating: 0)
        outward[axis] = side
        let u = F3(repeating: 0).replacing(axis: (axis + 1) % 3, with: 1)
        let v = F3(repeating: 0).replacing(axis: (axis + 2) % 3, with: 1)
        let center = F3(repeating: 0).replacing(axis: axis, with: side) * 2 + F3(0, 0, 40)
        let start = corners.count
        for (du, dv) in [(Float(-1), Float(-1)), (1, -1), (1, 1), (-1, 1)] {
          corners.append(center + u * (2 * du) + v * (2 * dv))
          normals.append(outward)
        }
        faces.append((start, start + 1, start + 2))
        faces.append((start, start + 2, start + 3))
      }
    }
    let base = F3(0.35, 0.85, 0.5)
    scene.addRigidMesh(
      GPUSimPoseScene.Mesh(
        body: body, mesh: GPUSimTriangleMesh(vertices: corners, normals: normals, triangles: faces),
        color: base, materialID: 1))
    let poseScene = try scene.build(device: device)
    var glass = GPUSimSurfaceMaterial()
    glass.previewOptics.transmission = 1
    glass.previewOptics.indexOfRefraction = 1.5
    glass.previewOptics.attenuationDistance = 4
    let resources = try GPUSimMaterialLibrary(device: device, materials: [glass])
    let world = try RayTracingScene.shared(scene: poseScene, materials: resources)
    try world.prepare(scene: poseScene, revision: 0, auxiliary: [], ground: false)
    let source = """
      kernel void glass_probe(instance_acceleration_structure scene [[buffer(0)]],constant Uniforms& U [[buffer(1)]],
          device const RTVertex* vertices [[buffer(2)]],device const RTObject* objects [[buffer(3)]],
          device const RTInstance* instances [[buffer(4)]],device const RenderInstance* rigid [[buffer(5)]],
          device const RenderAppearance* overrides [[buffer(6)]],device float4* out [[buffer(9)]],
          constant MaterialResources& materials [[buffer(10)]]) {
          ray r; r.origin=float3(-10,0,0); r.direction=float3(1,0,0);
          r.min_distance=0.001; r.max_distance=100;
          out[0]=rtTransmission(r,scene,U,vertices,objects,instances,rigid,rigid,overrides,0,materials);
          out[1]=float4(materialEnvironment(float3(1,0,0),U,materials),1);
          out[2]=float4(materialAttenuation(1u,materials),0,0,1);
      }
      """
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: "glass_probe")))
    let command = try XCTUnwrap(world.queue.makeCommandBuffer())
    let instances = try XCTUnwrap(
      device.makeBuffer(
        length: poseScene.renderRigidInstanceCount * MemoryLayout<GPUSimRenderInstance>.stride,
        options: .storageModeShared))
    try poseScene.encodeRenderInstances(
      command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
    try world.encodeUpdate(
      command: command, scene: poseScene, instances: instances, auxiliary: nil, appearances: nil)
    let u = try XCTUnwrap(
      device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared))
    memset(u.contents(), 0, u.length)
    let values = u.contents().assumingMemoryBound(to: Uniforms.self)
    values.pointee.screen = SIMD4(64, 64, 1000, 1)
    values.pointee.rayScene = SIMD4(0, 0, 0, 0)
    values.pointee.rayTracing = SIMD4(1, 0, 0, 1)
    values.pointee.rayBudget = SIMD4(1, 1, 0, 12)
    let output = try XCTUnwrap(device.makeBuffer(length: 48, options: .storageModeShared))
    let e = try XCTUnwrap(command.makeComputeCommandEncoder())
    e.setComputePipelineState(pipeline)
    e.setAccelerationStructure(world.structure, bufferIndex: 0)
    e.useResource(world.structure, usage: .read)
    e.setBuffer(u, offset: 0, index: 1)
    e.setBuffer(world.vertices, offset: 0, index: 2)
    e.setBuffer(world.objects, offset: 0, index: 3)
    e.setBuffer(world.descriptors, offset: 0, index: 4)
    e.setBuffer(instances, offset: 0, index: 5)
    var appearance = GPUSimRenderAppearance()
    e.setBytes(&appearance, length: MemoryLayout<GPUSimRenderAppearance>.stride, index: 6)
    e.setBuffer(output, offset: 0, index: 9)
    resources.bind(e)
    e.dispatchThreads(
      MTLSize(width: 1, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
    let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    XCTAssertEqual(result[2].x, 4, "The attenuation distance must survive the material record")
    // RayTracingScene stores the sRGB-approximated linear albedo of the mesh.
    let tint = base * base * (F3(repeating: 0.7) + base * 0.3)
    let sky = SIMD3(result[1].x, result[1].y, result[1].z)
    // Normal incidence on both faces: Fresnel is f0 = 0.04 each way, so the
    // path leaves with 0.04 reflected plus 0.96 * 0.96 transmitted and absorbed.
    let f0 = 0.04
    let twoTransmissions = (1 - f0) * (1 - f0)
    for channel in 0..<3 {
      let absorbed: Double = twoTransmissions * Double(tint[channel])
      let expected: Double = Double(sky[channel]) * (f0 + absorbed)
      XCTAssertEqual(
        Double(result[0][channel]), expected, accuracy: 0.01,
        "Channel \(channel) must leave the slab carrying the surface colour")
    }
    XCTAssertGreaterThan(
      result[0].y / result[0].x, 1.5, "A green tint must actually read as green")
  }

  /// Sidedness is a property of the geometry. A smoothed or mapped shading
  /// normal may lean past the surface it describes, so a sidedness test that
  /// reads one reports the wrong medium at a grazing entry: the path never
  /// starts absorbing and coloured glass leaves the slab clear.
  func testTransmissionSidednessSurvivesShadingNormalsThatLeanPastTheSurface() throws {
    let device = try device()
    var scene = TestSceneBuilder()
    let body = scene.addBody(
      size: F3(repeating: 0.01), position: F3(0, 0, -40))
    var corners: [F3] = []
    var normals: [F3] = []
    var faces: [(Int, Int, Int)] = []
    // The absorption test's cube, except each face's normals lean 55 degrees
    // along the face, the way a smooth-shaded curved dielectric leans near its
    // silhouette. They still point outward, so they remain a valid orientation
    // reference; they are simply no longer the surface they sit on.
    let lean = 55 * Float.pi / 180
    for axis in 0..<3 {
      for side in [Float(-1), 1] {
        var outward = F3(repeating: 0)
        outward[axis] = side
        let u = F3(repeating: 0).replacing(axis: (axis + 1) % 3, with: 1)
        let v = F3(repeating: 0).replacing(axis: (axis + 2) % 3, with: 1)
        let center = F3(repeating: 0).replacing(axis: axis, with: side) * 2 + F3(0, 0, 40)
        let leaning = normalize(outward * cos(lean) + u * sin(lean))
        let start = corners.count
        for (du, dv) in [(Float(-1), Float(-1)), (1, -1), (1, 1), (-1, 1)] {
          corners.append(center + u * (2 * du) + v * (2 * dv))
          normals.append(leaning)
        }
        faces.append((start, start + 1, start + 2))
        faces.append((start, start + 2, start + 3))
      }
    }
    let base = F3(0.35, 0.85, 0.5)
    scene.addRigidMesh(
      GPUSimPoseScene.Mesh(
        body: body, mesh: GPUSimTriangleMesh(vertices: corners, normals: normals, triangles: faces),
        color: base, materialID: 1))
    let poseScene = try scene.build(device: device)
    var glass = GPUSimSurfaceMaterial()
    glass.previewOptics.transmission = 1
    glass.previewOptics.indexOfRefraction = 1.5
    glass.previewOptics.attenuationDistance = 4
    let resources = try GPUSimMaterialLibrary(device: device, materials: [glass])
    let world = try RayTracingScene.shared(scene: poseScene, materials: resources)
    try world.prepare(scene: poseScene, revision: 0, auxiliary: [], ground: false)
    // A 45 degree entry into the -x face, whose normals lean toward +y: the
    // shading normal faces along this ray even though the face does not.
    let source = """
      kernel void leaning_probe(instance_acceleration_structure scene [[buffer(0)]],constant Uniforms& U [[buffer(1)]],
          device const RTVertex* vertices [[buffer(2)]],device const RTObject* objects [[buffer(3)]],
          device const RTInstance* instances [[buffer(4)]],device const RenderInstance* rigid [[buffer(5)]],
          device const RenderAppearance* overrides [[buffer(6)]],device float4* out [[buffer(9)]],
          constant MaterialResources& materials [[buffer(10)]]) {
          ray r; r.origin=float3(-10,-8,0); r.direction=normalize(float3(1,1,0));
          r.min_distance=0.001; r.max_distance=100;
          out[0]=rtTransmission(r,scene,U,vertices,objects,instances,rigid,rigid,overrides,0,materials);
          out[1]=float4(materialEnvironment(normalize(float3(1,1,0)),U,materials),1);
      }
      """
    let library = try device.makeLibrary(
      source: renderShaderSource + "\n" + rayTracingShaderSource + source, options: nil)
    let pipeline = try device.makeComputePipelineState(
      function: XCTUnwrap(library.makeFunction(name: "leaning_probe")))
    let command = try XCTUnwrap(world.queue.makeCommandBuffer())
    let instances = try XCTUnwrap(
      device.makeBuffer(
        length: poseScene.renderRigidInstanceCount * MemoryLayout<GPUSimRenderInstance>.stride,
        options: .storageModeShared))
    try poseScene.encodeRenderInstances(
      command, instances: instances, colorMode: .bodyIndex, appearanceOverrides: nil)
    try world.encodeUpdate(
      command: command, scene: poseScene, instances: instances, auxiliary: nil, appearances: nil)
    let u = try XCTUnwrap(
      device.makeBuffer(length: MemoryLayout<Uniforms>.stride, options: .storageModeShared))
    memset(u.contents(), 0, u.length)
    let values = u.contents().assumingMemoryBound(to: Uniforms.self)
    values.pointee.screen = SIMD4(64, 64, 1000, 1)
    values.pointee.rayScene = SIMD4(0, 0, 0, 0)
    values.pointee.rayTracing = SIMD4(1, 0, 0, 1)
    values.pointee.rayBudget = SIMD4(1, 1, 0, 12)
    let output = try XCTUnwrap(device.makeBuffer(length: 48, options: .storageModeShared))
    let e = try XCTUnwrap(command.makeComputeCommandEncoder())
    e.setComputePipelineState(pipeline)
    e.setAccelerationStructure(world.structure, bufferIndex: 0)
    e.useResource(world.structure, usage: .read)
    e.setBuffer(u, offset: 0, index: 1)
    e.setBuffer(world.vertices, offset: 0, index: 2)
    e.setBuffer(world.objects, offset: 0, index: 3)
    e.setBuffer(world.descriptors, offset: 0, index: 4)
    e.setBuffer(instances, offset: 0, index: 5)
    var appearance = GPUSimRenderAppearance()
    e.setBytes(&appearance, length: MemoryLayout<GPUSimRenderAppearance>.stride, index: 6)
    e.setBuffer(output, offset: 0, index: 9)
    resources.bind(e)
    e.dispatchThreads(
      MTLSize(width: 1, height: 1, depth: 1),
      threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    e.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    XCTAssertEqual(command.status, .completed, "\(String(describing: command.error))")
    let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    XCTAssertGreaterThan(result[0].w, 0, "The probe must actually transmit")
    // Measured against the sky it is lit by, so the assertion reads absorption
    // rather than the background's own balance.
    let skyRatio = result[1].y / result[1].x
    XCTAssertGreaterThan(
      result[0].y / result[0].x, 1.5 * skyRatio,
      "A grazing entry must still absorb toward the surface colour")
  }

  func testQualityResolutionBoundsBouncesAndClamp() {
    XCTAssertEqual(GPUSimRayTracingQuality().diffuseBounces, 2)
    XCTAssertEqual(GPUSimRayTracingQuality.balanced.diffuseBounces, 3)
    XCTAssertEqual(GPUSimRayTracingQuality.high.diffuseBounces, 4)
    XCTAssertEqual(GPUSimRayTracingQuality(diffuseBounces: 0).resolved.diffuseBounces, 1)
    XCTAssertEqual(GPUSimRayTracingQuality(diffuseBounces: 99).resolved.diffuseBounces, 8)
    XCTAssertEqual(GPUSimRayTracingQuality.high.indirectClamp, 0, "High quality keeps every path")
    XCTAssertEqual(GPUSimRayTracingQuality(indirectClamp: -3).resolved.indirectClamp, 0)
    XCTAssertEqual(GPUSimRayTracingQuality(indirectClamp: .nan).resolved.indirectClamp, 0)
    XCTAssertEqual(GPUSimRayTracingQuality(indirectClamp: 2.5).resolved.indirectClamp, 2.5)
  }
}

extension F3 {
  fileprivate func replacing(axis: Int, with value: Float) -> F3 {
    var result = self
    result[axis] = value
    return result
  }
}
