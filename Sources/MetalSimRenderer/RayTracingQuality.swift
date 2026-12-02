/// Per-pixel ray budgets. Defaults preserve the existing HQ workload.
/// Increasing budgets trades throughput for lower noise within a single frame.
public struct GPUSimRayTracingQuality: Sendable, Equatable {
  public var shadowSamples: Int
  public var reflectionSamples: Int
  /// How finite emitters are selected. Defaults retain per-emitter stratification.
  public enum AreaLightSampling: Sendable, Equatable {
    case allLights
    /// Sample emitted-power-weighted lights; sample counts become a total budget.
    case powerWeighted
  }
  public var areaLightSampling: AreaLightSampling
  public var areaLightSamples: Int
  /// Zero inherits the primary budget. A positive value bounds work at secondary hits.
  public var secondaryAreaLightSamples: Int
  /// Zero retains adaptive HQ sampling (one direct-lit / two indirect rays).
  public var diffuseSamples: Int
  /// Vertices per diffuse path, including the first bounce. One reproduces the
  /// single-bounce estimator; each additional vertex replaces more of the
  /// terminating unoccluded ambient with transported light, which is what a
  /// closed interior needs. Resolves to 1...8.
  public var diffuseBounces: Int
  /// Upper bound on the radiance one indirect sample may carry, before
  /// denoising. Zero disables the clamp; positive values trade a little energy
  /// for the absence of fireflies around small bright emitters.
  public var indirectClamp: Float
  /// Zero disables dielectric camera transport; positive budgets resolve to 2...32.
  public var transmissionInterfaces: Int

  public init(
    shadowSamples: Int = 1, reflectionSamples: Int = 1,
    diffuseSamples: Int = 0, transmissionInterfaces: Int = 12, areaLightSamples: Int = 1,
    secondaryAreaLightSamples: Int = 0, areaLightSampling: AreaLightSampling = .allLights,
    diffuseBounces: Int = 2, indirectClamp: Float = 8
  ) {
    self.diffuseBounces = diffuseBounces
    self.indirectClamp = indirectClamp
    self.areaLightSamples = areaLightSamples
    self.secondaryAreaLightSamples = secondaryAreaLightSamples
    self.areaLightSampling = areaLightSampling
    self.shadowSamples = shadowSamples
    self.reflectionSamples = reflectionSamples
    self.diffuseSamples = diffuseSamples
    self.transmissionInterfaces = transmissionInterfaces
  }
  public static let realtime = Self()
  public static let balanced = Self(
    shadowSamples: 4, reflectionSamples: 2, diffuseSamples: 4, areaLightSamples: 4,
    diffuseBounces: 3)
  public static let high = Self(
    shadowSamples: 16, reflectionSamples: 8, diffuseSamples: 16, transmissionInterfaces: 24,
    areaLightSamples: 16, diffuseBounces: 4, indirectClamp: 0)
  var resolved: Self {
    Self(
      shadowSamples: max(1, min(64, shadowSamples)),
      reflectionSamples: max(1, min(64, reflectionSamples)),
      diffuseSamples: max(0, min(64, diffuseSamples)),
      transmissionInterfaces: transmissionInterfaces == 0 ? 0 : max(2, min(32, transmissionInterfaces)),
      areaLightSamples: max(1, min(64, areaLightSamples)),
      secondaryAreaLightSamples: max(0, min(64, secondaryAreaLightSamples)),
      areaLightSampling: areaLightSampling,
      diffuseBounces: max(1, min(8, diffuseBounces)),
      indirectClamp: indirectClamp.isFinite ? max(0, indirectClamp) : 0)
  }
}
