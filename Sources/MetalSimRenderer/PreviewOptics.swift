/// Experimental optical approximations for the hybrid preview renderer.
/// These are not a complete layered BSDF and are not evaluated uniformly on
/// primary, secondary and shadow rays. Defaults retain opaque PBR rendering.
public struct GPUSimPreviewOptics: Sendable, Equatable {
  /// HQ camera-path transmission only. Requires closed outward-normalled meshes;
  /// Fast remains opaque. No rough transmission, nested media or caustics.
  public var transmission: Float = 0
  public var indexOfRefraction: Float = 1.5
  /// Distance, in world units, over which light travelling inside the material
  /// is absorbed down to the surface's own colour. This is what makes coloured
  /// glass read as coloured: with it at zero a transmissive surface stays
  /// near-clear whatever its colour, because a refracted path carries no
  /// diffuse lobe. Set it to roughly the thickness the tint should be fully
  /// visible through. Zero keeps the previous near-clear preview tint, so
  /// existing dielectrics are unchanged.
  public var attenuationDistance: Float = 0
  /// Approximate primary-surface lobes; absent from secondary-hit evaluation.
  public var clearcoat: Float = 0
  public var sheen: Float = 0
  public init() {}
}
