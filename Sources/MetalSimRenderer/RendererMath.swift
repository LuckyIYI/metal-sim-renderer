import simd

// Renderer-owned math helpers. These were previously imported from the
// simulator's core module; the renderer now owns them so it depends on no
// solver. They are internal on purpose: public API spells out the simd
// types, so a host that defines its own `F3` or `Quat` never sees a clash.

/// Shorthand for a 3-component float vector (world units, Z up).
typealias F3 = SIMD3<Float>
/// Shorthand for a unit quaternion (`vector` is x, y, z, w with w real).
typealias Quat = simd_quatf

/// Right-handed orthographic projection using Metal's `[0, 1]` clip-depth
/// convention. View-space `-near` maps to 0 and `-far` maps to 1.
/// Copied verbatim from the simulator core this renderer was extracted from;
/// the shadow pass depends on exactly this depth mapping.
func metalOrthographicProjection(
    left: Float, right: Float,
    bottom: Float, top: Float,
    near: Float, far: Float
) -> simd_float4x4 {
    simd_float4x4(columns: (
        SIMD4(2 / (right - left), 0, 0, 0),
        SIMD4(0, 2 / (top - bottom), 0, 0),
        SIMD4(0, 0, 1 / (near - far), 0),
        SIMD4(-(right + left) / (right - left),
              -(top + bottom) / (top - bottom),
              near / (near - far), 1)
    ))
}
