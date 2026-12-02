# API Reference

## Conventions

- **Coordinate frame:** right-handed, **+Z up**, metres by default (adjust `GPUSimRenderer.sceneLengthScale` for small scales).
- **GPU pose layout:** positions `float4(x, y, z, _)`, rotations `float4(x, y, z, w)` (`w` real, matching `simd_quatf.vector`). Indexing: `world * bodiesPerWorld + body`.
- **Colors:** sRGB albedo in `0...1`; emission is linear HDR radiance.

## `GPUSimPoseScene`

Solver-neutral scene backed by per-body poses. Geometry is fixed at creation.

- **Primitives (`GPUSimPoseScene.Primitive`):** `.box(size:)`, `.sphere(radius:)`, `.capsule(length:radius:)` (along +Z), `.torus(majorRadius:minorRadius:)` (in XY). Pass `body: nil` for world-fixed shapes.
- **Meshes (`GPUSimPoseScene.Mesh`):** `GPUSimTriangleMesh` (plus `GPUSimTriangleMesh.cylinder(radius:length:segments:)` and `GPUSimAssetImporter`) with local transform, `roughness`, `metallic`, optional UVs, and optional material ID into `GPUSimMaterialLibrary`.
- **CPU poses:** `setPoses(positions:rotations:)`, `setPoses(packedPositions:packedRotations:)`, `setPose(body:world:position:rotation:)`.
- **GPU poses (zero-copy):** `bindPoseBuffers(positions:rotations:positionsOffset:rotationsOffset:)`, call `posesDidChange()` after each simulator step; `unbindPoseBuffers()` returns to CPU poses. Offsets must be 16-byte aligned.
- **Batched worlds:** pass `worldCount > 1` and set `worldOffsets: [SIMD3<Float>]`. Use `.lightweight` options (HQ ray tracing requires `worldCount == 1`).
- **Framing & shadows:** set `cameraHint` for default orbit framing and `contentBounds` to fit the directional shadow volume (recommended when binding GPU pose buffers).

## `GPUSimRenderer`

Main-actor bound Metal renderer. Retain the instance (`MTKView.delegate` is weak).

- **Setup:** `GPUSimRenderer(device:scene:materials:)` or `GPUSimRenderer(device:source:materials:)` (`GPUSimRendererSource` for frame advance, scene swaps, and failure callbacks). Connect with `configure(_:preferredFramesPerSecond:)`.
- **Options (`renderer.options`):** `.lightweight` (raster) or `.qualityBeta` (ray tracing + MetalFX; check `GPUSimRenderer.supportsHQ(device:)`). Also exposes `ambientOcclusion`, `GPUSimEnvironmentLight`, `GPUSimAreaLight`, and `GPUSimRayTracingQuality`.
- **Camera:** orbit properties `target`, `distance`, `azimuth`, `elevation`, or explicit `setCamera(position:target:up:resetTemporalHistory:)` / `setCamera(viewMatrix:focusDistance:resetTemporalHistory:)`. Return to orbit with `useOrbitCamera()`. Pick rays with `ray(at:in:)`.
- **Live overrides:** `bodyAppearances[world * bodiesPerWorld + body] = GPUSimRenderAppearance(color:emissive:)`; app-owned overlays via `auxiliaryInstances: [GPUSimRenderInstance]`.
- **Readback:** assign `frameCompletionHandler` to receive per-frame CPU-readable textures (no copy is performed when unset).

## `GPUSimHeadlessRenderer`

Offscreen wrapper around `GPUSimRenderer` using the same render path.

- `render(frames:timeout:beforeFrame:) async throws -> GPUSimFramePixels`
- `renderSynchronously(frames:beforeFrame:) throws -> GPUSimFramePixels`
- `renderPNG(to:frames:beforeFrame:) async throws`
- `GPUSimFramePixels`: BGRA8 `pixels`, `rgbaBytes`, `rgba(x:y:)`, `pngData()`, `writePNG(to:)`.

## Custom Backends

Conform to `GPUSimRenderableScene` to supply simulator-owned Metal buffers directly (`GPUSimRenderInstance`, `GPUSimRenderAppearance`, `GPUSimRigidMeshRenderSurface`). Use `GPUSimEnvironmentBatch` to render separate rigid scenes with identical topology in one `.lightweight` view.
