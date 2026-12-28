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
- **Options (`renderer.options`):** `.lightweight` (raster) or `.qualityBeta` (ray tracing + MetalFX; check `GPUSimRenderer.supportsHQ(device:)`). Also exposes `ambientOcclusion`, `GPUSimEnvironmentLight`, `GPUSimAreaLight`, `GPUSimRayTracingQuality`, and `denoiser` (see [Denoisers](#denoisers)).
- **Camera:** orbit properties `target`, `distance`, `azimuth`, `elevation`, or explicit `setCamera(position:target:up:resetTemporalHistory:)` / `setCamera(viewMatrix:focusDistance:resetTemporalHistory:)`. Return to orbit with `useOrbitCamera()`. Pick rays with `ray(at:in:)`.
- **Live overrides:** `bodyAppearances[world * bodiesPerWorld + body] = GPUSimRenderAppearance(color:emissive:)`; app-owned overlays via `auxiliaryInstances: [GPUSimRenderInstance]`.
- **Readback:** assign `frameCompletionHandler` to receive per-frame CPU-readable textures (no copy is performed when unset).

## Denoisers

HQ traces a few rays per pixel, usually at a reduced resolution, and a neural denoiser turns the noisy frame into the displayed one. `renderer.options.denoiser` selects it:

| | `.metalFX` (default) | `.oidn3` | `.oidn3`, `oidn3Scale = 0.5` |
|---|---|---|---|
| What it is | Apple's denoising upscaler | temporal model of Open Image Denoise 3 (alpha), run by this package on the GPU | the same network on a quarter of the pixels |
| Needs | macOS 26 / iOS 26 and a supported GPU | the same, and an M5-class GPU (Metal 4, Apple family 10) | the same |
| Whole frame, 1280x720 | 3-5 ms | 12-13 ms | 5-6 ms |
| Whole frame, 1920x1080 | 7 ms | 27 ms | 9-10 ms |
| Whole frame, 2560x1440 | 11 ms | 48 ms | 17-18 ms |
| Extra GPU memory at these sizes | - | 0.25 / 0.54 / 0.96 GB | 0.10 / 0.22 / 0.39 GB |

Times are medians of the GPU time of all passes, denoiser included, on a 10-core M5 for a small scene with a soft sun, at `reconstructionScale = 0.5` and `.realtime` quality.

```swift
renderer.options = .qualityBeta
renderer.options.denoiser = .oidn3   // resolves to .metalFX where it is not supported
```

- `GPUSimRenderer.supportsOIDN3(device:)` tells whether the GPU and system can run it; `renderer.activeDenoiser` tells what the last submitted frame used (nil in Fast and with `rayTracingDenoising = false`).
- OIDN 3 is tuned and tested on a 10-core M5 under macOS 26 only. It has not been run on iOS.
- The cost follows the output size, not the internal one. `renderer.options.oidn3Scale` (0.5 to 1, default 1) runs the network on a smaller image. That is much faster but visibly worse at edges and in fine lighting; surface color and texture keep the full resolution. The network never runs below the traced size, so `reconstructionScale` (default 0.67) is its lower limit; set that to 0.5 as well for the fastest result. In a test scene at 640x360, 0.5 lost 0.6-2.3 dB against 1 and stayed 5-8 dB ahead of MetalFX. That average hides most of the visible difference. At 0.5, halos show around thin objects.
- MetalFX's own memory stays allocated.
- Outputs with more than 8192 pixels on a side use MetalFX.
- The first frame with OIDN 3 compiles its shaders and loads its weights. This blocks the main thread, for a few seconds the first time on a machine and for a fraction of a second later, so switch at a suitable moment. Nothing is loaded unless it is selected.
- The weights are in the resource bundle `MetalSimRenderer_MetalSimRenderer.bundle`. Xcode copies it into the app; if you package an app by hand, copy it into the app's resources. Without it the first OIDN 3 frame ends in a renderer failure (`runtimeFailure`).
- Under Metal's shader validation (`MTL_SHADER_VALIDATION`) the renderer uses MetalFX, because validation doubles the threadgroup memory of the network beyond the limit. API validation works.
- A change of denoiser restarts the temporal history, like a camera cut or a resize.
- OIDN 3 sees lighting only: the frame is divided by the surface color before the network and multiplied by it afterwards at output size. Texture detail stays sharp. What a mirror or glass shows is softer, because no guide describes it.
- Rare, very bright samples come out too bright: with an environment map whose sun is a small spot, a test image was 4-10% brighter than the converged one (the same image was about 20% too dark on screen with MetalFX).
- Some edges in front of a very distant floor or next to a contact shadow keep a thin bright line.
- HQ itself still depends on MetalFX, also with OIDN 3.

## `GPUSimHeadlessRenderer`

Offscreen wrapper around `GPUSimRenderer` using the same render path.

- `render(frames:timeout:beforeFrame:) async throws -> GPUSimFramePixels`
- `renderSynchronously(frames:beforeFrame:) throws -> GPUSimFramePixels`
- `renderPNG(to:frames:beforeFrame:) async throws`
- `GPUSimFramePixels`: BGRA8 `pixels`, `rgbaBytes`, `rgba(x:y:)`, `pngData()`, `writePNG(to:)`.

## Custom Backends

Conform to `GPUSimRenderableScene` to supply simulator-owned Metal buffers directly (`GPUSimRenderInstance`, `GPUSimRenderAppearance`, `GPUSimRigidMeshRenderSurface`). Use `GPUSimEnvironmentBatch` to render separate rigid scenes with identical topology in one `.lightweight` view.
