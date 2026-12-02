import CoreGraphics
import Foundation
import ImageIO
import Metal
import MetalKit

/// One rendered frame copied to CPU memory.
///
/// `pixels` holds `height` rows of `bytesPerRow` bytes, top row first, in
/// BGRA8 order. Values are sRGB encoded (the renderer's display format), so
/// they can be written to an sRGB PNG as-is.
public struct GPUSimFramePixels: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let bytesPerRow: Int
    /// BGRA8, sRGB encoded.
    public let pixels: [UInt8]
    /// The renderer's frame counter for this image.
    public let frameNumber: Int

    /// The pixel at (x, y), top-left origin, as (r, g, b, a).
    public func rgba(x: Int, y: Int) -> SIMD4<UInt8> {
        let i = y * bytesPerRow + x * 4
        return SIMD4(pixels[i + 2], pixels[i + 1], pixels[i], pixels[i + 3])
    }

    /// Tightly packed RGBA8 bytes (sRGB encoded).
    public var rgbaBytes: [UInt8] {
        var out = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let s = y * bytesPerRow + x * 4, d = (y * width + x) * 4
                out[d] = pixels[s + 2]; out[d + 1] = pixels[s + 1]
                out[d + 2] = pixels[s]; out[d + 3] = pixels[s + 3]
            }
        }
        return out
    }

    /// PNG encoding of this frame (sRGB, alpha ignored).
    public func pngData() throws -> Data {
        let rgba = rgbaBytes
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw GPUSimHeadlessRenderer.Failure.encoding }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data as CFMutableData, "public.png" as CFString, 1, nil)
        else { throw GPUSimHeadlessRenderer.Failure.encoding }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw GPUSimHeadlessRenderer.Failure.encoding }
        return data as Data
    }

    /// Writes ``pngData()`` to `url`.
    public func writePNG(to url: URL) throws {
        try pngData().write(to: url, options: .atomic)
    }
}

/// Offscreen rendering of a ``GPUSimRenderer`` into CPU pixels.
///
/// This wraps the renderer's normal path: an `MTKView` that is never put in a
/// window, drawn on demand, with ``GPUSimRenderer/frameCompletionHandler``
/// copying each completed frame. Nothing here is a separate render pipeline,
/// so images match what a window shows at the same drawable size.
///
/// - Drawing is main-actor bound, like ``GPUSimRenderer`` itself.
/// - Readback is a copy: the GPU frame is blitted to a CPU-readable texture
///   and then copied into a Swift array; budget for that at large sizes.
/// - The helper owns the renderer's `frameCompletionHandler` while it exists.
/// - Temporal effects (MetalFX, HQ accumulation) converge over frames; render
///   several frames when using them and keep the last.
@MainActor
public final class GPUSimHeadlessRenderer {
    public enum Failure: Error, CustomStringConvertible {
        case noFrame(String)
        case rendererFailure(String)
        case encoding

        public var description: String {
            switch self {
            case .noFrame(let detail): return "no frame was produced: \(detail)"
            case .rendererFailure(let message): return "renderer failed: \(message)"
            case .encoding: return "could not encode PNG"
            }
        }
    }

    public let renderer: GPUSimRenderer
    public let view: MTKView
    public let width: Int
    public let height: Int
    private var latest: GPUSimFramePixels?

    /// Wraps an existing renderer. Configure its options, camera and scene as
    /// usual; this only supplies the offscreen view and the readback.
    public init(renderer: GPUSimRenderer, width: Int, height: Int) {
        precondition(width > 0 && height > 0)
        self.renderer = renderer
        self.width = width
        self.height = height
        view = MTKView(frame: CGRect(x: 0, y: 0, width: width, height: height), device: renderer.device)
        view.isPaused = true
        view.enableSetNeedsDisplay = false
        view.autoResizeDrawable = false
        installHandler()
        renderer.configure(view)
        view.drawableSize = CGSize(width: width, height: height)
        renderer.mtkView(view, drawableSizeWillChange: view.drawableSize)
    }

    /// Creates a renderer for `scene` on `device` and wraps it.
    public convenience init(device: MTLDevice, scene: any GPUSimRenderableScene,
                            width: Int, height: Int,
                            materials: GPUSimMaterialLibrary? = nil,
                            environment: GPUSimEnvironmentLight? = nil) throws {
        let renderer = try GPUSimRenderer(device: device, scene: scene, materials: materials,
                                          environment: environment)
        self.init(renderer: renderer, width: width, height: height)
    }

    private func installHandler() {
        let width = width, height = height
        renderer.frameCompletionHandler = { [weak self] texture, frameNumber in
            let w = min(width, texture.width), h = min(height, texture.height)
            var bytes = [UInt8](repeating: 0, count: w * h * 4)
            bytes.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: w * 4,
                                 from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
            }
            self?.latest = GPUSimFramePixels(width: w, height: h, bytesPerRow: w * 4,
                                             pixels: bytes, frameNumber: frameNumber)
        }
    }

    /// Draws `frames` frames and returns the last one's pixels.
    ///
    /// `beforeFrame` runs before each draw with the frame index (0-based), for
    /// example to set the next poses. Scenes that retire each frame complete
    /// synchronously; others are awaited, up to `timeout` seconds per frame.
    public func render(frames: Int = 1, timeout: TimeInterval = 10,
                       beforeFrame: ((Int) throws -> Void)? = nil) async throws -> GPUSimFramePixels {
        precondition(frames >= 1)
        var last: GPUSimFramePixels?
        for index in 0..<frames {
            try beforeFrame?(index)
            last = try await drawOne(timeout: timeout)
        }
        return last!
    }

    /// Synchronous variant: every frame finishes on the GPU before its draw
    /// call returns (``GPUSimRenderer/completesFramesSynchronously`` is set
    /// while it draws). Throws ``Failure/noFrame(_:)`` if a frame produced no
    /// pixels (no drawable, no scene, or an invalid scene).
    public func renderSynchronously(frames: Int = 1,
                                    beforeFrame: ((Int) throws -> Void)? = nil) throws -> GPUSimFramePixels {
        precondition(frames >= 1)
        let previous = renderer.completesFramesSynchronously
        renderer.completesFramesSynchronously = true
        defer { renderer.completesFramesSynchronously = previous }
        var last: GPUSimFramePixels?
        for index in 0..<frames {
            try beforeFrame?(index)
            latest = nil
            view.draw()
            if let failure = renderer.runtimeFailure { throw Failure.rendererFailure(failure) }
            guard let frame = latest else {
                throw Failure.noFrame("the frame produced no pixels (no drawable, no scene, or an invalid scene)")
            }
            last = frame
        }
        return last!
    }

    /// Renders and writes the last frame as a PNG; returns its pixels too.
    @discardableResult
    public func renderPNG(to url: URL, frames: Int = 1,
                          beforeFrame: ((Int) throws -> Void)? = nil) async throws -> GPUSimFramePixels {
        let frame = try await render(frames: frames, beforeFrame: beforeFrame)
        try frame.writePNG(to: url)
        return frame
    }

    private func drawOne(timeout: TimeInterval) async throws -> GPUSimFramePixels {
        latest = nil
        view.draw()
        let deadline = Date().addingTimeInterval(timeout)
        while latest == nil {
            if let failure = renderer.runtimeFailure { throw Failure.rendererFailure(failure) }
            guard Date() < deadline else {
                throw Failure.noFrame("timed out after \(timeout) s (no drawable, no scene, or an invalid scene)")
            }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
        if let failure = renderer.runtimeFailure { throw Failure.rendererFailure(failure) }
        return latest!
    }
}
