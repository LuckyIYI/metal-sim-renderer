import Foundation
import Metal
import MetalSimOIDN3
import simd

/// The parts of OIDN 3 that do not depend on the image size. Compiling the
/// shaders and reading the weights takes a moment, so this waits for first use.
struct OIDN3Program {
    let model: MSROIDN3Model
    let divide, multiply: MTLComputePipelineState

    static func supports(device: MTLDevice) -> Bool {
        // Metal 4 also runs on older GPUs, but only this family multiplies
        // tensors in hardware and has been tested.
        if #available(macOS 26.0, iOS 26.0, *) { return device.supportsFamily(.metal4) && device.supportsFamily(.apple10) }
        return false
    }

    init(device: MTLDevice) throws {
        guard #available(macOS 26.0, iOS 26.0, *), Self.supports(device: device) else { throw OIDN3Reconstruction.Failure.unsupported }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        let weights = try Data(contentsOf: Self.weights(in: Self.resourceDirectories))
        model = try MSROIDN3Model(library: device.makeLibrary(source: oidn3ShaderSource, options: options), weights: weights)
        let library = try device.makeLibrary(source: Self.albedoShaderSource, options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw GPUSimRendererError.shaderFunction(name) }
            return try device.makeComputePipelineState(function: function)
        }
        divide = try pipeline("divide_albedo"); multiply = try pipeline("multiply_albedo")
    }

    /// Places where an app, a command line tool or a test keeps the package's
    /// resource bundle. `Bundle.module` is no option: it stops the process when
    /// the bundle was not shipped.
    static var resourceDirectories: [URL] {
        [Bundle.main, Bundle(for: OIDN3Reconstruction.self)].flatMap { bundle in
            [bundle.resourceURL, bundle.bundleURL, bundle.bundleURL.deletingLastPathComponent(),
             bundle.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent()].compactMap { $0 }
        }
    }

    static func weights(in directories: [URL]) throws -> URL {
        for directory in directories {
            let bundle = Bundle(url: directory.appendingPathComponent("MetalSimRenderer_MetalSimRenderer.bundle"))
            if let url = bundle?.url(forResource: "rtvtdu_col_dsalb_nrm_rgh_z_mvzb_i8", withExtension: "tza", subdirectory: "OIDN3Weights") { return url }
        }
        throw OIDN3Reconstruction.Failure.missingWeights
    }

    // One divisor for the whole color: diffuse albedo plus the reflectance seen
    // head-on (0.04, or the color of a metal). The Fresnel rise at grazing angles
    // stays out: it turns surfaces seen edge-on into white dots. The lower bound
    // keeps a highlight on a dark surface moderate, so it cannot leak over an
    // edge. Sky has no surface, and its color passes unchanged. Fog covers the
    // surface color, so the divisor approaches that of the sky with it.
    private static let albedoShaderSource = """
    #include <metal_stdlib>
    using namespace metal;
    using Color = texture2d<float, access::read>; using Depth = depth2d<float, access::read>;
    using Output = texture2d<float, access::write>;
    \(horizonFogShaderSource)
    struct Camera { float4x4 inverse; float4 eye; float2 jitter; };
    constant float SKY = 1e30;
    // Distance from the eye to the surface at texel p.
    inline float distanceAt(uint2 p, Depth depth, constant Camera& camera) {
        float z = depth.read(p);
        if (z >= 1) return SKY;
        float2 uv = (float2(p) + 0.5) / float2(depth.get_width(), depth.get_height());
        float4 world = camera.inverse * float4(uv.x * 2 - 1, 1 - uv.y * 2, z, 1);
        return length(world.xyz / world.w - camera.eye.xyz);
    }
    inline float3 reflectance(float4 material, float distance) {
        if (distance >= SKY) return 1;
        return mix(max(material.rgb + 0.04 * (1 - material.a), 0.12), 1, horizonFog(distance));
    }
    kernel void divide_albedo(Output lighting [[texture(0)]], Color color [[texture(1)]], Color material [[texture(2)]],
                              Depth depth [[texture(3)]], constant Camera& camera [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        lighting.write(float4(max(color.read(p).rgb, 0.0) / reflectance(material.read(p), distanceAt(p, depth, camera)), 1), p);
    }

    // The four material samples of an output pixel.
    struct Samples {
        float4 distance; float near, far;
        Samples(uint2 p, Depth depth, constant Camera& camera) {
            for (uint k = 0; k < 4; ++k) distance[k] = distanceAt(2 * p + uint2(k & 1, k >> 1), depth, camera);
            near = min(min(distance.x, distance.y), min(distance.z, distance.w));
            far = max(max(distance.x, distance.y), max(distance.z, distance.w));
        }
        bool oneSurface() const { return far <= near * 1.05; }
    };
    // The material has four samples per output pixel, which antialiases edges and
    // texture. In a pixel that shows two surfaces, or a surface and sky, each
    // sample takes the lighting of its own side from the pixels around: light on
    // a dark object times the color of the bright one behind it is a white dot.
    // Near an edge the network also mixes light of the object into sky pixels.
    // Sky has no noise, so there it comes from the sky pixels of the input.
    kernel void multiply_albedo(Output color [[texture(0)]], Color lighting [[texture(1)]], Color material [[texture(2)]],
                                Depth depth [[texture(3)]], Color input [[texture(4)]], Depth inputDepth [[texture(5)]],
                                constant Camera& camera [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        Samples here(p, depth, camera);
        float3 light = lighting.read(p).rgb;
        float4 sides[4];
        for (uint k = 0; k < 4; ++k) sides[k] = 0;
        if (!here.oneSurface()) {
            int2 size = int2(lighting.get_width(), lighting.get_height());
            for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
                int2 q = int2(p) + int2(x, y);
                if ((x == 0 && y == 0) || any(q < 0) || any(q >= size)) continue;
                Samples there(uint2(q), depth, camera);
                if (!there.oneSurface()) continue;
                float4 value = float4(lighting.read(uint2(q)).rgb, 1) / float(x * x + y * y);
                for (uint k = 0; k < 4; ++k) {
                    float d = here.distance[k];
                    if (d <= there.far * 1.05 && there.near <= d * 1.05) sides[k] += value;
                }
            }
        }
        if (here.far >= SKY) {
            int2 size = int2(input.get_width(), input.get_height());
            float2 at = (float2(p) + 0.5) / float2(lighting.get_width(), lighting.get_height()) * float2(size) + camera.jitter;
            float4 sky = 0; bool edge = false;
            for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
                int2 q = int2(floor(at)) + int2(x, y);
                if (any(q < 0) || any(q >= size)) continue;
                if (inputDepth.read(uint2(q)) < 1) { edge = true; continue; }
                sky += float4(max(input.read(uint2(q)).rgb, 0.0), 1) * exp(-2 * length_squared(float2(q) + 0.5 - at));
            }
            if (sky.a > 0 && (edge || here.near < SKY))
                for (uint k = 0; k < 4; ++k) if (here.distance[k] >= SKY) sides[k] = sky;
        }
        float3 sum = 0;
        for (uint k = 0; k < 4; ++k) {
            float3 own = sides[k].a > 0 ? sides[k].rgb / sides[k].a : light;
            sum += own * reflectance(material.read(2 * p + uint2(k & 1, k >> 1)), here.distance[k]);
        }
        color.write(float4(sum * 0.25, 1), p);
    }
    """
}

/// Denoises and enlarges HQ frames with OIDN 3. ``MetalFXReconstruction`` still
/// owns the jitter, the guides at input size that the ray passes read, and the
/// previous poses. This adds guides at output size, without jitter.
///
/// The network sees lighting only: color divided by surface color. The product
/// with the surface color at output size restores texture detail, which never
/// passes through the network.
final class OIDN3Reconstruction {
    enum Failure: Error { case unsupported, missingWeights, outputSize, allocation(String), encoder }
    /// Attachments of the reconstruction fragments; the material has its own pass.
    static let guideFormats: [MTLPixelFormat] = [.rgba16Float, .rgba16Float, .rgba16Float, .rgba16Float, .r16Float, .invalid, .r32Float]
    static let materialFormats: [MTLPixelFormat] = [.invalid, .invalid, .invalid, .invalid, .invalid, .rgba8Unorm, .invalid]
    /// Longest side of an output. The material pass doubles it, and textures end at 16384 pixels.
    static let maximumOutputSide = 8192
    let inputSize, outputSize: SIMD2<Int>
    /// Size of the material pass: four samples per output pixel.
    var materialSize: SIMD2<Int> { outputSize &* 2 }
    let output: MTLTexture
    private let program: OIDN3Program
    private let network: MSROIDN3Network
    private let frame = MSROIDN3Frame()
    private let guides: [MTLTexture?]
    private let guideDepth, material, materialDepth, noisyLighting, lighting: MTLTexture

    init(program: OIDN3Program, device: MTLDevice, inputSize: SIMD2<Int>, outputSize: SIMD2<Int>) throws {
        self.program = program; self.inputSize = inputSize; self.outputSize = outputSize
        guard max(outputSize.x, outputSize.y) <= Self.maximumOutputSide else { throw Failure.outputSize }
        func area(_ size: SIMD2<Int>) -> MTLSize { MTLSize(width: size.x, height: size.y, depth: 1) }
        network = try MSROIDN3Network(model: program.model, input: area(inputSize), output: area(outputSize))
        func texture(_ format: MTLPixelFormat, _ size: SIMD2<Int>, _ usage: MTLTextureUsage, _ label: String) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size.x, height: size.y, mipmapped: false)
            d.storageMode = .private; d.usage = usage
            guard let t = device.makeTexture(descriptor: d) else { throw Failure.allocation(label) }
            t.label = "OIDN 3 \(label)"; return t
        }
        guides = try zip(Self.guideFormats, ["motion", "normals", "diffuse albedo", "specular albedo", "roughness", "", "linear depth"])
            .map { $0 == .invalid ? nil : try texture($0, outputSize, [.renderTarget, .shaderRead], $1) }
        guideDepth = try texture(.depth32Float, outputSize, .renderTarget, "guide raster depth")
        material = try texture(.rgba8Unorm, outputSize &* 2, [.renderTarget, .shaderRead], "albedo / metallic")
        materialDepth = try texture(.depth32Float, outputSize &* 2, [.renderTarget, .shaderRead], "material raster depth")
        noisyLighting = try texture(.rgba16Float, inputSize, [.shaderRead, .shaderWrite], "noisy lighting")
        lighting = try texture(.rgba16Float, outputSize, [.shaderRead, .shaderWrite], "lighting")
        output = try texture(.rgba16Float, outputSize, [.shaderRead, .shaderWrite], "reconstructed HDR")
        frame.motion = guides[0]; frame.normal = guides[1]; frame.diffuseAlbedo = guides[2]; frame.specularAlbedo = guides[3]
        frame.roughness = guides[4]; frame.depth = guides[6]
        frame.color = noisyLighting; frame.output = lighting
    }

    func guidePass() -> MTLRenderPassDescriptor { Self.pass(guides, depth: guideDepth) }
    func materialPass() -> MTLRenderPassDescriptor {
        Self.pass(Self.materialFormats.map { $0 == .invalid ? nil : material }, depth: materialDepth)
    }
    private static func pass(_ colors: [MTLTexture?], depth: MTLTexture) -> MTLRenderPassDescriptor {
        let d = MTLRenderPassDescriptor()
        for (i, t) in colors.enumerated() where t != nil {
            d.colorAttachments[i].texture = t; d.colorAttachments[i].loadAction = .clear; d.colorAttachments[i].storeAction = .store
            d.colorAttachments[i].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0) // linear depth 0: sky
        }
        d.depthAttachment.texture = depth; d.depthAttachment.loadAction = .clear
        d.depthAttachment.storeAction = depth.usage.contains(.shaderRead) ? .store : .dontCare
        d.depthAttachment.clearDepth = 1
        return d
    }

    /// `color` is the unfiltered HDR frame at input size, `input` the owner of its jitter and
    /// guides. `inverseInput` and `inverseOutput` lead from clip space back to the world, with
    /// and without jitter.
    func encode(command: MTLCommandBuffer, color: MTLTexture, input: MetalFXReconstruction,
                inverseInput: simd_float4x4, inverseOutput: simd_float4x4, eye: SIMD4<Float>) throws {
        struct Camera { var inverse: simd_float4x4; var eye: SIMD4<Float>; var jitter: SIMD2<Float> }
        func compute(_ pipeline: MTLComputePipelineState, _ textures: [MTLTexture], inverse: simd_float4x4, _ label: String) throws {
            guard let e = command.makeComputeCommandEncoder() else { throw Failure.encoder }
            e.label = label
            e.setComputePipelineState(pipeline)
            for (i, t) in textures.enumerated() { e.setTexture(t, index: i) }
            var camera = Camera(inverse: inverse, eye: eye, jitter: input.jitter)
            e.setBytes(&camera, length: MemoryLayout<Camera>.stride, index: 0)
            e.dispatchThreads(MTLSize(width: textures[0].width, height: textures[0].height, depth: 1),
                              threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            e.endEncoding()
        }
        try compute(program.divide, [noisyLighting, color, input.material, input.depth], inverse: inverseInput, "OIDN 3 color to lighting")
        // The renderer moves the image by +jitter input pixels.
        frame.jitter = input.jitter; frame.reset = input.reset
        guard network.encode(frame, commandBuffer: command) else { throw Failure.encoder }
        try compute(program.multiply, [output, lighting, material, materialDepth, color, input.depth], inverse: inverseOutput, "OIDN 3 lighting to color")
    }
}
