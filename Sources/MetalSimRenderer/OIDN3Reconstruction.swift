import Foundation
import Metal
import MetalSimOIDN3
import simd

/// The parts of OIDN 3 that do not depend on the image size. Compiling the
/// shaders and reading the weights takes a moment, so this waits for first use.
struct OIDN3Program {
    let model: MSROIDN3Model
    let divide, enlarge, multiply: MTLComputePipelineState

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
        do { model = try MSROIDN3Model(library: device.makeLibrary(source: oidn3ShaderSource, options: options), weights: weights) }
        catch let error as NSError where error.domain == MSROIDN3ErrorDomain && error.code == MSROIDN3ErrorThreadgroupMemory {
            throw OIDN3Reconstruction.Failure.threadgroupMemory
        }
        let library = try device.makeLibrary(source: Self.albedoShaderSource, options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else { throw GPUSimRendererError.shaderFunction(name) }
            return try device.makeComputePipelineState(function: function)
        }
        divide = try pipeline("divide_albedo"); enlarge = try pipeline("enlarge_lighting"); multiply = try pipeline("multiply_albedo")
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
    // Lighting is stored divided by 16. Color over reflectance would otherwise
    // leave the range of half floats on bright, dark-colored emitters. The
    // network adapts to exposure. Only radiance below 0.001 loses precision.
    constant float RANGE = 16;
    // The surface at image position uv has the clip depth w and lies at eye + w * ray(uv).
    inline float2 clip(float2 uv) { return float2(uv.x * 2 - 1, 1 - uv.y * 2); }
    inline float3 ray(float2 uv, constant Camera& camera) {
        constant float4x4& m = camera.inverse; float2 c = clip(uv);
        float4 h = m[0] * c.x + m[1] * c.y + m[2] + m[3];
        return h.xyz - camera.eye.xyz * h.w;
    }
    template <class T> inline T clipDepth(float2 uv, T z, constant Camera& camera) {
        constant float4x4& m = camera.inverse; float2 c = clip(uv);
        return 1 / (m[0].w * c.x + m[1].w * c.y + m[2].w * z + m[3].w);
    }
    // Distance from the eye to a surface with the raster depth z.
    inline float distanceAt(float2 uv, float z, constant Camera& camera) {
        return z >= 1 ? SKY : length(ray(uv, camera)) * clipDepth(uv, z, camera);
    }
    inline float3 reflectance(float4 material, float distance) {
        if (distance >= SKY) return 1;
        return mix(max(material.rgb + 0.04 * (1 - material.a), 0.12), 1, horizonFog(distance));
    }
    kernel void divide_albedo(Output lighting [[texture(0)]], Color color [[texture(1)]], Color material [[texture(2)]],
                              Depth depth [[texture(3)]], constant Camera& camera [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        float distance = distanceAt((float2(p) + 0.5) / float2(depth.get_width(), depth.get_height()), depth.read(p), camera);
        lighting.write(float4(max(color.read(p).rgb, 0.0) / (reflectance(material.read(p), distance) * RANGE), 1), p);
    }

    // The four material samples of an output pixel.
    struct Samples {
        float4 distance; float near, far;
        Samples(uint2 p, Depth depth, constant Camera& camera) {
            float2 full = float2(depth.get_width(), depth.get_height());
            for (uint k = 0; k < 4; ++k) {
                uint2 q = 2 * p + uint2(k & 1, k >> 1); distance[k] = distanceAt((float2(q) + 0.5) / full, depth.read(q), camera);
            }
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
        float3 light = lighting.read(p).rgb * RANGE;
        float4 sides[4];
        for (uint k = 0; k < 4; ++k) sides[k] = 0;
        if (!here.oneSurface()) {
            int2 size = int2(lighting.get_width(), lighting.get_height());
            for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
                int2 q = int2(p) + int2(x, y);
                if ((x == 0 && y == 0) || any(q < 0) || any(q >= size)) continue;
                Samples there(uint2(q), depth, camera);
                if (!there.oneSurface()) continue;
                float4 value = float4(lighting.read(uint2(q)).rgb * RANGE, 1) / float(x * x + y * y);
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
        color.write(float4(min(sum * 0.25, 65504.0), 1), p);
    }

    // Lighting from the size of the network to the output size. A pixel takes
    // it from network pixels on its own surface: those whose tangent plane
    // passes close to it, measured in network pixels. Where there is none, as
    // on a wire between the network pixels, the closest pixel must do.
    kernel void enlarge_lighting(Output lighting [[texture(0)]], texture2d<float> small [[texture(1)]], texture2d<float> normal [[texture(2)]],
                                 depth2d<float> smallDepth [[texture(3)]], Depth depth [[texture(4)]],
                                 constant Camera& camera [[buffer(0)]], uint2 p [[thread_position_in_grid]]) {
        float2 size = float2(small.get_width(), small.get_height()), full = float2(depth.get_width(), depth.get_height());
        uint2 nearest = 2 * p; float z = depth.read(nearest);
        for (uint k = 1; k < 4; ++k) {
            uint2 q = 2 * p + uint2(k & 1, k >> 1); float other = depth.read(q);
            if (other < z) { z = other; nearest = q; }
        }
        float2 uv = (float2(nearest) + 0.5) / full;
        float w = clipDepth(uv, z, camera);
        float3 P = ray(uv, camera) * w; // from the eye
        float3 corner = ray(0.5 / size, camera), right = ray(float2(1.5, 0.5) / size, camera) - corner, down = ray(float2(0.5, 1.5) / size, camera) - corner;
        float pixel = length(down) * w;
        float2 at = (float2(p) + 0.5) * 2 / full * size - 0.5, base = floor(at);
        // Mostly all 16 pixels lie on one plane close together, or are sky. Then bicubic
        // interpolation takes nine samples.
        if (all(base >= 1) && all(base + 2 < size)) {
            constexpr sampler nearestSampler(coord::normalized, filter::nearest), linearSampler(coord::normalized, filter::linear);
            bool flat = true;
            for (int k = 0; k < 4 && flat; ++k) {
                float2 q = base + float2(k & 1, k >> 1) * 2 - 1, middle = (q + 1) / size; // its upper left pixel
                float4 zs = smallDepth.gather(nearestSampler, middle); // lower left, lower right, upper right, upper left
                if (z >= 1) { flat = all(zs >= 1); continue; }
                if (any(zs >= 1)) { flat = false; continue; }
                // The same test as below, for four pixels.
                float4 there = clipDepth(middle, zs, camera), i = float4(0, 1, 1, 0) + q.x, j = float4(1, 1, 0, 0) + q.y;
                float4 toX = P.x - (corner.x + right.x * i + down.x * j) * there, toY = P.y - (corner.y + right.y * i + down.y * j) * there,
                    toZ = P.z - (corner.z + right.z * i + down.z * j) * there;
                float4 off = normal.gather(nearestSampler, middle, int2(0), component::x) * toX + normal.gather(nearestSampler, middle, int2(0), component::y) * toY
                    + normal.gather(nearestSampler, middle, int2(0), component::z) * toZ;
                flat = all(abs(off) < 0.5 * pixel) && all(toX * toX + toY * toY + toZ * toZ < 1600 * pixel * pixel);
            }
            if (flat) {
                float2 t = at - base;
                float2 w0 = ((-0.5 * t + 1) * t - 0.5) * t, w1 = (1.5 * t - 2.5) * t * t + 1, w3 = (0.5 * t - 0.5) * t * t, w2 = 1 - w0 - w1 - w3;
                float2 middle = w1 + w2; // two pixels, so one bilinear sample
                float3 wx = float3(w0.x, middle.x, w3.x), wy = float3(w0.y, middle.y, w3.y);
                float3 x = (base.x + float3(-1, w2.x / middle.x, 2) + 0.5) / size.x, y = (base.y + float3(-1, w2.y / middle.y, 2) + 0.5) / size.y;
                float3 sum = 0;
                for (int k = 0; k < 9; ++k) sum += small.sample(linearSampler, float2(x[k % 3], y[k / 3])).rgb * (wx[k % 3] * wy[k / 3]);
                lighting.write(float4(max(sum, 0.0), 1), p);
                return;
            }
        }
        float4 smooth = 0, side = 0; float3 closest = 0; float gap = SKY; bool whole = true;
        for (int y = -1; y <= 2; ++y) for (int x = -1; x <= 2; ++x) {
            float2 q = base + float2(x, y), d = abs(q - at);
            if (any(q < 0) || any(q >= size)) { whole = false; continue; }
            uint2 t = uint2(q); float zq = smallDepth.read(t); float3 value = small.read(t).rgb;
            bool same = z >= 1 ? zq >= 1 : false; float off = same ? 0 : 1e6;
            if (z < 1 && zq < 1) {
                float3 between = P - (corner + right * q.x + down * q.y) * clipDepth((q + 0.5) / size, zq, camera);
                off = abs(dot(normal.read(t).xyz, between)) / pixel; same = off < 0.5 && length_squared(between) < 1600 * pixel * pixel;
            }
            if (off + 0.1 * length(d) < gap) { gap = off + 0.1 * length(d); closest = value; }
            if (!same) { whole = false; continue; }
            float2 c = select(select(float2(0), ((-0.5 * d + 2.5) * d - 4) * d + 2, d < 2), (1.5 * d - 2.5) * d * d + 1, d < 1);
            smooth += float4(value, 1) * c.x * c.y;
            side += float4(value, 1) * exp(-2 * dot(d, d));
        }
        float3 result = whole ? max(smooth.rgb / smooth.a, 0.0) : side.a > 1e-3 ? side.rgb / side.a : closest;
        lighting.write(float4(result, 1), p);
    }
    """
}

/// Denoises and enlarges HQ frames with OIDN 3. ``MetalFXReconstruction`` still
/// owns the jitter, the guides at input size that the ray passes read, and the
/// previous poses. This adds guides at the size of the network and the material at
/// twice the output size, without jitter.
///
/// The network sees lighting only: color divided by surface color. The product
/// with the surface color at output size restores texture detail, which never
/// passes through the network.
final class OIDN3Reconstruction {
    enum Failure: Error { case unsupported, missingWeights, threadgroupMemory, outputSize, allocation(String), encoder }
    /// Attachments of the reconstruction fragments; the material has its own pass.
    static let guideFormats: [MTLPixelFormat] = [.rgba16Float, .rgba16Float, .rgba16Float, .rgba16Float, .r16Float, .invalid, .r32Float]
    static let materialFormats: [MTLPixelFormat] = [.invalid, .invalid, .invalid, .invalid, .invalid, .rgba8Unorm, .invalid]
    /// Longest side of an output. The material pass doubles it, and textures end at 16384 pixels.
    static let maximumOutputSide = 8192
    let inputSize, outputSize, networkSize: SIMD2<Int>
    /// Size of the material pass: four samples per output pixel.
    var materialSize: SIMD2<Int> { outputSize &* 2 }
    let output: MTLTexture
    private let program: OIDN3Program
    private let network: MSROIDN3Network
    private let frame = MSROIDN3Frame()
    private let guides: [MTLTexture?]
    private let guideDepth, material, materialDepth, noisyLighting, lighting: MTLTexture
    /// Output of a network that is smaller than the output.
    private let smallLighting: MTLTexture?

    static func networkSize(input: SIMD2<Int>, output: SIMD2<Int>, scale: Float) -> SIMD2<Int> {
        func side(_ input: Int, _ output: Int) -> Int { min(output, max(input, Int((Float(output) * scale).rounded()))) }
        return SIMD2(side(input.x, output.x), side(input.y, output.y))
    }

    init(program: OIDN3Program, device: MTLDevice, inputSize: SIMD2<Int>, outputSize: SIMD2<Int>, networkSize: SIMD2<Int>) throws {
        self.program = program; self.inputSize = inputSize; self.outputSize = outputSize; self.networkSize = networkSize
        guard max(outputSize.x, outputSize.y) <= Self.maximumOutputSide else { throw Failure.outputSize }
        func area(_ size: SIMD2<Int>) -> MTLSize { MTLSize(width: size.x, height: size.y, depth: 1) }
        network = try MSROIDN3Network(model: program.model, input: area(inputSize), output: area(networkSize))
        func texture(_ format: MTLPixelFormat, _ size: SIMD2<Int>, _ usage: MTLTextureUsage, _ label: String) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size.x, height: size.y, mipmapped: false)
            d.storageMode = .private; d.usage = usage
            guard let t = device.makeTexture(descriptor: d) else { throw Failure.allocation(label) }
            t.label = "OIDN 3 \(label)"; return t
        }
        guides = try zip(Self.guideFormats, ["motion", "normals", "diffuse albedo", "specular albedo", "roughness", "", "linear depth"])
            .map { $0 == .invalid ? nil : try texture($0, networkSize, [.renderTarget, .shaderRead], $1) }
        guideDepth = try texture(.depth32Float, networkSize, networkSize == outputSize ? .renderTarget : [.renderTarget, .shaderRead], "guide raster depth")
        material = try texture(.rgba8Unorm, outputSize &* 2, [.renderTarget, .shaderRead], "albedo / metallic")
        materialDepth = try texture(.depth32Float, outputSize &* 2, [.renderTarget, .shaderRead], "material raster depth")
        noisyLighting = try texture(.rgba16Float, inputSize, [.shaderRead, .shaderWrite], "noisy lighting")
        lighting = try texture(.rgba16Float, outputSize, [.shaderRead, .shaderWrite], "lighting")
        output = try texture(.rgba16Float, outputSize, [.shaderRead, .shaderWrite], "reconstructed HDR")
        frame.motion = guides[0]; frame.normal = guides[1]; frame.diffuseAlbedo = guides[2]; frame.specularAlbedo = guides[3]
        frame.roughness = guides[4]; frame.depth = guides[6]
        smallLighting = networkSize == outputSize ? nil : try texture(.rgba16Float, networkSize, [.shaderRead, .shaderWrite], "network lighting")
        frame.color = noisyLighting; frame.output = smallLighting ?? lighting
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
        if let smallLighting {
            try compute(program.enlarge, [lighting, smallLighting, guides[1]!, guideDepth, materialDepth], inverse: inverseOutput, "OIDN 3 lighting to output size")
        }
        try compute(program.multiply, [output, lighting, material, materialDepth, color, input.depth], inverse: inverseOutput, "OIDN 3 lighting to color")
    }
}
