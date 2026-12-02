/// Diffuse radiance is stored without receiver albedo so spatial reconstruction
/// cannot smear material colors. Rays use world geometry, including offscreen hits.
let diffuseCommonShaderSource = """
inline float3 diffuseAmbient(float3 N, constant Uniforms& U) { return mix(GND_IRR,SKY_IRR,N.z*0.5+0.5); }
inline float3 diffuseEnvironment(float3 R, constant Uniforms& U) {
    // The cosine-weighted integral of R is 2/3 N. This linear environment
    // therefore integrates to the renderer's existing analytic diffuse sky.
    return mix(GND_IRR,SKY_IRR,R.z*0.75+0.5);
}
inline uint2 diffuseSurfacePixel(uint2 p, uint2 size) { return min(p*2u+1u,size-1u); }
inline float4 surfaceDiffuse(float2 uv, float3 P, float3 N, constant Uniforms& U,
    texture2d<float> diffuse, texture2d<float> normal, depth2d<float> depth) {
    if (U.reconstruction.x > 0) {
        uint2 pixel = min(uint2(uv*float2(diffuse.get_width(),diffuse.get_height())), uint2(diffuse.get_width()-1,diffuse.get_height()-1));
        return diffuse.read(pixel);
    }
    float2 size = float2(depth.get_width(),depth.get_height());
    float2 p = (uv*size-1.5)*0.5, f = fract(p);
    int2 base = int2(floor(p)), outputSize = int2(diffuse.get_width(),diffuse.get_height());
    float z = dot(P-U.eye.xyz,cross(U.camRight.xyz,U.camUp.xyz));
    float tolerance = max(0.0005,z/U.screen.z*1.5);
    float3 sum = float3(0); float weight = 0;
    for (int y=0;y<2;++y) for (int x=0;x<2;++x) {
        int2 q = base+int2(x,y);
        if (any(q<0) || any(q>=outputSize)) continue;
        uint2 surface = diffuseSurfacePixel(uint2(q),uint2(size));
        float d = depth.read(surface); float3 QN = normal.read(surface).xyz;
        float4 value = diffuse.read(uint2(q));
        if (d>=1 || value.a==0) continue;
        float3 Q = worldFromDepth((float2(surface)+0.5)/size,d,U.invViewProj);
        float plane = max(abs(dot(Q-P,N)),abs(dot(Q-P,QN)));
        float w = (x ? f.x : 1-f.x)*(y ? f.y : 1-f.y);
        w *= saturate(1-plane/tolerance)*pow(saturate(dot(N,QN)),32.0);
        sum += value.rgb*w; weight += w;
    }
    // A quarter-resolution irradiance sample cannot represent a subpixel rim.
    // Hand those rapidly changing normals back to the existing local lighting.
    float footprint = saturate(1-length(fwidth(N))*8);
    return weight>1e-5 ? float4(sum/weight,saturate(weight*4)*footprint) : float4(0);
}
"""

let diffuseRayShaderSource = """
// Sixteen strata per receiver, with complementary sub-strata over every
// 4x4 receiver neighborhood. The two tent passes integrate those neighbors
// with balanced weights on a flat surface. Shift the sub-strata during
// accumulation so each individual receiver also covers the full domain.
inline float2 diffuseSample(uint2 pixel, uint i, uint frame, float phase) {
    uint2 cell = uint2(i&3u,i>>2u);
    uint2 subcell = uint2((pixel.x+2u*pixel.y+cell.y+(frame&3u))&3u,
                         (pixel.y+cell.x+((frame>>2u)&3u))&3u);
    uint stratum = subcell.x+subcell.y*4u;
    float2 jitter = fract(float2(screenNoise(uint2(i,stratum+113u)),screenNoise(uint2(i,stratum+331u)))
                         +float2(phase,phase*5));
    return (float2(cell)+(float2(subcell)+jitter)*0.25)*0.25;
}
// Stratify scarce diffuse rays where indirect light dominates the visible
// signal. The per-pixel offset now walks the shared low-discrepancy sequence,
// so what a pixel accumulates across frames is stratified as well as what it
// spends within one. Stratification inside a frame is unchanged.
inline float2 sparseDiffuseSample(uint2 pixel, uint i, uint samples, uint frame) {
    float2 xi = rtSobolSample(pixel,frame,0xd1ffu);
    if (samples==1u) return xi;
    // Preserve the original four-ray pattern. Arbitrary caller budgets use
    // a shifted Hammersley set, avoiding a partly filled (biased) square grid.
    if (samples==4u) return (float2(i&1u,i>>1u)+xi)*0.5;
    return fract(float2(float(i)/float(samples),float(reverse_bits(i))*2.3283064365386963e-10)+xi);
}
// A cosine-weighted direction about `N`, from a point of the unit square.
inline float3 rtCosineDirection(float3 N, float2 xi) {
    float3 tangent = normalize(cross(abs(N.z)<0.99 ? float3(0,0,1) : float3(0,1,0),N));
    float3 bitangent = cross(N,tangent);
    float phi = 2*M_PI_F*xi.y, radius = sqrt(saturate(xi.x));
    return normalize(tangent*(radius*cos(phi))+bitangent*(radius*sin(phi))+N*sqrt(max(0.0,1-xi.x)));
}
// The ambient gain each surface class applies to its own irradiance, so the
// terminating estimate matches what clothRadiance and rtLit's ground branch
// give the same surface when it is shaded directly.
inline float rtAmbientGain(RTSurface s) {
    return s.source==3 ? 1.15 : (s.source==4 ? 1.1 : 1.0);
}
// A distinct sampling identity per path vertex. Reusing the receiver's pixel
// at every vertex makes all of them draw the same point on every emitter, so
// extra bounces and extra samples stop reducing variance in the light term.
inline uint2 rtVertexSeed(uint2 pixel, uint bounce) {
    return uint2(pixel.x+bounce*0x9e3779b9u, pixel.y+bounce*0x85ebca6bu);
}
// The share of incoming radiance a diffuse bounce carries onward. A fully
// metallic surface has no diffuse lobe, and the specular path it would need
// is the caustic transport this estimator deliberately excludes.
inline float3 rtBounceThroughput(RTSurface s) {
    return s.source==3 ? s.albedo : s.albedo*(1-s.metallic);
}
// Direct lighting leaving a bounce vertex toward `V`: the sun behind one
// shadow ray, plus every finite emitter behind theirs. No term here is an
// unoccluded ambient, which is what used to let a second bounce be lit
// through a wall.
inline float3 rtBounceDirect(RTSurface s, float3 V, instance_acceleration_structure scene,
    constant Uniforms& U, constant MaterialResources& materials, uint2 pixel) {
    float3 origin = rtSurfaceOrigin(s);
    float3 L = -U.lightDir.xyz;
    float3 direct = float3(0);
    // A thin sheet wraps light around its silhouette, so it is lit from
    // directions a closed surface rejects.
    if (U.rayScene.z > 0 && (dot(s.normal,L) > 0 || s.source == 3)) {
        float visibility = rtVisibility(origin,s.normal,L,0.0002,U,scene);
        if (visibility > 0) {
            if (s.source == 3) {
                direct += s.albedo*(SUN_COL/M_PI_F*max((dot(s.normal,L)+0.35)/1.35,0.0)*visibility);
            } else if (s.source == 4) {
                direct += s.albedo*(SUN_COL/M_PI_F*max(L.z,0.0)*0.85*visibility);
            } else {
                float3 sum = L+V, H = sum*rsqrt(max(dot(sum,sum),1e-8));
                float3 F0 = mix(float3(0.04),s.albedo,s.metallic);
                float3 F = F0+(1-F0)*pow(1-saturate(dot(L,H)),5.0);
                direct += s.albedo*(1-s.metallic)/M_PI_F*(1-F)*SUN_COL*saturate(dot(s.normal,L))*visibility;
            }
        }
    }
    return direct+rtAreaLighting(origin,s.normal,V,s.albedo,s.roughness,s.metallic,scene,U,pixel,1,true);
}
// Bounded indirect clamp. One sample that finds a small bright emitter through
// a narrow lobe can outrun a whole neighbourhood of the denoiser's history.
// Biased by construction, and off at zero.
inline float3 rtClampIndirect(float3 radiance, constant Uniforms& U) {
    if (U.diffuse.w <= 0) return radiance;
    float peak = max(radiance.x,max(radiance.y,radiance.z));
    return peak > U.diffuse.w ? radiance*(U.diffuse.w/peak) : radiance;
}
// One diffuse path. Returns the radiance arriving back along `direction`,
// without the receiver's own albedo: the compositor applies that. `escaped`
// reports whether the very first bounce left the scene. Inlined into its
// kernel along with everything it calls: see rtTrace on why traversal helpers
// here must not be outlined.
//
// Every vertex is next-event estimated and the path only ends by running out
// of vertices, so no interior surface is lit by an unoccluded ambient term
// until the last one. That terminating estimate is what a bounded path has
// instead of infinite depth; each extra vertex pushes it one surface further
// away and multiplies it by another albedo.
inline float3 rtDiffusePath(float3 origin, float3 direction, float minDistance,
    uint bounces, uint2 pixel, uint sequence,
    instance_acceleration_structure scene, constant Uniforms& U,
    device const RTVertex* vertices, device const RTObject* objects, device const RTInstance* instances,
    device const RenderInstance* rigid, device const RenderInstance* auxiliary,
    device const RenderAppearance* appearances, uint hasAppearance, constant MaterialResources& materials,
    thread bool* escaped = nullptr) {
    float3 throughput = float3(1), radiance = float3(0);
    ray r; r.origin = origin; r.direction = direction;
    r.min_distance = minDistance; r.max_distance = 100;
    if (escaped) *escaped = false;
    for (uint bounce=0;bounce<bounces;++bounce) {
        // An emitter is opaque to a bounce ray. Its own radiance is light
        // sampled at every vertex, so counting it here would double it, but it
        // still has to hide whatever lies behind it.
        float4 emitter = areaIntersection(r.origin,r.direction,U);
        bool lightHit = emitter.w<r.max_distance;
        if (lightHit) r.max_distance = emitter.w;
        RTSurface surface = rtTrace(r,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials,0.02);
        if (!surface.hit) {
            if (!lightHit) radiance += throughput*materialDiffuseEnvironment(r.direction,U,materials);
            if (escaped && bounce==0) *escaped = !lightHit;
            return radiance;
        }
        radiance += throughput*(surface.emission
            +rtClampIndirect(rtBounceDirect(surface,-r.direction,scene,U,materials,rtVertexSeed(pixel,bounce)),U));
        throughput *= rtBounceThroughput(surface);
        float carried = max(throughput.x,max(throughput.y,throughput.z));
        if (bounce+1>=bounces || carried<0.01) {
            radiance += throughput*materialDiffuseAmbient(surface.normal,U,materials)*rtAmbientGain(surface);
            return radiance;
        }
        r.origin = rtSurfaceOrigin(surface);
        r.direction = rtCosineDirection(surface.normal,rtSobolSample(pixel,sequence,0xb0u+bounce));
        r.min_distance = 0.0002;
        r.max_distance = 100;
    }
    return radiance;
}
kernel void rt_diffuse(instance_acceleration_structure scene [[buffer(0)]], constant Uniforms& U [[buffer(1)]],
    device const RTVertex* vertices [[buffer(2)]], device const RTObject* objects [[buffer(3)]],
    device const RTInstance* instances [[buffer(4)]], device const RenderInstance* rigid [[buffer(5)]],
    device const RenderInstance* auxiliary [[buffer(6)]], device const RenderAppearance* appearances [[buffer(7)]],
    constant uint& hasAppearance [[buffer(8)]], constant MaterialResources& materials [[buffer(10)]], depth2d<float,access::read> depth [[texture(0)]],
    texture2d<float,access::read> normal [[texture(1)]], texture2d<float,access::write> output [[texture(2)]],
    texture2d<float,access::read> material [[texture(3)]],
    texture2d<float,access::read> visibility [[texture(4)]],
    uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel>=uint2(output.get_width(),output.get_height()))) return;
    uint2 size = uint2(depth.get_width(),depth.get_height()), s = U.reconstruction.x > 0 ? pixel : diffuseSurfacePixel(pixel,size);
    float d = depth.read(s);
    float3 N = normalize(normal.read(s).xyz);
    if (d>=1 || material.read(s).a>=0.99) { output.write(float4(0),pixel); return; }
    float3 cameraP = screenPosition((float2(s)+0.5)/float2(size),d,U);
    // Reconstruct relative to the camera before adding its world translation.
    // A homogeneous inverse-VP divide amplifies cancellation on grazing planes.
    float3 P = U.eye.xyz+U.camRight.xyz*cameraP.x+U.camUp.xyz*cameraP.y
        +cross(U.camRight.xyz,U.camUp.xyz)*cameraP.z;
    uint bounces = uint(max(U.diffuse.z,1.0));
    uint samples = 16u;
    if (U.reconstruction.x > 0) {
        float direct = max(dot(N,-U.lightDir.xyz),0.0)*visibility.read(s).g;
        // Every extra vertex multiplies the trace count, so the adaptive rule
        // spends its rays on depth rather than on more first-bounce directions.
        samples = direct < 0.2 ? (bounces > 1u ? 2u : 4u) : 1u;
    }
    if (U.rayBudget.z>0) samples=uint(U.rayBudget.z);
    float bias = max(0.0001,screenDepth(d,U)/U.screen.z*0.02);
    float3 sum = float3(0);
    for (uint i=0;i<samples;++i) {
        float2 xi = U.reconstruction.x > 0 || U.rayBudget.z>0
            ? sparseDiffuseSample(pixel,i,samples,uint(U.reconstruction.w))
            : diffuseSample(pixel,i,uint(max(U.temporal.z-1,0.0)),U.temporal.x);
        float3 direction = rtCosineDirection(N,xi);
        bool escaped = false;
        float3 radiance = rtDiffusePath(P+N*bias,direction,bias,bounces,pixel,
            uint(U.reconstruction.w)*samples+i,scene,U,vertices,objects,instances,
            rigid,auxiliary,appearances,hasAppearance,materials,&escaped);
        // Control variate: open sky is integrated analytically and contributes
        // exactly zero noise. Only geometry changes the diffuse lighting.
        // cos(theta)/pi cancels the cosine-hemisphere PDF: no extra pi or albedo.
        if (U.reconstruction.x > 0) {
            // A one-sample control-variate correction can make ambient + sample
            // negative. Clipping that before denoising would bias dark rooms
            // brighter. Sample nonnegative incoming radiance instead, then
            // subtract the exact baseline expected by the compositor.
            sum += radiance-materialDiffuseAmbient(N,U,materials);
        } else if (!escaped) sum += radiance-materialDiffuseEnvironment(direction,U,materials);
    }
    output.write(float4(sum/float(samples),1),pixel);
}
"""
