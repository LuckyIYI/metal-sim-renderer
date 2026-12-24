let rayTracingShaderSource = """
#include <metal_raytracing>
using namespace raytracing;
struct RTVertex { float4 position; float4 normal; float4 albedo; float4 emissive; float4 uvMaterial; };
struct RTObject { uint vertexStart; uint source; uint index; uint asset; };
struct RTInstance {
    packed_float3 transform[4];
    uint options; uint mask; uint intersectionOffset; uint accelerationStructureIndex;
};
inline float3 rtVector(device const RTInstance& instance, float3 v) {
    return float3(instance.transform[0])*v.x + float3(instance.transform[1])*v.y + float3(instance.transform[2])*v.z;
}
inline float3 rtNormal(device const RTInstance& instance, float3 n) {
    // Match the raster primitive transform; mesh instances are rigid rotations.
    return normalize(float3(instance.transform[0]))*n.x + normalize(float3(instance.transform[1]))*n.y
        + normalize(float3(instance.transform[2]))*n.z;
}
kernel void rt_instances(device const RTObject* objects [[buffer(0)]], device RTInstance* output [[buffer(1)]],
    device const RenderInstance* rigid [[buffer(2)]], device const RenderInstance* auxiliary [[buffer(3)]],
    device const float4* positions [[buffer(4)]], device const float4* rotations [[buffer(5)]],
    constant uint& count [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    RTObject object = objects[i];
    float4x4 m = float4x4(1);
    uint mask = object.source == 5 ? 0 : 3;
    if (object.source <= 1) {
        RenderInstance instance = object.source == 0 ? rigid[object.index] : auxiliary[object.index];
        m = instance.model;
        if (object.source == 1 && instance.params.w <= 0.5) mask = 2;
        if (object.source == 1 && instance.material.w < 1.0) mask = 0;
    } else if (object.source == 2) {
        float4 q = rotations[object.index];
        m[0] = float4(rigidMeshRotate(q,float3(1,0,0)),0);
        m[1] = float4(rigidMeshRotate(q,float3(0,1,0)),0);
        m[2] = float4(rigidMeshRotate(q,float3(0,0,1)),0);
        m[3] = float4(positions[object.index].xyz,1);
    }
    // Degenerate scale cannot be inverted by traversal; mask it and use an
    // identity transform until the host gives the primitive a valid size.
    if (abs(determinant(float3x3(m[0].xyz,m[1].xyz,m[2].xyz))) < 1e-15) { mask = 0; m = float4x4(1); }
    for (uint c = 0; c < 4; ++c) output[i].transform[c] = packed_float3(m[c].xyz);
    output[i].options = 0;
    output[i].mask = mask;
    output[i].intersectionOffset = 0;
    output[i].accelerationStructureIndex = object.asset;
}
kernel void rt_deform(device RTVertex* output [[buffer(0)]], device const uint* corners [[buffer(1)]],
    device const float4* positions [[buffer(2)]], device const float4* normals [[buffer(3)]],
    constant uint4& config [[buffer(4)]], device const RenderAppearance* appearances [[buffer(5)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= config.x) return;
    uint packed = corners[i], comp = packed >> 24;
    RTVertex v; v.emissive = float4(0); v.uvMaterial = float4(0);
    if (config.y == 1) {
        uint body = packed & 0x001FFFFFu, side = (packed >> 23) & 1u, rim = (packed >> 22) & 1u;
        float4 nt = normals[body];
        float3 p = positions[body].xyz + nt.xyz * (nt.w * (side == 0 ? 1.0 : -1.0) * 0.95);
        if (nt.w == 0 && (side != 0 || rim != 0)) p = float3(0);
        v.position = float4(p,1);
        v.normal = float4(nt.xyz,0.72);
        v.emissive.w = float((packed >> 21) & 1u);
        v.albedo = float4(srgbToLin(mix(float3(0.90),softPalette(comp*7u+2u),0.72)),0);
        if (config.z != 0) {
            RenderAppearance a = appearances[body];
            if (a.albedo.w > 0) v.albedo.rgb = srgbToLin(a.albedo.rgb);
            v.emissive.rgb = a.emissive.rgb;
        }
    } else {
        uint index = (packed & 0x00FFFFFFu)*2u;
        v.position = positions[index];
        v.normal = float4(normalize(positions[index+1].xyz),0.72);
        uint color = as_type<uint>(positions[index+1].w);
        v.albedo = float4(srgbToLin(color != 0u
            ? float3((color >> 16u)&255u,(color >> 8u)&255u,color&255u)/255.0f
            : mix(float3(0.90),softPalette(comp*5u+11u),0.76)),0);
    }
    output[i] = v;
}
// The 8 km built-in floor is analytic. Huge triangles can produce positive
// near-zero hit distances even for rays leaving their plane on Metal hardware.
inline float rtGroundDistance(ray r, constant Uniforms& U) {
    if (U.rayScene.x==0 || abs(r.direction.z)<1e-12) return -1;
    float t = (0.0-r.origin.z)/r.direction.z;
    float2 p = r.origin.xy+r.direction.xy*t;
    return t>=r.min_distance && t<=r.max_distance && all(abs(p)<=4000) ? t : -1;
}
// An occluded sun ray carries no direct light. The old 0.16 floor stood in
// for the bounce light HQ could not transport; rt_diffuse now transports it,
// so the floor only flattened interior contrast and lifted every cast shadow.
// Fast keeps its own floor inside shadowVisibility.
inline float rtVisibility(float3 P, float3 N, float3 L, float bias,
                          constant Uniforms& U, instance_acceleration_structure scene) {
    ray r; r.origin = P + N*bias; r.direction = L; r.min_distance = bias*0.25; r.max_distance = 1000;
    if (rtGroundDistance(r,U)>=0) return 0.0;
    intersector<triangle_data, instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    query.accept_any_intersection(true);
    return query.intersect(r, scene, 1).type == intersection_type::none ? 1.0 : 0.0;
}
inline float rtTransparentVisibility(ray r, instance_acceleration_structure scene,
    device const RTVertex* vertices, device const RTObject* objects, constant MaterialResources& materials) {
    // One any-hit query answers the common cases at the old cost: a miss is
    // fully lit and an opaque occluder anywhere along the ray blocks the sun
    // entirely. Only a transmissive first hit needs ordering.
    intersector<triangle_data,instancing> anyHit;
    anyHit.assume_geometry_type(geometry_type::triangle);
    anyHit.force_opacity(forced_opacity::opaque);
    anyHit.accept_any_intersection(true);
    auto first=anyHit.intersect(r,scene,1);
    if (first.type==intersection_type::none) return 1;
    if (materialOptics(materialIndex(vertices[objects[first.instance_id].vertexStart+first.primitive_id*3].uvMaterial.z),materials).x<=0) return 0.0;
    intersector<triangle_data,instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    float visibility = 1;
    for (uint i=0;i<12;++i) {
        auto hit=query.intersect(r,scene,1);
        if (hit.type==intersection_type::none) return visibility;
        uint base=objects[hit.instance_id].vertexStart+hit.primitive_id*3;
        float t=materialOptics(materialIndex(vertices[base].uvMaterial.z),materials).x;
        if (t<=0) return 0.0;
        visibility *= 0.98*t;
        r.origin += r.direction*(hit.distance+0.00002);
        r.min_distance=0.00002;
    }
    return 0.0;
}
kernel void rt_shadows(instance_acceleration_structure scene [[buffer(0)]], constant Uniforms& U [[buffer(1)]],
    device const RTVertex* vertices [[buffer(2)]], device const RTObject* objects [[buffer(3)]],
    constant MaterialResources& materials [[buffer(10)]],
    depth2d<float,access::read> depth [[texture(0)]], texture2d<float,access::read> normal [[texture(1)]],
    texture2d<float,access::write> output [[texture(2)]], uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel >= uint2(output.get_width(),output.get_height()))) return;
    float d = depth.read(pixel);
    float3 N = normal.read(pixel).xyz, L = -U.lightDir.xyz;
    float visibility = 1;
    if (d < 1.0 && dot(N,L) > 0) {
        float2 uv = (float2(pixel)+0.5)/float2(output.get_width(),output.get_height());
        float3 P = worldFromDepth(uv,d,U.invViewProj);
        float bias = max(0.0001, screenDepth(d,U)/U.screen.z*0.02);
        if (U.rayScene.w<=0 && U.rayBudget.w<=0) visibility = rtVisibility(P,normalize(N),L,bias,U,scene);
        else {
            float3 tangent=normalize(cross(abs(L.z)<0.99 ? float3(0,0,1) : float3(0,1,0),L));
            float3 bitangent=cross(L,tangent);
            float angle=screenNoise(pixel)*2*M_PI_F, radius=0.5;
            if (U.reconstruction.x>1) {
                // OIDN 3 averages over frames instead of the 5x5 tent, so the
                // noise must change with each frame and cover the whole disk.
                uint2 seed=uint2(uint(U.reconstruction.w)*103u,uint(U.reconstruction.w)*71u);
                angle=screenNoise(pixel+seed)*2*M_PI_F; radius=screenNoise(pixel+seed+uint2(4099u,7919u));
            }
            visibility=0;
            uint shadowSamples=uint(max(U.rayBudget.x,1.0));
            for (uint i=0;i<shadowSamples;++i) {
                float a=float(i)*2.39996323+angle;
                float2 disk=sqrt((float(i)+radius)/float(shadowSamples))*float2(cos(a),sin(a));
                ray r; r.origin=P+normalize(N)*bias;
                r.direction=normalize(L+tan(U.rayScene.w)*(tangent*disk.x+bitangent*disk.y));
                r.min_distance=bias*0.25; r.max_distance=1000;
                float sampleVisibility;
                if (U.rayBudget.w<=0) sampleVisibility=rtVisibility(P,normalize(N),r.direction,bias,U,scene);
                else sampleVisibility=rtGroundDistance(r,U)>=0 ? 0.0 : rtTransparentVisibility(r,scene,vertices,objects,materials);
                visibility += sampleVisibility/float(shadowSamples);
            }
        }
    }
    output.write(float4(visibility),pixel);
}
""" + areaRayShaderSource + """
inline float3 rtLit(float3 P, float3 N, float3 V, float3 albedo, float rough, float metal,
                    float3 emissive, uint source, constant Uniforms& U, instance_acceleration_structure scene, constant MaterialResources& materials, float4 anisotropy=float4(0)) {
    float3 L = -U.lightDir.xyz;
    float visibility = U.rayScene.z > 0 && dot(N,L) > 0 ? rtVisibility(P,N,L,0.0002,U,scene) : 1;
    float3 area=rtAreaLighting(P,N,V,albedo,rough,metal,scene,U,uint2(abs(P.xy)*4096),1,true,0,anisotropy);
    if (source == 3) return area+clothRadiance(albedo,emissive,N,V,1,visibility,U,materials);
    if (source == 4) return area+albedo*(materialDiffuseAmbient(N,U,materials)*1.1+SUN_COL/M_PI_F*max(L.z,0.0)*0.85*visibility);
    return area+pbrRadiance(albedo,rough,metal,emissive,N,V,1,visibility,U,materials,anisotropy);
}
// One traced intersection, decoded into shading inputs. The reflection kernel
// and the diffuse path share this so material evaluation, normal orientation
// and tangent-frame reconstruction cannot drift apart between them.
struct RTSurface {
    float3 position;         // the intersection itself, without a ray offset
    float3 normal;           // shading normal, turned toward the incoming ray
    float3 geometricNormal;  // triangle plane, for offsetting new rays
    float3 albedo;
    float3 emission;
    float roughness;
    float metallic;
    float distance;
    uint source;             // 0/1 primitive, 2 rigid mesh, 3 deformable, 4 analytic ground
    bool hit;
    float4 anisotropy;       // tangent frame and amount; zero shades isotropically
};
inline float3 rtSurfaceOrigin(RTSurface s) { return s.position + s.geometricNormal*0.0001; }
// `footprint` is the minimum texture-filter width for this ray class: bounce
// rays are reconstructed from far fewer samples and need the blurrier mip.
//
// Every helper that builds an `intersector` stays `inline`. Marking this one
// and the diffuse path `noinline` compiled and ran, but left a few percent of
// pixels unwritten at random, differing between two back-to-back dispatches of
// the same frame. Keep traversal inside the kernel.
inline RTSurface rtTrace(ray r, instance_acceleration_structure scene, constant Uniforms& U,
    device const RTVertex* vertices, device const RTObject* objects, device const RTInstance* instances,
    device const RenderInstance* rigid, device const RenderInstance* auxiliary,
    device const RenderAppearance* appearances, uint hasAppearance, constant MaterialResources& materials,
    float footprint) {
    RTSurface s;
    s.anisotropy = float4(0);
    s.position = float3(0); s.normal = float3(0,0,1); s.geometricNormal = float3(0,0,1);
    s.albedo = float3(0); s.emission = float3(0);
    s.roughness = 1; s.metallic = 0; s.distance = r.max_distance; s.source = 0; s.hit = false;
    float groundDistance = rtGroundDistance(r,U);
    if (groundDistance>=0) r.max_distance = groundDistance;
    intersector<triangle_data,instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    auto hit = query.intersect(r,scene,2);
    if (hit.type == intersection_type::none) {
        if (groundDistance<0) return s;
        float3 P = r.origin+r.direction*groundDistance;
        float checker = float((int(floor(P.x))+int(floor(P.y))) & 1);
        s.hit = true; s.source = 4; s.distance = groundDistance; s.position = P;
        s.normal = float3(0,0,r.direction.z<0 ? 1 : -1);
        s.geometricNormal = s.normal;
        s.albedo = mix(srgbToLin(float3(0.93,0.93,0.94)),srgbToLin(float3(0.62,0.66,0.72)),checker);
        return s;
    }
    RTObject object = objects[hit.instance_id];
    uint base = object.vertexStart + hit.primitive_id*3;
    float3 bary = float3(1-hit.triangle_barycentric_coord.x-hit.triangle_barycentric_coord.y,hit.triangle_barycentric_coord);
    RTVertex a = vertices[base], b = vertices[base+1], c = vertices[base+2];
    float4 nm = a.normal*bary.x+b.normal*bary.y+c.normal*bary.z;
    float4 mat = a.albedo*bary.x+b.albedo*bary.y+c.albedo*bary.z;
    float3 emission = a.emissive.rgb*bary.x+b.emissive.rgb*bary.y+c.emissive.rgb*bary.z;
    float3 R = r.direction;
    float3 hitP = r.origin + R*hit.distance;
    float3 e1 = rtVector(instances[hit.instance_id],b.position.xyz-a.position.xyz);
    float3 e2 = rtVector(instances[hit.instance_id],c.position.xyz-a.position.xyz);
    float3 geomN = normalize(cross(e1,e2));
    float3 hitN = normalize(rtNormal(instances[hit.instance_id],nm.xyz));
    if (object.source == 3 && a.emissive.w > 0.5) hitN = geomN;
    if (dot(hitN,-R) < 0) hitN = -hitN;
    if (dot(geomN,hitN) < 0) geomN = -geomN;
    if (object.source <= 1) {
        RenderInstance instance = object.source == 0 ? rigid[object.index] : auxiliary[object.index];
        mat.rgb = srgbToLin(instance.color.rgb); emission = instance.material.rgb;
    } else if (object.source == 2 && hasAppearance != 0) {
        RenderAppearance appearance = appearances[object.index];
        if (appearance.albedo.w > 0) mat.rgb = srgbToLin(appearance.albedo.rgb);
        emission = appearance.emissive.rgb;
    }
    float3 materialP = a.position.xyz*bary.x+b.position.xyz*bary.y+c.position.xyz*bary.z;
    float4 uvMaterial = a.uvMaterial*bary.x+b.uvMaterial*bary.y+c.uvMaterial*bary.z;
    float2 uv1 = b.uvMaterial.xy-a.uvMaterial.xy, uv2 = c.uvMaterial.xy-a.uvMaterial.xy;
    float detUV = uv1.x*uv2.y-uv1.y*uv2.x;
    float uvDensity = abs(detUV)>1e-10 ? max(length(uv1)/max(length(e1),1e-8),length(uv2)/max(length(e2),1e-8)) : 0;
    MaterialContext context = { materialP, uvMaterial.xy, max(hit.distance/U.screen.z, footprint)*uvDensity, float4(0) };
    MaterialSample surface = { mat.rgb, nm.w, mat.a, emission, float3(0,0,1) };
    surface = evaluateMaterial(materialIndex(a.uvMaterial.z),context,surface,materials);
    if (abs(detUV)>1e-10) {
        float3 tangent = (e1*uv2.y-e2*uv1.y)/detUV;
        float3 bitangent = (e2*uv1.x-e1*uv2.x)/detUV;
        hitN = materialNormal(hitN,tangent,bitangent,surface.normal);
        float2 an=materialAnisotropy(materialIndex(a.uvMaterial.z),materials);
        float3 T=anisotropicTangent(hitN,tangent);
        float3 B=cross(hitN,T)*(dot(cross(hitN,T),bitangent)<0 ? -1.0 : 1.0);
        s.anisotropy=float4(T*cos(an.y)+B*sin(an.y),an.x);
    }
    s.hit = true; s.source = object.source; s.distance = hit.distance; s.position = hitP;
    s.normal = hitN; s.geometricNormal = geomN;
    s.albedo = surface.color; s.emission = surface.emission;
    s.roughness = clamp(surface.roughness,0.02,1.0); s.metallic = surface.metallic;
    return s;
}
// Radiance arriving along `r`. `emitterDensity` reports the solid-angle density
// that light sampling would have used for a directly hit emitter, so a
// BSDF-sampled hit can be combined with the light sample by the balance
// heuristic instead of one of the two being switched off.
inline float4 rtIncoming(ray r, instance_acceleration_structure scene, constant Uniforms& U,
    device const RTVertex* vertices, device const RTObject* objects, device const RTInstance* instances,
    device const RenderInstance* rigid, device const RenderInstance* auxiliary,
    device const RenderAppearance* appearances, uint hasAppearance, constant MaterialResources& materials,
    thread float* firstHitDistance = nullptr, thread float* emitterDensity = nullptr) {
    float lightDensity = 0;
    float4 emitter = areaIntersection(r.origin,r.direction,U,&lightDensity);
    if (emitterDensity) *emitterDensity = 0;
    if (firstHitDistance) *firstHitDistance = r.max_distance;
    bool lightHit = emitter.w<r.max_distance;
    if (lightHit) r.max_distance = emitter.w;
    RTSurface s = rtTrace(r,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials,0.003);
    if (firstHitDistance) {
        if (s.hit) *firstHitDistance = s.distance;
        else if (lightHit) *firstHitDistance = emitter.w;
    }
    if (!s.hit) {
        if (!lightHit) return float4(0);
        if (emitterDensity) *emitterDensity = lightDensity;
        return float4(emitter.rgb,1);
    }
    return float4(rtLit(rtSurfaceOrigin(s),s.normal,-r.direction,s.albedo,s.roughness,s.metallic,
        s.emission,s.source,U,scene,materials,s.anisotropy),1);
}
// Bounded preview dielectric transport: one transmitted camera path through up
// to the configured interface budget, plus first-interface Fresnel reflection.
// This does not transport caustics, nested media, rough transmission or colored
// transparent shadows. Default opaque materials take the unchanged shading path.
//
// A material with a positive attenuation distance absorbs along the segments
// its own volume encloses (Beer-Lambert), which is what makes coloured glass
// read as coloured: a refracted path has no diffuse lobe to carry the tint.
inline float3 rtGlossyNormal(float3 view, float2 alpha, float2 sample);
inline float4 rtTransmission(ray r, instance_acceleration_structure scene, constant Uniforms& U,
    device const RTVertex* vertices, device const RTObject* objects, device const RTInstance* instances,
    device const RenderInstance* rigid, device const RenderInstance* auxiliary,
    device const RenderAppearance* appearances, uint hasAppearance, constant MaterialResources& materials, thread float* firstHitDistance = nullptr) {
    intersector<triangle_data,instancing> query;
    query.assume_geometry_type(geometry_type::triangle);
    query.force_opacity(forced_opacity::opaque);
    float3 result = float3(0), throughput = float3(1);
    float transmission = 0;
    // The medium the path is currently inside, if any: the tint it entered
    // through and the distance over which that tint is reached. Zero distance
    // means the path is outside, or the material asked for no absorption.
    float3 interiorTint = float3(1);
    float interiorDistance = 0;
    uint interfaces=uint(U.rayBudget.w>0 ? U.rayBudget.w : 12);
    for (uint boundary=0; boundary<interfaces; ++boundary) {
        auto hit = query.intersect(r,scene,2);
        float ground = rtGroundDistance(r,U);
        if (boundary==1 && firstHitDistance) {
            *firstHitDistance = hit.type==intersection_type::none ? r.max_distance : hit.distance;
            if (ground>=0) *firstHitDistance=min(*firstHitDistance,ground);
            float4 emitter=areaIntersection(r.origin,r.direction,U);
            *firstHitDistance=min(*firstHitDistance,emitter.w);
        }
        if (hit.type == intersection_type::none || (ground>=0 && ground<hit.distance)) {
            if (boundary==0) return float4(0);
            float4 background = rtIncoming(r,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials);
            return float4(result+throughput*(background.w>0 ? background.rgb : materialEnvironment(r.direction,U,materials)),transmission);
        }
        // Absorb over the segment just travelled, before this boundary changes
        // which medium the path is in.
        if (interiorDistance>0) throughput *= pow(max(interiorTint,float3(1e-4)),float3(hit.distance/interiorDistance));
        RTObject object = objects[hit.instance_id];
        uint base = object.vertexStart+hit.primitive_id*3;
        RTVertex a=vertices[base], b=vertices[base+1], c=vertices[base+2];
        float2 optics=materialOptics(materialIndex(a.uvMaterial.z),materials);
        if (optics.x<=0) {
            if (boundary==0) return float4(0);
            float4 background=rtIncoming(r,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials);
            return float4(result+throughput*background.rgb,transmission);
        }
        if (boundary==0) transmission=optics.x;
        float3 bary=float3(1-hit.triangle_barycentric_coord.x-hit.triangle_barycentric_coord.y,hit.triangle_barycentric_coord);
        float3 N=normalize(rtNormal(instances[hit.instance_id],a.normal.xyz*bary.x+b.normal.xyz*bary.y+c.normal.xyz*bary.z));
        float3 e1=rtVector(instances[hit.instance_id],b.position.xyz-a.position.xyz);
        float3 e2=rtVector(instances[hit.instance_id],c.position.xyz-a.position.xyz);
        float3 geomN=normalize(cross(e1,e2));
        // Sidedness is a property of the geometry, so it is decided by the
        // geometric normal rather than the shading normal, which normal mapping
        // is free to tilt past the surface. Winding need not agree with the
        // authored normals, so orient it into their hemisphere first: the
        // shading normal serves only as that reference, never as the test.
        if(dot(geomN,N)<0) geomN=-geomN;
        bool entering=dot(r.direction,geomN)<0;
        float3 offsetN=entering ? geomN : -geomN;
        float2 uv1=b.uvMaterial.xy-a.uvMaterial.xy,uv2=c.uvMaterial.xy-a.uvMaterial.xy;
        float detUV=uv1.x*uv2.y-uv1.y*uv2.x;
        float3 materialP=a.position.xyz*bary.x+b.position.xyz*bary.y+c.position.xyz*bary.z;
        float2 uv=a.uvMaterial.xy*bary.x+b.uvMaterial.xy*bary.y+c.uvMaterial.xy*bary.z;
        float density=max(length(uv1)/max(length(e1),1e-8),length(uv2)/max(length(e2),1e-8));
        MaterialContext context={materialP,uv,max(hit.distance/U.screen.z,.003)*density,float4(0)};
        MaterialSample surface={a.albedo.rgb*bary.x+b.albedo.rgb*bary.y+c.albedo.rgb*bary.z,a.normal.w,0,float3(0),float3(0,0,1)};
        surface=evaluateMaterial(materialIndex(a.uvMaterial.z),context,surface,materials);
        if(abs(detUV)>1e-10)N=materialNormal(N,(e1*uv2.y-e2*uv1.y)/detUV,(e2*uv1.x-e1*uv2.x)/detUV,surface.normal);
        float3 faceN=entering ? N : -N;
        if(dot(faceN,-r.direction)<=0)faceN=offsetN;
        // Bounded rough-interface approximation: sample a GGX visible micro-normal.
        // This remains preview transport, not a full nested-medium path integrator.
        if(surface.roughness>.06){
            float3 tangent=normalize(cross(abs(faceN.z)<.99 ? float3(0,0,1) : float3(0,1,0),faceN));
            float3 bitangent=cross(faceN,tangent);float3 V=-r.direction;
            uint frame=uint(U.reconstruction.w)+boundary*193u;
            uint2 seed=uint2(abs(uv)*65536.0);
            float2 random=float2(screenNoise(seed+uint2(frame*103u,frame*71u)),screenNoise(seed+uint2(frame*53u+231u,frame*97u+17u)));
            float3 H=rtGlossyNormal(float3(dot(V,tangent),dot(V,bitangent),dot(V,faceN)),float2(surface.roughness*surface.roughness),random);
            faceN=normalize(tangent*H.x+bitangent*H.y+faceN*H.z);
        }
        float eta=entering ? 1/optics.y : optics.y;
        float3 P=r.origin+r.direction*hit.distance;
        float3 T=refract(r.direction,faceN,eta);
        float f0=pow((optics.y-1)/(optics.y+1),2.0);
        float fresnel=f0+(1-f0)*pow(1-saturate(dot(-r.direction,faceN)),5.0);
        const float bias=0.00002;
        if (dot(T,T)<1e-10) {
            r.direction=reflect(r.direction,faceN);
            r.origin=P+offsetN*bias;
        } else {
            if (boundary==0) {
                ray reflected; reflected.origin=P+offsetN*bias; reflected.direction=reflect(r.direction,faceN);
                reflected.min_distance=bias; reflected.max_distance=100;
                float4 light=rtIncoming(reflected,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials);
                result += throughput*fresnel*(light.w>0 ? light.rgb : materialEnvironment(reflected.direction,U,materials));
            }
            throughput *= 1-fresnel;
            if (entering) {
                float3 tint=clamp(a.albedo.rgb*bary.x+b.albedo.rgb*bary.y+c.albedo.rgb*bary.z,0.0,1.0);
                float distance=materialAttenuation(materialIndex(a.uvMaterial.z),materials);
                if (distance>0) { interiorTint=tint; interiorDistance=distance; }
                // Without an authored attenuation distance, keep the original
                // subtle per-entry tint so existing dielectrics do not move.
                else throughput *= mix(float3(1),tint,0.035);
            } else interiorDistance=0;
            r.direction=normalize(T); r.origin=P-offsetN*bias;
        }
        r.min_distance=bias; r.max_distance=100;
    }
    // Truncated internally trapped paths contribute no invented background light.
    return float4(result,transmission);
}
// Visible-normal GGX sampling: stretch the view, sample the projected
// hemisphere, then transform the normal back (Heitz 2018, JCGT 7(4):1).
// https://jcgt.org/published/0007/04/01/
inline float3 rtGlossyNormal(float3 view, float2 alpha, float2 sample) {
    float3 stretched = normalize(float3(view.xy*alpha, view.z));
    float3 tangent = stretched.z < 0.9999 ? normalize(cross(float3(0,0,1),stretched)) : float3(1,0,0);
    float3 bitangent = cross(stretched,tangent);
    float2 disk = sqrt(sample.x)*float2(cos(2*M_PI_F*sample.y),sin(2*M_PI_F*sample.y));
    disk.y = mix(sqrt(max(0.0,1-disk.x*disk.x)),disk.y,0.5+0.5*stretched.z);
    float3 hemisphere = tangent*disk.x + bitangent*disk.y + stretched*sqrt(max(0.0,1-dot(disk,disk)));
    return normalize(float3(hemisphere.xy*alpha,max(hemisphere.z,0.0)));
}
kernel void rt_reflections(instance_acceleration_structure scene [[buffer(0)]], constant Uniforms& U [[buffer(1)]],
    device const RTVertex* vertices [[buffer(2)]], device const RTObject* objects [[buffer(3)]],
    device const RTInstance* instances [[buffer(4)]], device const RenderInstance* rigid [[buffer(5)]],
    device const RenderInstance* auxiliary [[buffer(6)]], device const RenderAppearance* appearances [[buffer(7)]],
    constant uint& hasAppearance [[buffer(8)]], constant MaterialResources& materials [[buffer(10)]], depth2d<float,access::read> depth [[texture(0)]],
    texture2d<float,access::read> normal [[texture(1)]], texture2d<float,access::write> output [[texture(2)]],
    texture2d<float,access::read> material [[texture(3)]], texture2d<float,access::read> visibility [[texture(4)]],
    texture2d<float,access::write> hitDistance [[texture(5)]],
    texture2d<float,access::read> anisotropy [[texture(6)]],
    uint2 pixel [[thread_position_in_grid]]) {
    if (any(pixel >= uint2(output.get_width(),output.get_height()))) return;
    // Zero marks pixels without an evaluated specular lobe. Misses use the
    // finite tracing horizon (100 world units), not camera depth or infinity.
    if (U.diffuse.y>0) hitDistance.write(float4(0),pixel);
    float d = depth.read(pixel); float4 nr = normal.read(pixel);
    if (d >= 1) { output.write(float4(0),pixel); return; }
    float2 uv = (float2(pixel)+0.5)/float2(output.get_width(),output.get_height());
    float3 P = worldFromDepth(uv,d,U.invViewProj), N = normalize(nr.xyz), V = normalize(U.eye.xyz-P);
    ray cameraRay; cameraRay.origin=U.eye.xyz; cameraRay.direction=-V;
    float2 cameraClip=cameraRayInterval(cameraRay.direction,U);
    cameraRay.min_distance=cameraClip.x; cameraRay.max_distance=cameraClip.y;
    float transmissionDistance=0;
    float4 transmitted=U.rayBudget.w>0 ? rtTransmission(cameraRay,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials,&transmissionDistance) : float4(0);
    if (transmitted.a>0) {
        if (U.diffuse.y>0) hitDistance.write(float4(transmissionDistance),pixel);
        float fog=horizonFog(length(P-U.eye.xyz));
        // Stored in the same Fresnel-scaled units as opaque corrections so the
        // screen-space gather can mix glass and opaque texels; the receiver
        // divides its own factor back out (surfaceReflection, transmission=true).
        float4 rc=material.read(pixel);
        output.write(float4(mix(transmitted.rgb,materialHorizon(-V,U,materials),fog)*transmitted.a*reflectionFactor(P,N,nr.w,rc.rgb,rc.a,U),1),pixel);
        return;
    }
    // Every roughness now gets a traced lobe. A matte wall used to fall past
    // the screen-space cutoff and keep an unoccluded analytic sky highlight.
    if (dot(N,V) <= 0) { output.write(float4(0),pixel); return; }
    float4 anisotropic=anisotropy.read(pixel);
    float3 tangent = anisotropicTangent(N,anisotropic.xyz);
    float3 bitangent = cross(N,tangent);
    float3 localV = float3(dot(V,tangent),dot(V,bitangent),dot(V,N));
    float2 alpha = anisotropicAlpha(nr.w,anisotropic.w);
    float4 receiver = material.read(pixel);
    float3 F0 = mix(float3(0.04),receiver.rgb,receiver.a);
    float3 correctionSum = float3(0); float coverage = 0;
    float distanceSum=0; uint distanceCount=0;
    // One ray preserves the real-time default; callers can spend more within a frame.
    uint reflectionSamples=uint(max(U.rayBudget.y,1.0));
    for(uint sample=0;sample<reflectionSamples;++sample) {
    uint frame = uint(U.reconstruction.w)*reflectionSamples+sample;
    float2 random = rtSobolSample(pixel,frame,0x9105u);
    float3 localH = rtGlossyNormal(localV,alpha,random);
    float3 H = tangent*localH.x+bitangent*localH.y+N*localH.z;
    float3 R = reflect(-V,H);
    float NdR = dot(N,R);
    if (NdR > 0) {
        float bias = max(0.0001,screenDepth(d,U)/U.screen.z*0.02);
        ray r; r.origin = P+N*bias; r.direction = R; r.min_distance = bias; r.max_distance = 100;
        float sampleDistance=100, emitterDensity=0;
        float4 hit = rtIncoming(r,scene,U,vertices,objects,instances,rigid,auxiliary,appearances,hasAppearance,materials,&sampleDistance,&emitterDensity);
        distanceSum+=sampleDistance; distanceCount+=1;
        float3 incoming = hit.w > 0 ? hit.rgb : materialEnvironment(R,U,materials);
        // A directly hit emitter is also light sampled by the area pass. Weigh
        // this strategy by the balance heuristic instead of disabling one of
        // them; the two weights sum to one for every direction.
        if (emitterDensity>0 && U.areaSettings.x>0) {
            float lightSamples=max(U.areaSettings.y,1.0);
            // The balance heuristic takes the isotropic-equivalent alpha: exact
            // where the material is isotropic, and it only reweights the two
            // estimators against each other, never the lobe's own energy.
            float isotropicAlpha=sqrt(alpha.x*alpha.y);
            incoming *= misBalance(float(reflectionSamples)*ggxVNDFPdf(N,V,R,isotropicAlpha),lightSamples*emitterDensity);
        }
        float viewLambda = anisotropicLambda(localV,alpha);
        float masking = (1+viewLambda)/(1+viewLambda+anisotropicLambda(float3(dot(R,tangent),dot(R,bitangent),NdR),alpha));
        // BRDF*cos/pdf for visible-normal sampling simplifies to Fresnel*G2/G1,
        // times the Kulla-Conty term for the energy one GGX bounce loses.
        float3 fresnel = F0+(1-F0)*pow(1-saturate(dot(V,H)),5.0);
        float3 response = fresnel*masking*ggxEnergyCompensation(F0,saturate(localV.z),nr.w);
        correctionSum += incoming*response;
        coverage += 1;
    }
    }
    if (U.diffuse.y>0 && distanceCount>0) hitDistance.write(float4(distanceSum/float(distanceCount)),pixel);
    correctionSum /= float(reflectionSamples); coverage /= float(reflectionSamples);
    // A below-surface sample has zero incoming radiance, but still replaces
    // the analytic raster environment, exactly like every other HQ sample.
    correctionSum -= materialEnvironment(reflect(-V,N),U,materials,nr.w)*reflectionFactor(P,N,nr.w,receiver.rgb,receiver.a,U);
    // No roughness fades out of the traced set any more, so nothing has to be
    // handed back to the analytic baseline at a confidence boundary.
    correctionSum *= 1-horizonFog(length(P-U.eye.xyz));
    output.write(float4(correctionSum,coverage),pixel);
}
""" + diffuseRayShaderSource
