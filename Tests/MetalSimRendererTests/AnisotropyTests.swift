import Metal
import XCTest
@testable import MetalSimRenderer

@MainActor
final class AnisotropyTests: XCTestCase {
    func testGPUDistributionRotationAndMaterialTransport() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var material = GPUSimSurfaceMaterial()
        material.anisotropy = 0.8
        material.anisotropyRotation = .pi / 2
        let resources = try GPUSimMaterialLibrary(device: device, materials: [material])
        let source = makeRenderShaderSource() + """
        kernel void anisotropyProbe(device float4* out [[buffer(0)]], constant MaterialResources& resources [[buffer(10)]]) {
            float3 N=float3(0,0,1), V=N, H=normalize(float3(.3,0,1)), L=reflect(-V,H);
            float2 x=anisotropicDG(N,V,L,H,.4,float4(1,0,0,.8));
            float2 y=anisotropicDG(N,V,L,H,.4,float4(0,1,0,.8));
            float2 negative=anisotropicDG(N,V,L,H,.4,float4(1,0,0,-.8));
            float2 iso=anisotropicAlpha(.4,0);
            out[0]=float4(x.x,y.x,negative.x,x.y);
            out[1]=float4(materialAnisotropy(1,resources),iso);
            out[2]=float4(anisotropicTangent(N,N),0);
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "anisotropyProbe")))
        let output = try XCTUnwrap(device.makeBuffer(length:48,options:.storageModeShared))
        let command = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(output,offset:0,index:0)
        resources.bind(encoder)
        encoder.dispatchThreads(MTLSize(width:1,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:1,height:1,depth:1))
        encoder.endEncoding();command.commit();command.waitUntilCompleted()
        XCTAssertEqual(command.status,.completed)
        let result=output.contents().bindMemory(to:SIMD4<Float>.self,capacity:3)
        XCTAssertGreaterThan(result[0].x,result[0].y*2)
        XCTAssertEqual(result[0].y,result[0].z,accuracy:0.0001)
        XCTAssertTrue((0...1).contains(result[0].w))
        XCTAssertEqual(result[1].x,0.8,accuracy:0.0001)
        XCTAssertEqual(result[1].y,Float.pi/2,accuracy:0.0001)
        XCTAssertEqual(result[1].z,0.16,accuracy:0.0001)
        XCTAssertEqual(result[1].w,0.16,accuracy:0.0001)
        XCTAssertEqual(result[2].x*result[2].x+result[2].y*result[2].y,1,accuracy:0.0001)
        XCTAssertEqual(result[2].z,0,accuracy:0.0001)
        for value: Float in [1.1, -.infinity, .nan] {
            material.anisotropy=value
            XCTAssertThrowsError(try GPUSimMaterialLibrary(device:device,materials:[material]))
        }
    }
}
