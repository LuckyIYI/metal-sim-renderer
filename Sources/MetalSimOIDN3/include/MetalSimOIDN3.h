// Temporal Viewport model of Open Image Denoise 3 on Metal 4 tensor operations.
// Internal to MetalSimRenderer, which compiles the shaders and checks support.
#pragma once
#import <Metal/Metal.h>
#include <simd/simd.h>

NS_ASSUME_NONNULL_BEGIN

extern NSErrorDomain const MSROIDN3ErrorDomain;
/// A kernel needs more threadgroup memory than the device has.
static const NSInteger MSROIDN3ErrorThreadgroupMemory = 2;

/// Pipelines and weights. Independent of the image size.
@interface MSROIDN3Model : NSObject
- (nullable instancetype)initWithLibrary:(id<MTLLibrary>)library weights:(NSData *)tza error:(NSError **)error;
- (instancetype)init NS_UNAVAILABLE;
@end

/// Inputs and output of one frame, in any float format. Colour is linear and has the
/// input size; everything else has the output size and no jitter.
@interface MSROIDN3Frame : NSObject
@property(nonatomic, strong, nullable) id<MTLTexture> color, diffuseAlbedo, specularAlbedo, normal, roughness;
/// Linear view depth; 0 where there is no surface.
@property(nonatomic, strong, nullable) id<MTLTexture> depth;
/// xy: current to previous position in output pixels. z: previous minus current view depth.
@property(nonatomic, strong, nullable) id<MTLTexture> motion;
/// Needs MTLTextureUsageShaderWrite.
@property(nonatomic, strong, nullable) id<MTLTexture> output;
/// Input pixels, -0.5 ... 0.5: output position x is found at input position x + jitter.
@property(nonatomic) simd_float2 jitter;
/// Ignore the history.
@property(nonatomic) BOOL reset;
@end

/// Working memory and history for one input and output size.
@interface MSROIDN3Network : NSObject
/// The output must be 1 to 3 times the input in each direction.
- (nullable instancetype)initWithModel:(MSROIDN3Model *)model input:(MTLSize)input output:(MTLSize)output
                                 error:(NSError **)error;
- (instancetype)init NS_UNAVAILABLE;
/// Returns NO if no command encoder could be created.
- (BOOL)encodeFrame:(MSROIDN3Frame *)frame commandBuffer:(id<MTLCommandBuffer>)command;
@end

NS_ASSUME_NONNULL_END
