// Runs gsplat_composite.metal's two fragment programs on a row of pixels for
// every conversion in composite_test_cases.hpp and requires them to agree with
// convertColor(), their CPU reference.

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

#include "composite_test_cases.hpp"

using namespace gaussian_splatting_rviz_plugins;  // NOLINT
using namespace gaussian_splatting_rviz_plugins::verification;  // NOLINT

int main(int argc, char ** argv)
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s gsplat_composite.metal\n", argv[0]);
    return 2;
  }
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::printf("no Metal device; skipped\n");
      return 77;
    }
    NSError * error = nil;
    NSString * source = [NSString stringWithContentsOfFile:@(argv[1])
      encoding:NSUTF8StringEncoding error:&error];
    // What Ogre puts in front of a program, and a triangle over the target.
    source = [NSString stringWithFormat:
      @"#include <metal_stdlib>\n#define CONST_SLOT_START 16\nusing namespace metal;\n%@\n"
      "vertex CompositeOut test_vp(uint id [[vertex_id]]) {\n"
      "  CompositeOut out;\n"
      "  const float2 p = float2(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0);\n"
      "  out.position = float4(p, 0.0, 1.0);\n"
      "  out.uv = float2(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y);\n"
      "  return out;\n}\n", source];
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    if (!library) {
      std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
      return 1;
    }

    const std::vector<std::array<float, 4>> pixels = compositePixels();
    const NSUInteger width = pixels.size();
    MTLTextureDescriptor * descriptor = [MTLTextureDescriptor
      texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:width height:1
      mipmapped:NO];
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    descriptor.storageMode = MTLStorageModeShared;
    id<MTLTexture> input = [device newTextureWithDescriptor:descriptor];
    id<MTLTexture> output = [device newTextureWithDescriptor:descriptor];
    [input replaceRegion:MTLRegionMake2D(0, 0, width, 1) mipmapLevel:0
      withBytes:pixels.data() bytesPerRow:width * 16];
    id<MTLSamplerState> sampler =
      [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
    id<MTLCommandQueue> queue = [device newCommandQueue];

    int failures = 0;
    float worst = 0.0f;
    for (NSString * name in @[@"gsplat_composite_fp", @"gsplat_composite_upscaled_fp"]) {
      MTLRenderPipelineDescriptor * pipeline_descriptor = [MTLRenderPipelineDescriptor new];
      pipeline_descriptor.vertexFunction = [library newFunctionWithName:@"test_vp"];
      pipeline_descriptor.fragmentFunction = [library newFunctionWithName:name];
      pipeline_descriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
      id<MTLRenderPipelineState> pipeline =
        [device newRenderPipelineStateWithDescriptor:pipeline_descriptor error:&error];
      if (!pipeline) {
        std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
        return 1;
      }
      for (const ColorConversion & conversion : compositeConversions()) {
        MTLRenderPassDescriptor * pass = [MTLRenderPassDescriptor new];
        pass.colorAttachments[0].texture = output;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLRenderCommandEncoder> encoder =
          [commands renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:pipeline];
        [encoder setFragmentBytes:&conversion length:sizeof(conversion) atIndex:16];
        for (NSUInteger slot = 0; slot < 2; ++slot) {
          [encoder setFragmentTexture:input atIndex:slot];
          [encoder setFragmentSamplerState:sampler atIndex:slot];
        }
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        std::vector<std::array<float, 4>> result(width);
        [output getBytes:result.data() bytesPerRow:width * 16
          fromRegion:MTLRegionMake2D(0, 0, width, 1) mipmapLevel:0];
        worst = std::max(worst, compareComposite(conversion, pixels, result, failures));
      }
    }
    std::printf(
      "Metal composite: %zu pixels, %zu conversions, largest difference %.5f, %d failures\n",
      pixels.size(), compositeConversions().size(), worst, failures);
    return failures == 0 ? 0 : 1;
  }
}
