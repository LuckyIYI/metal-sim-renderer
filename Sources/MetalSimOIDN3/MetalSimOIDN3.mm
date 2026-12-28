#import "MetalSimOIDN3.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <string>
#include <vector>

NSErrorDomain const MSROIDN3ErrorDomain = @"MetalSimOIDN3";

namespace {

NSError *failure(NSString *reason) {
  return [NSError errorWithDomain:MSROIDN3ErrorDomain code:1 userInfo:@{NSLocalizedDescriptionKey : reason}];
}

// ---- weights file ----

struct Tensor {
  std::vector<uint32_t> dims;
  char type;
  const uint8_t *data;
  size_t size;
};
using Tensors = std::map<std::string, Tensor>;

/// Reads the table of a TZA 3 file. The tensors point into `file`.
bool readTza(NSData *file, Tensors &out) {
  const uint8_t *bytes = (const uint8_t *)file.bytes;
  const size_t length = file.length;
  size_t at = 0;
  bool ok = true;
  auto get = [&](void *p, size_t n) {
    if (n > length || at > length - n) {
      ok = false;
      memset(p, 0, n);
    } else {
      memcpy(p, bytes + at, n);
      at += n;
    }
  };
  uint16_t magic;
  uint8_t major, minor;
  uint64_t table;
  get(&magic, 2); get(&major, 1); get(&minor, 1); get(&table, 8);
  if (!ok || magic != 0x41D7 || major != 3 || table >= length) return false;
  at = table;
  uint32_t count;
  get(&count, 4);
  for (uint32_t i = 0; i < count && ok; i++) {
    uint16_t nameLength;
    get(&nameLength, 2);
    if (nameLength > 256) return false;
    std::string name(nameLength, 0);
    get(&name[0], nameLength);
    uint8_t rank, compression;
    get(&rank, 1);
    if (rank > 8) return false;
    Tensor t;
    t.dims.resize(rank);
    get(t.dims.data(), 4 * rank);
    at += rank; // layout
    uint64_t offset, size;
    get(&t.type, 1); get(&compression, 1); get(&offset, 8); get(&size, 8);
    size_t expected = t.type == 'f' ? 4 : t.type == 'h' ? 2 : 1;
    for (uint32_t d : t.dims) expected *= d;
    if (!ok || compression || size != expected || size > length || offset > length - size) return false;
    t.data = bytes + offset;
    t.size = size;
    out[name] = t;
  }
  return ok;
}

// ---- layout shared with the shaders ----

struct Conv { uint32_t weights, quant; };
struct BlockP {
  int width, height, srcStride, dstStride, headStride, skipStride;
  Conv spat, expd, proj, head;
  float residual;
  int headPlane;
};
struct FrameP {
  int iw, ih, w, h, pw, ph, embedStride, valid;
  simd_float2 jitter, down;
  float accum, disocclusion;
  int nx, ny;
};
struct FilterP { int w, h, ow; };

/// One network block: channels in and out, channels per product for the 3x3 convolution
/// and projection, expanded channels, whether they are projected back, pixel size
/// (2 << level output pixels), prediction head (-1: none), buffers, simdgroups.
struct Block {
  const char *name;
  int in, out, step, expanded;
  bool project;
  int level, head;
  const char *src, *dst, *skip;
  int simdgroups;
};
const Block blocks[] = {
    {"enc0", 128, 96, 48, 192, true, 0, -1, "embed", "enc0", nullptr, 4},
    {"enc1", 96, 96, 48, 192, true, 1, -1, "enc0", "enc1", nullptr, 4},
    {"enc2", 96, 128, 64, 256, true, 2, -1, "enc1", "enc2", nullptr, 4},
    {"enc3", 128, 128, 64, 256, true, 3, -1, "enc2", "enc3", nullptr, 4},
    {"enc4a", 128, 192, 64, 0, false, 4, -1, "enc3", "enc4a", nullptr, 4},
    {"enc4b", 192, 128, 64, 0, false, 4, 4, "enc4a", "up3", nullptr, 4},
    {"dec3", 128, 96, 48, 192, true, 3, 3, "up3", "up2", "enc2", 8},
    {"dec2", 96, 96, 48, 192, true, 2, 2, "up2", "up1", "enc1", 8},
    {"dec1", 96, 128, 64, 256, true, 1, 1, "up1", "up0", "enc0", 8},
    {"dec0", 128, 128, 64, 256, false, 0, 0, "up0", nullptr, "embed", 8}};
constexpr int blockCount = sizeof blocks / sizeof *blocks;
constexpr int tileWidth = 32, tileHeight = 2;

int headChannels(const Block &b) { return b.head ? 64 : 128; }
int rowStride(int width) { return (width + 31) / 32 * 32 + 2; }

} // namespace

@implementation MSROIDN3Model {
@public
  id<MTLDevice> _device;
  std::map<std::string, id<MTLComputePipelineState>> _pipelines;
  std::map<std::string, id<MTLBuffer>> _buffers;
  BlockP _blocks[blockCount]; // without sizes
  float _accum, _disocclusion;
}

- (instancetype)initWithLibrary:(id<MTLLibrary>)library weights:(NSData *)tza error:(NSError **)error {
  if (!(self = [super init])) return nil;
  NSError *__autoreleasing ignored;
  if (!error) error = &ignored;
  _device = library.device;
  Tensors tensors;
  if (!readTza(tza, tensors)) {
    *error = failure(@"not a valid TZA 3 file");
    return nil;
  }

  std::vector<std::string> names = {"exposure_bins", "exposure_reduce", "geometry", "embed", "pyramid0",
                                    "downsample", "filter4", "filter", "filter0"};
  for (const Block &b : blocks) names.push_back(b.name);
  for (const std::string &name : names) {
    MTLComputePipelineDescriptor *d = [MTLComputePipelineDescriptor new];
    d.label = [@"OIDN 3 " stringByAppendingString:@(name.c_str())];
    d.computeFunction = [library newFunctionWithName:@(name.c_str())];
    if (!d.computeFunction) {
      *error = failure([@"missing shader " stringByAppendingString:@(name.c_str())]);
      return nil;
    }
    id<MTLComputePipelineState> p = [_device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone
                                                                        reflection:nil error:error];
    if (!p) return nil;
    if (p.threadExecutionWidth != 32) {
      *error = failure(@"unexpected SIMD width");
      return nil;
    }
    if (p.staticThreadgroupMemoryLength > _device.maxThreadgroupMemoryLength) { // a dispatch would stop the process
      *error = [NSError errorWithDomain:MSROIDN3ErrorDomain code:MSROIDN3ErrorThreadgroupMemory
                               userInfo:@{NSLocalizedDescriptionKey : @"not enough threadgroup memory"}];
      return nil;
    }
    _pipelines[name] = p;
  }

  // Panels of `step` outputs, [rows of taps][taps * inputs][step], and per output the scale, the
  // bias and a correction, because the shaders use signed activations.
  std::vector<int8_t> weights;
  std::vector<float> quant;
  bool valid = true;
  auto pack = [&](const std::string &name, int k, int in, int out, int step, int paddedHead) {
    Conv c = {};
    auto w = tensors.find(name + ".weight"), s = tensors.find(name + ".scale"), b = tensors.find(name + ".bias");
    if (w == tensors.end() || s == tensors.end() || b == tensors.end() || w->second.type != 'b' ||
        w->second.dims != std::vector<uint32_t>{(uint32_t)out, (uint32_t)in, (uint32_t)k, (uint32_t)k} ||
        s->second.size != 4 * out || b->second.size != 4 * out) {
      valid = false;
      return c;
    }
    const int padded = paddedHead ? paddedHead : out;
    const int8_t *source = (const int8_t *)w->second.data;
    c.weights = (uint32_t)weights.size();
    c.quant = (uint32_t)quant.size() / 4;
    weights.resize(weights.size() + (size_t)padded * in * k * k);
    quant.resize(quant.size() + 3 * padded);
    std::vector<float> scale(out), bias(out);
    memcpy(scale.data(), s->second.data, 4 * out);
    memcpy(bias.data(), b->second.data, 4 * out);
    for (int o = 0; o < out; o++) {
      int q = o;
      if (paddedHead) { // 2 x 2 phase first; the finest head starts its second plane at channel 16
        const int channel = o / 4 + (paddedHead == 128 && o / 4 >= 14 ? 2 : 0);
        q = (o % 4) * (padded / 4) + channel;
      }
      int32_t sum = 0;
      for (int y = 0; y < k; y++) for (int x = 0; x < k; x++) for (int i = 0; i < in; i++) {
        const int8_t v = source[(((size_t)o * in + i) * k + y) * k + x];
        sum += v;
        weights[c.weights + ((size_t)(q / step) * k * k * in + (y * k + x) * in + i) * step + q % step] = v;
      }
      sum *= 128;
      quant[c.quant * 4 + q] = scale[o];
      quant[c.quant * 4 + padded + q] = bias[o];
      memcpy(&quant[c.quant * 4 + 2 * padded + q], &sum, 4);
    }
    return c;
  };
  auto scalar = [&](const std::string &name, float &value) {
    auto t = tensors.find(name);
    if (t == tensors.end() || t->second.type != 'f' || t->second.size != 4) valid = false;
    else memcpy(&value, t->second.data, 4);
  };
  for (int i = 0; i < blockCount; i++) {
    const Block &b = blocks[i];
    const std::string name = b.name;
    BlockP p = {};
    p.spat = pack(name + ".spat_conv", 3, b.in, b.out, b.step, 0);
    if (b.expanded) p.expd = pack(name + ".expd_conv", 1, b.out, b.expanded, 64, 0);
    if (b.project) {
      p.proj = pack(name + ".proj_conv", 1, b.expanded, b.out, b.step, 0);
      scalar(name + ".proj_conv.residual_scale", p.residual);
    }
    if (b.head >= 0) {
      // 3x3 filter; blend with the coarser level (5); history and first filter at the finest (16)
      const int channels = 9 + (b.head == 4 ? 0 : 5) + (b.head == 0 ? 16 : 0);
      const int in = b.expanded && !b.project ? b.expanded : b.out;
      p.head = pack(name + ".fe_conv", 1, in, channels * 4, 64, headChannels(b));
    }
    _blocks[i] = p;
  }
  scalar("accum_scale", _accum);
  scalar("disocclusion_threshold", _disocclusion);

  auto upload = [&](const std::string &name, const void *data, size_t size) {
    id<MTLBuffer> buffer = [_device newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
    buffer.label = [@"OIDN 3 " stringByAppendingString:@(name.c_str())];
    _buffers[name] = buffer;
    return buffer != nil;
  };
  bool allocated = true;
  // The two half precision layers, transposed, with inputs padded to a multiple of 32.
  auto packHalf = [&](const std::string &name, int in, int out, int padded) {
    auto w = tensors.find(name + ".weight"), b = tensors.find(name + ".bias");
    if (w == tensors.end() || b == tensors.end() || w->second.type != 'h' || w->second.size != 2 * in * out ||
        b->second.size != 4 * out) {
      valid = false;
      return;
    }
    std::vector<uint16_t> source(in * out), packed(padded * out);
    memcpy(source.data(), w->second.data, w->second.size);
    for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) packed[i * out + o] = source[o * in + i];
    allocated = upload(name, packed.data(), packed.size() * 2) && allocated;
    allocated = upload(name + ".bias", b->second.data, 4 * out) && allocated;
  };
  packHalf("embed.conv_a", 26, 64, 32);
  packHalf("embed.conv_b", 64, 32, 64);
  if (!valid) {
    *error = failure(@"unexpected network layout in the weights");
    return nil;
  }
  if (!upload("weights", weights.data(), weights.size()) || !upload("quant", quant.data(), quant.size() * 4) || !allocated) {
    *error = failure(@"could not allocate the weights");
    return nil;
  }
  return self;
}
@end

@implementation MSROIDN3Frame
@end

@implementation MSROIDN3Network {
  MSROIDN3Model *_model;
  std::map<std::string, id<MTLBuffer>> _buffers;
  BlockP _blocks[blockCount];
  FrameP _frame;
  int _parity;
  bool _hasHistory;
}

- (instancetype)initWithModel:(MSROIDN3Model *)model input:(MTLSize)input output:(MTLSize)output error:(NSError **)error {
  if (!(self = [super init])) return nil;
  NSError *__autoreleasing ignored;
  if (!error) error = &ignored;
  _model = model;
  auto fits = [](size_t in, size_t out) { return in > 0 && out >= in && out <= 3 * in; };
  if (!fits(input.width, output.width) || !fits(input.height, output.height)) {
    *error = failure(@"the output must be 1 to 3 times the input");
    return nil;
  }
  const int w = (int)output.width, h = (int)output.height, iw = (int)input.width, ih = (int)input.height;
  FrameP &f = _frame;
  f.iw = iw; f.ih = ih; f.w = w; f.h = h;
  f.pw = std::max(64, (w + 31) / 32 * 32);
  f.ph = (h + 31) / 32 * 32;
  f.embedStride = rowStride(f.pw / 2);
  f.down = simd_make_float2((float)((double)iw / w), (float)((double)ih / h)); // here, not on the GPU: exact ties matter
  f.accum = model->_accum;
  f.disocclusion = model->_disocclusion;
  f.nx = (iw + 15) / 16;
  f.ny = (ih + 15) / 16;

  bool allocated = true;
  auto alloc = [&](const std::string &name, size_t bytes) -> void * {
    id<MTLBuffer> buffer = [model->_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buffer) {
      allocated = false;
      return nullptr;
    }
    buffer.label = [@"OIDN 3 " stringByAppendingString:@(name.c_str())];
    _buffers[name] = buffer;
    return buffer.contents;
  };
  // Activations with a border of code 0, stored as -128.
  auto activations = [&](const char *name, int level, int channels) {
    const int width = (f.pw / 2) >> level, height = (f.ph / 2) >> level;
    const size_t bytes = (size_t)rowStride(width) * (height + (height & 1) + 2) * channels;
    if (void *p = alloc(name, bytes)) memset(p, 0x80, bytes);
  };
  activations("embed", 0, 128);
  for (int i = 0; i < blockCount; i++) {
    const Block &b = blocks[i];
    BlockP &p = _blocks[i];
    p = model->_blocks[i];
    p.width = (f.pw / 2) >> b.level;
    p.height = (f.ph / 2) >> b.level;
    const bool pools = b.head < 0 && b.dst != std::string("enc4a");
    p.srcStride = rowStride(b.skip ? p.width / 2 : p.width); // decoders read the coarser level
    p.skipStride = rowStride(p.width);
    p.dstStride = rowStride(pools ? p.width / 2 : p.width);
    p.headStride = p.width * 2;
    p.headPlane = p.width * 2 * p.height * 2 * 4;
    if (b.dst) activations(b.dst, b.level + (pools ? 1 : 0), b.out);
    if (b.head >= 0) alloc("head" + std::to_string(b.head), (size_t)p.width * 2 * p.height * 2 * headChannels(b) / 4);
  }
  for (int level = 0; level < 5; level++) {
    const size_t bytes = (size_t)(f.pw >> level) * (f.ph >> level) * 8;
    alloc("pyramid" + std::to_string(level), bytes);
    if (level) alloc("filtered" + std::to_string(level), bytes);
  }
  const size_t pixels = (size_t)w * h;
  alloc("bins", (size_t)f.nx * f.ny * 4);
  alloc("geometry", pixels * 8);
  alloc("warped", pixels * 16);
  for (const char *i : {"0", "1"}) { // this frame and the previous one
    alloc(std::string("exposure") + i, 16);
    alloc(std::string("color") + i, pixels * 8);
    alloc(std::string("hidden") + i, pixels * 8);
    alloc(std::string("depth") + i, pixels * 4);
  }
  if (!allocated) {
    *error = failure(@"could not allocate working memory");
    return nil;
  }
  return self;
}

- (BOOL)encodeFrame:(MSROIDN3Frame *)frame commandBuffer:(id<MTLCommandBuffer>)command {
  id<MTLComputeCommandEncoder> e = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
  if (!e) return NO;
  e.label = @"OIDN 3";
  FrameP f = _frame;
  f.valid = _hasHistory && !frame.reset;
  f.jitter = frame.jitter;
  const std::string now = std::to_string(_parity), before = std::to_string(1 - _parity);

  auto barrier = [&] { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
  auto pipeline = [&](const std::string &name) { [e setComputePipelineState:_model->_pipelines[name]]; };
  auto buffer = [&](const std::string &name, int index) { [e setBuffer:_buffers[name] offset:0 atIndex:index]; };
  auto weights = [&](const std::string &name, int index) { [e setBuffer:_model->_buffers[name] offset:0 atIndex:index]; };
  auto groups = [&](int x, int y, int threads) {
    [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
  };
  auto pixels = [&](int w, int h) {
    [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  };

  // ---- features ----
  pipeline("exposure_bins");
  [e setBytes:&f length:sizeof f atIndex:1];
  [e setTexture:frame.color atIndex:0];
  buffer("bins", 0);
  groups(f.nx, f.ny, 32);

  pipeline("geometry");
  [e setTexture:frame.depth atIndex:5];
  [e setTexture:frame.motion atIndex:6];
  buffer("geometry", 0); buffer("depth" + before, 2); buffer("depth" + now, 3);
  groups((f.w + 15) / 16, (f.h + 15) / 16, 256);

  barrier();
  pipeline("exposure_reduce");
  buffer("bins", 0); buffer("exposure" + before, 2); buffer("exposure" + now, 3);
  groups(1, 1, 32);

  barrier();
  pipeline("embed");
  [e setTexture:frame.diffuseAlbedo atIndex:1];
  [e setTexture:frame.normal atIndex:2];
  [e setTexture:frame.specularAlbedo atIndex:3];
  [e setTexture:frame.roughness atIndex:4];
  buffer("geometry", 0); buffer("exposure" + now, 2); buffer("color" + before, 3); buffer("hidden" + before, 4);
  buffer("warped", 5); buffer("embed", 10);
  weights("embed.conv_a", 6); weights("embed.conv_b", 7); weights("embed.conv_a.bias", 8); weights("embed.conv_b.bias", 9);
  groups(f.pw / 32, f.ph / 4, 128);

  // ---- network ----
  weights("weights", 4); weights("quant", 5);
  for (int i = 0; i < blockCount; i++) {
    const Block &b = blocks[i];
    barrier();
    pipeline(b.name);
    buffer(b.src, 0); buffer(b.dst ? b.dst : b.src, 1); buffer(b.skip ? b.skip : b.src, 2);
    buffer(b.head >= 0 ? "head" + std::to_string(b.head) : "bins", 3); // unused without a head
    [e setBytes:&_blocks[i] length:sizeof(BlockP) atIndex:6];
    groups((_blocks[i].width + tileWidth - 1) / tileWidth, (_blocks[i].height + tileHeight - 1) / tileHeight, 32 * b.simdgroups);
  }

  // ---- filters predicted by the network, coarse to fine ----
  barrier();
  pipeline("pyramid0");
  [e setBytes:&f length:sizeof f atIndex:1];
  buffer("head0", 2); buffer("warped", 3); buffer("hidden" + now, 4); buffer("pyramid0", 5);
  pixels(f.pw, f.ph);
  pipeline("downsample");
  for (int level = 1; level < 5; level++) {
    barrier();
    buffer("pyramid" + std::to_string(level - 1), 0); buffer("pyramid" + std::to_string(level), 1);
    int width = f.pw >> level;
    [e setBytes:&width length:4 atIndex:2];
    pixels(width, f.ph >> level);
  }
  for (int level = 4; level >= 0; level--) {
    const std::string n = std::to_string(level);
    FilterP p = {f.pw >> level, f.ph >> level, f.w};
    barrier();
    pipeline(level == 4 ? "filter4" : level ? "filter" : "filter0");
    buffer("head" + n, 0); buffer("pyramid" + n, 1);
    buffer(level < 4 ? "filtered" + std::to_string(level + 1) : "pyramid4", 2); // unused at the coarsest level
    buffer(level ? "filtered" + n : "color" + now, 3);
    [e setBytes:&p length:sizeof p atIndex:4];
    if (level) {
      pixels(p.w, p.h);
    } else {
      [e setTexture:frame.output atIndex:0];
      pixels(f.w, f.h);
    }
  }
  [e endEncoding];
  _parity = 1 - _parity;
  _hasHistory = true;
  return YES;
}
@end
