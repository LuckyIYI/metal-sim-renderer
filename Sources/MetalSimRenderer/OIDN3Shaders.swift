/// Temporal Viewport model of Open Image Denoise 3, on the tensor operations of
/// Metal Performance Primitives. Needs Metal 4; compiled when OIDN 3 is first used.
///
/// - Activations are signed bytes (code - 128). The correction is folded into the
///   bias, so every product is int8 x int8 -> int32.
/// - Neighbouring pixels are neighbours in memory: a 3x3 convolution is three
///   products with an overlapping left operand, and nothing is copied.
/// - A network block is one kernel. What lies between its input and output stays
///   in threadgroup memory.
/// - Arithmetic is IEEE and unfused. One code flipped at a rounding tie would
///   change much of the output: harmless, but it would hide errors.
let oidn3ShaderSource = #"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#pragma METAL fp contract(off)
using namespace metal;
using namespace mpp::tensor_ops;

// ---- products ----

// emit(row, column, v4) receives four adjacent columns of sum_r A_r (M x K, row stride lda) * B_r (K x N, dense),
// with A_r = A + r * step and B_r = B + r * K * N.
template <int M, int N, int K, int RUNS, class Acc, class AP, class WP, class F>
inline void gemm(AP A, int lda, int step, WP B, F emit) {
  constexpr auto d = matmul2d_descriptor(M, N, K, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  using extents2 = dextents<int, 2>;
  using strides2 = array<int, 2>;
  using AT = tensor<remove_pointer_t<AP>, extents2, tensor_inline>;
  using WT = tensor<remove_pointer_t<WP>, extents2, tensor_inline>;
  AT a0(A, extents2(K, M), strides2{1, lda}); WT b0(B, extents2(N, K), strides2{1, N});
  auto as = a0.template slice<K, M>(0, 0); auto bs = b0.template slice<N, K>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(as), decltype(bs), Acc>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); i++) acc[i] = 0;
#pragma unroll
  for (int r = 0; r < RUNS; r++) {
    AT ta(A + r * step, extents2(K, M), strides2{1, lda}); WT tb(B + r * K * N, extents2(N, K), strides2{1, N});
    auto a = ta.template slice<K, M>(0, 0); auto b = tb.template slice<N, K>(0, 0);
    op.run(a, b, acc);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); i += 4) {
    auto id = acc.get_multidimensional_index(i);
    emit(int(id[1]), int(id[0]), vec<Acc, 4>(acc[i], acc[i + 1], acc[i + 2], acc[i + 3]));
  }
}

// ---- one network block ----

// Activations are NHWC with a border pixel of -128 (code 0).
struct Conv { uint weights, quant; };              // byte offset; float4 offset of scale, bias and correction
struct BlockP {
  int width, height, srcStride, dstStride, headStride, skipStride;
  Conv spat, expd, proj, head;
  float residual;
  int headPlane;                                   // offset of the second plane of the finest head
};
struct Quant {
  const device float4* q; int n;                   // n = channels / 4
  float4 operator()(int4 a, int c) const { return float4(a + as_type<int4>(q[2 * n + c / 4])) * q[c / 4] + q[n + c / 4]; }
};
inline char4 code(float4 v) { return char4(int4(rint(clamp(v, 0.f, 255.f))) - 128); }
// 8-bit float with 3 exponent and 4 mantissa bits, for the filter weights.
inline char4 e3m4(float4 v) {
  float4 a = abs(v) / 32; uint4 b = as_type<uint4>(a);
  uint4 r = min(((b + 0x3ffffu + ((b >> 19) & 1)) >> 19) - 125 * 16, 127u);
  uint4 c = select(r, uint4(rint(a * 32)), a < 0.5f);
  return as_type<char4>(uchar4(c | (as_type<uint4>(v) >> 24 & 128)));
}
enum { FULL, POOL, NONE };                         // output: all pixels, 2x2 maximum, only the head
constexpr int larger(int a, int b) { return a > b ? a : b; }

// 3x3 convolution to CO channels, then EX expanded channels and the projection back with a residual. A threadgroup of
// SG simdgroups owns TX x TY pixels. JOIN: the input is src, enlarged twice, plus skip. HC: channels of the prediction head.
template <int CI, int CO, int NS, int EX, bool PROJ, int HC, int TAIL, bool JOIN, int SG>
kernel void block(const device int8_t* src [[buffer(0)]], device int8_t* dst [[buffer(1)]], const device int8_t* skip [[buffer(2)]],
                  device char4* head [[buffer(3)]], const device int8_t* weights [[buffer(4)]], const device float4* quant [[buffer(5)]],
                  constant BlockP& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint ti [[thread_index_in_threadgroup]]) {
  constexpr int TX = 32, TY = 2, PX = TX * TY, NE = 64;
  constexpr int JX = TX + 2, JY = TY + 2;          // the joined input with its border shares memory with the expansion
  threadgroup int8_t x[PX * CO];
  threadgroup int8_t e[larger(EX ? PX * EX : 4, JOIN ? JX * JY * CI : 4)];
  const int x0 = tg.x * TX, y0 = tg.y * TY;
  if (JOIN) {
    constexpr int I4 = CI / 4;
    for (int i = ti; i < JX * JY * I4; i += SG * 32) {
      const int m = i / I4, c = i % I4, X = x0 + m % JX, Y = y0 + m / JX;   // with the border: pixel + 1
      const short4 u = short4(((const device char4*)src)[(((Y + 1) >> 1) * p.srcStride + ((X + 1) >> 1)) * I4 + c]);
      ((threadgroup char4*)e)[i] = char4(min(u + short4(((const device char4*)skip)[(Y * p.skipStride + X) * I4 + c]) + 128, 127));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  {
    const Quant q{quant + p.spat.quant, CO / 4};
    for (int t = sg; t < TY * CO / NS; t += SG) {
      const int r = t % TY, n = (t / TY) * NS;
      auto emit = [&](int m, int c, int4 a) { *(threadgroup char4*)(x + (r * TX + m) * CO + n + c) = code(q(a, n + c)); };
      device int8_t* w = (device int8_t*)weights + p.spat.weights + n * 9 * CI;
      if (JOIN) gemm<TX, NS, 3 * CI, 3, int>(e + r * JX * CI, CI, JX * CI, w, emit);
      else gemm<TX, NS, 3 * CI, 3, int>((device int8_t*)src + ((y0 + r) * p.srcStride + x0) * CI, CI, p.srcStride * CI, w, emit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (EX) {
    constexpr int XE = EX ? EX : 16;
    const Quant q{quant + p.expd.quant, EX / 4};
    for (int t = sg; t < TY * XE / NE; t += SG) {
      const int r = t % TY, n = (t / TY) * NE;
      gemm<TX, NE, CO, 1, int>(x + r * TX * CO, CO, 0, (device int8_t*)weights + p.expd.weights + n * CO,
        [&](int m, int c, int4 a) { *(threadgroup char4*)(e + (r * TX + m) * EX + n + c) = code(q(a, n + c)); });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PROJ) {                                    // in place over the 3x3 output, which is also the residual
      const Quant q{quant + p.proj.quant, CO / 4};
      for (int t = sg; t < TY * CO / NS; t += SG) {
        const int r = t % TY, n = (t / TY) * NS;
        gemm<TX, NS, XE, 1, int>(e + r * TX * EX, EX, 0, (device int8_t*)weights + p.proj.weights + n * EX,
          [&](int m, int c, int4 a) {
            threadgroup char4* o = (threadgroup char4*)(x + (r * TX + m) * CO + n + c);
            *o = code(q(a, n + c) + (float4(*o) + 128) * p.residual); });
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (HC) {                                        // stored at twice the resolution, HC / 4 channels
    constexpr int NH = 64, HI = EX && !PROJ ? EX : CO;
    threadgroup int8_t* in = EX && !PROJ ? e : x;
    const Quant q{quant + p.head.quant, HC / 4};
    for (int t = sg; t < TY * HC / NH; t += SG) {
      const int r = t % TY, n = (t / TY) * NH;
      gemm<TX, NH, HI, 1, int>(in + r * TX * HI, HI, 0, (device int8_t*)weights + p.head.weights + n * HI,
        [&](int m, int c, int4 a) {
          const int phase = (n + c) / (HC / 4), ch = (n + c) % (HC / 4), X = x0 + m, Y = y0 + r;
          if (X < p.width && Y < p.height)
            head[((Y * 2 + (phase >> 1)) * p.headStride + X * 2 + (phase & 1)) * 4 + (ch / 4 & 3) + (ch / 16) * p.headPlane] = e3m4(q(a, n + c)); });
    }
  }
  const threadgroup char4* xx = (const threadgroup char4*)x;
  constexpr int C4 = CO / 4;
  if (TAIL == POOL) {
    for (int i = ti; i < TX / 2 * C4; i += SG * 32) {
      const int m = i / C4, c = i % C4, X = x0 / 2 + m, Y = y0 / 2;
      if (X >= p.width / 2) continue;
      const threadgroup char4* a = xx + 2 * m * C4 + c;
      ((device char4*)dst)[((Y + 1) * p.dstStride + X + 1) * C4 + c] = max(max(a[0], a[C4]), max(a[TX * C4], a[(TX + 1) * C4]));
    }
  } else if (TAIL == FULL) {
    for (int i = ti; i < PX * C4; i += SG * 32) {
      const int m = i / C4, c = i % C4, X = x0 + m % TX, Y = y0 + m / TX;
      if (X < p.width && Y < p.height) ((device char4*)dst)[((Y + 1) * p.dstStride + X + 1) * C4 + c] = xx[i];
    }
  }
}
#define BLOCK(name, ...) template [[host_name(name)]] kernel void block<__VA_ARGS__>(const device int8_t*, device int8_t*, const device int8_t*, \
  device char4*, const device int8_t*, const device float4*, constant BlockP&, uint2, uint, uint);
//              CI   CO  NS   EX  PROJ   HC  TAIL  JOIN  SG
BLOCK("enc0",  128,  96, 48, 192, true,   0, POOL, false, 4)
BLOCK("enc1",   96,  96, 48, 192, true,   0, POOL, false, 4)
BLOCK("enc2",   96, 128, 64, 256, true,   0, POOL, false, 4)
BLOCK("enc3",  128, 128, 64, 256, true,   0, POOL, false, 4)
BLOCK("enc4a", 128, 192, 64,   0, false,  0, FULL, false, 4)
BLOCK("enc4b", 192, 128, 64,   0, false, 64, FULL, false, 4)
BLOCK("dec3",  128,  96, 48, 192, true,  64, FULL, true, 8)
BLOCK("dec2",   96,  96, 48, 192, true,  64, FULL, true, 8)
BLOCK("dec1",   96, 128, 64, 256, true,  64, FULL, true, 8)
BLOCK("dec0",  128, 128, 64, 256, false, 128, NONE, true, 8)

// ---- features ----

struct FrameP {
  int iw, ih, w, h, pw, ph, embedStride, valid;    // input, output, padded output; valid: there is a history
  float2 jitter, down;                             // input / output size
  float accum, disocclusion;
  int nx, ny;                                      // exposure tiles
};
constant constexpr float MAXF = 3.402823466e38f, MAXH = 65504.f;
using Tex = texture2d<float, access::read>;
inline float4 num(float4 v) { return select(v, 0.f, (as_type<uint4>(v) & 0x7fffffffu) > 0x7f800000u); }
// Perceptual curve the network was trained with.
inline float3 pu(float3 x) {
  x = clamp(x, 0.f, MAXF);
  const float3 c = select(select(.192653254f * log(x + .00626026094f) + .998620152f, 1.64593172f * pow(x, .431384981f) - .00294139609f, x <= .0322087631f),
                          1412.83765f * x, x <= 1.57945760e-6f);
  return c / (.192653254f * log(MAXH + .00626026094f) + .998620152f);
}
inline uint2 cl(int2 p, int2 s) { return uint2(clamp(p, 0, s - 1)); }
inline float2 source(int2 p, constant FrameP& f) { return (float2(p) + .5f) * f.down + f.jitter; }

kernel void exposure_bins(Tex color [[texture(0)]], device float* bins [[buffer(0)]], constant FrameP& f [[buffer(1)]],
                          uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
  const uint2 a = g * uint2(f.iw, f.ih) / uint2(f.nx, f.ny), n = (g + 1) * uint2(f.iw, f.ih) / uint2(f.nx, f.ny) - a;
  float s = 0;
  for (uint k = i; k < n.x * n.y; k += 32) s += dot(clamp(num(color.read(a + uint2(k % n.x, k / n.x))).rgb, 0.f, MAXF), float3(.212671f, .71516f, .072169f));
  s = simd_sum(s);
  if (!i) bins[g.y * f.nx + g.x] = s / float(n.x * n.y);
}
kernel void exposure_reduce(const device float* bins [[buffer(0)]], constant FrameP& f [[buffer(1)]], const device float* prev [[buffer(2)]],
                            device float* next [[buffer(3)]], uint i [[thread_index_in_simdgroup]]) {
  const int n = f.nx * f.ny; float s = 0, c = 0;
  for (int k = i; k < n; k += 32) if (bins[k] > 1e-8f) { s += log2(bins[k]); c++; }
  s = simd_sum(s); c = simd_sum(c);
  if (i) return;
  const float before = f.valid ? prev[0] : 1; float v = before;
  if (c > 0) { const float e = .18f / exp2(s / c); if (e > 0 && e <= MAXF) v = f.valid ? 1 / (.05f / e + .95f / before) : e; }
  next[0] = v;
}

inline float zlin(float d) { return d > 0 && d < MAXF ? d : MAXF; }
inline float2 displacement(float2 v, constant FrameP& f) { return clamp(f.valid ? v : 0.f, -MAXH, MAXH); }
// Motion of the nearest surface around each pixel, how much of it was visible before, and depth steps.
kernel void geometry(Tex depth [[texture(5)]], Tex motion [[texture(6)]], device half4* geo [[buffer(0)]], constant FrameP& f [[buffer(1)]],
                     const device float* oldz [[buffer(2)]], device float* newz [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint ti [[thread_index_in_threadgroup]]) {
  threadgroup float4 tile[18 * 18];                // motion, depth
  const int2 s(f.w, f.h), org = int2(tg) * 16;
  for (int i = ti; i < 18 * 18; i += 256) {
    const uint2 q = cl(org + int2(i % 18, i / 18) - 1, s); const float3 v = num(motion.read(q)).xyz;
    tile[i] = float4(v.xy, clamp(v.z, -MAXF, MAXF), zlin(depth.read(q).x));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int2 l(ti % 16, ti / 16), p = org + l;
  if (any(p >= s)) return;
  const threadgroup float4* mid = tile + (l.y + 1) * 18 + l.x + 1;
  const float raw = mid[0].w; float near = raw, proj = raw + mid[0].z; float2 mv = mid[0].xy;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    if (!x && !y) continue;
    const float4 m = mid[y * 18 + x];
    if (m.w < near) { near = m.w; mv = m.xy; }
    proj = min(proj, m.w + m.z);
  }
  proj = min(proj, MAXF);
  newz[p.y * f.w + p.x] = near;
  mv = displacement(mv, f);
  float vis = 0;
  if (f.valid) {
    const float2 past = float2(p) + mv; const int2 b = int2(floor(past)); const float2 t = past - floor(past);
    for (int k = 0; k < 4; k++) {
      const int2 o(k & 1, k >> 1), q = b + o;
      if (any(q < 0) || any(q >= s)) continue;
      const float old = oldz[q.y * f.w + q.x];
      if (abs(proj - old) < f.disocclusion * max(old, 1e-7f)) vis += (o.x ? t.x : 1 - t.x) * (o.y ? t.y : 1 - t.y);
    }
  }
  geo[p.y * f.w + p.x] = half4(half2(mv), half(vis), half(raw == MAXF ? (near == MAXF ? 0.f : 1.f) : (raw - near) / raw));
}
inline float4 catmull(float t) {
  const float u = t * t;
  return float4(t * (-.5f + t * (1 - .5f * t)), 1 + u * (-2.5f + 1.5f * t), t * (.5f + t * (2 - 1.5f * t)), u * (-.5f + .5f * t));
}

// Features and the two half precision layers. A threadgroup owns 32 x ER output pixels, one row per simdgroup; each 2 x 2
// pixels become one pixel with four times the channels.
constant constexpr int ER = 4;
kernel void embed(Tex color [[texture(0)]], Tex albedo [[texture(1)]], Tex normal [[texture(2)]], Tex specular [[texture(3)]],
                  Tex rough [[texture(4)]], Tex motion [[texture(6)]], const device half4* geo [[buffer(0)]], constant FrameP& f [[buffer(1)]],
                  const device float* expo [[buffer(2)]], const device half4* oldc [[buffer(3)]], const device half4* oldh [[buffer(4)]],
                  device half4* warped [[buffer(5)]], device half* wa [[buffer(6)]], device half* wb [[buffer(7)]],
                  const device float4* ba [[buffer(8)]], const device float4* bb [[buffer(9)]], device char4* dst [[buffer(10)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint ti [[thread_index_in_threadgroup]]) {
  threadgroup half F[ER * 32 * 32]; threadgroup half G[ER * 32 * 64]; threadgroup int8_t O[ER * 32 * 32];
  const int2 org = int2(tg) * int2(32, ER), in(f.iw, f.ih), out(f.w, f.h);
  {
    const int2 p = org + int2(ti % 32, ti / 32);
    float v[32]; for (int i = 0; i < 32; i++) v[i] = 0;
    if (all(p < out)) {
      const float2 pos = source(p, f); const uint2 q = cl(int2(floor(pos)), in), u = uint2(p);
      const float3 c = pu(num(color.read(q)).rgb * expo[0]), a = clamp(num(albedo.read(u)).rgb, 0.f, 1.f),
                   n = clamp(num(normal.read(u)).rgb, -1.f, 1.f) * .5f + .5f, s = clamp(num(specular.read(u)).rgb, 0.f, 1.f);
      const half4 g = geo[p.y * f.w + p.x];
      const float speed = length(displacement(num(motion.read(u)).xy, f));
      float4 C = 0, H = 0;                         // history: colour, hidden state
      if (f.valid) {
        const float2 past = float2(p) + float2(g.xy), fl = floor(past); const int2 b = int2(fl);
        if (all(past == fl)) {                     // at rest: the weights would pick this pixel alone
          if (all(b >= 0) && all(b < out)) { C = float4(oldc[b.y * f.w + b.x]); H = float4(oldh[b.y * f.w + b.x]); }
        } else {
        const float4 wx = catmull(past.x - fl.x), wy = catmull(past.y - fl.y);
        float4 lc = MAXH, hc = -MAXH, lh = MAXH, hh = -MAXH;
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
          const int2 t = b + int2(x, y) - 1; float4 c4 = 0, h4 = 0;
          if (all(t >= 0) && all(t < out)) { c4 = float4(oldc[t.y * f.w + t.x]); h4 = float4(oldh[t.y * f.w + t.x]); }
          const float w = wx[x] * wy[y]; C += w * c4; H += w * h4;
          if ((x == 1 || x == 2) && (y == 1 || y == 2)) { lc = min(lc, c4); hc = max(hc, c4); lh = min(lh, h4); hh = max(hh, h4); }
        }
        C = clamp(C, lc, hc); H = clamp(H, lh, hh);
        }
      }
      const int at = (p.y * f.w + p.x) * 2; warped[at] = half4(C); warped[at + 1] = half4(H);
      const float3 wc = pu(C.rgb * expo[0]);
      v[0] = c.x; v[1] = c.y; v[2] = c.z; v[3] = a.x; v[4] = a.y; v[5] = a.z; v[6] = s.x; v[7] = s.y; v[8] = s.z;
      v[9] = n.x; v[10] = n.y; v[11] = n.z; v[12] = clamp(num(rough.read(u)).x, 0.f, 1.f);
      v[13] = g.z; v[14] = g.w; v[15] = pos.x - floor(pos.x); v[16] = pos.y - floor(pos.y);
      v[17] = min(speed, 1.f); v[18] = min(speed / 64, 1.f); v[19] = wc.x; v[20] = wc.y; v[21] = wc.z;
      v[22] = H.x; v[23] = H.y; v[24] = H.z; v[25] = H.w;
    }
    for (int i = 0; i < 32; i++) F[ti * 32 + i] = half(v[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  gemm<32, 64, 32, 1, float>(F + sg * 32 * 32, 32, 0, wa, [&](int m, int c, float4 a) {
    *(threadgroup half4*)(G + (sg * 32 + m) * 64 + c) = half4(max(a + ba[c / 4], 0.f)); });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  gemm<32, 32, 64, 1, float>(G + sg * 32 * 64, 64, 0, wb, [&](int m, int c, float4 a) {
    *(threadgroup char4*)(O + (sg * 32 + m) * 32 + c) = code(a + bb[c / 4]); });
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = ti; i < ER / 2 * 16 * 32; i += ER * 32) {
    const int m = i / 32 % 16, r = i / 512, c = i % 32, y = int(tg.y) * ER / 2 + r; const threadgroup int8_t* o = O + (2 * r * 32 + 2 * m) * 32 + c;
    if (2 * y < f.ph) dst[((y + 1) * f.embedStride + int(tg.x) * 16 + m + 1) * 32 + c] = char4(o[0], o[32], o[32 * 32], o[33 * 32]);
  }
}

// ---- reconstruction ----

inline float4 logit(char4 c) {                     // inverse of e3m4
  const uint4 u = uint4(as_type<uchar4>(c)); const float4 a = float4(as_type<half4>(ushort4((u & 127) << 6))) * 8192;
  return select(a, -a, (u & 128) != 0);
}
struct Logits {                                    // 16 predictions of one pixel
  float v[16];
  Logits(const device char4* p) { for (int i = 0; i < 4; i++) { const float4 l = logit(p[i]); for (int k = 0; k < 4; k++) v[4 * i + k] = l[k]; } }
  template <int M> void soft(int a) {
    float h = v[a], s = 0;
    for (int i = 1; i < M; i++) h = max(h, v[a + i]);
    for (int i = 0; i < M; i++) { v[a + i] = exp(v[a + i] - h); s += v[a + i]; }
    s = 1 / s;
    for (int i = 0; i < M; i++) v[a + i] *= s;
  }
  float sig(int i) const { return 1 / (1 + exp(-v[i])); }
};
// Filters the input to the output size and blends it with the history.
kernel void pyramid0(Tex color [[texture(0)]], constant FrameP& f [[buffer(1)]], const device char4* head [[buffer(2)]],
                     const device half4* warped [[buffer(3)]], device half4* hidden [[buffer(4)]], device half4* dst [[buffer(5)]],
                     uint2 g [[thread_position_in_grid]]) {
  const int2 in(f.iw, f.ih), out(f.w, f.h), p = min(int2(g), out - 1);
  Logits l(head + (f.pw * f.ph + p.y * f.pw + p.x) * 4); const int at = p.y * f.w + p.x;
  const float gate = f.valid ? l.sig(5) * f.accum : 0;
  if (all(int2(g) < out)) {
    const float4 cur(l.sig(0), l.sig(1), l.sig(2), l.sig(3));
    hidden[at] = half4(cur + (float4(warped[2 * at + 1]) - cur) * (l.sig(4) * gate));
  }
  const float mix = l.sig(15) * gate; l.soft<9>(6);
  const int2 b = int2(floor(source(p, f))); float4 v = 0;
  for (int k = 0; k < 9; k++) v += clamp(num(color.read(cl(b + int2(k % 3, k / 3) - 1, in))), 0.f, MAXH) * l.v[6 + k];
  v += (float4(warped[2 * at]) - v) * mix;
  dst[g.y * f.pw + g.x] = half4(v);
}
kernel void downsample(const device half4* s [[buffer(0)]], device half4* d [[buffer(1)]], constant int& w [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
  const device half4* a = s + (g.y * 2 * w + g.x) * 2;
  d[g.y * w + g.x] = half4((float4(a[0]) + float4(a[1]) + float4(a[2 * w]) + float4(a[2 * w + 1])) * .25f);
}
struct FilterP { int w, h, ow; };
template <bool COARSE, bool FINAL>
kernel void reconstruct(const device char4* head [[buffer(0)]], const device half4* fine [[buffer(1)]], const device half4* lower [[buffer(2)]],
                        device half4* dst [[buffer(3)]], constant FilterP& p [[buffer(4)]], texture2d<float, access::write> img [[texture(0)]],
                        uint2 g [[thread_position_in_grid]]) {
  const int2 q = int2(g), s(p.w, p.h);
  Logits l(head + (q.y * p.w + q.x) * 4); l.soft<9>(0); float4 v = 0;
  for (int k = 0; k < 9; k++) { const uint2 t = cl(q + int2(k % 3, k / 3) - 1, s); v += float4(fine[t.y * p.w + t.x]) * l.v[k]; }
  if (COARSE) {
    l.soft<4>(9); float4 u = 0; const int2 b = (q - 1) >> 1;
    for (int k = 0; k < 4; k++) { const uint2 t = cl(b + int2(k & 1, k >> 1), s / 2); u += float4(lower[t.y * (p.w / 2) + t.x]) * l.v[9 + k]; }
    v += (u - v) * l.sig(13);
  }
  const half4 o = half4(v);
  if (FINAL) { dst[q.y * p.ow + q.x] = o; img.write(max(float4(o), 0.f), g); } else dst[q.y * p.w + q.x] = o;
}
#define FILTER(name, ...) template [[host_name(name)]] kernel void reconstruct<__VA_ARGS__>(const device char4*, const device half4*, const device half4*, \
  device half4*, constant FilterP&, texture2d<float, access::write>, uint2);
FILTER("filter4", false, false) FILTER("filter", true, false) FILTER("filter0", true, true)
"""#
