#include "model/cpu_caps.h"
#include "model/vae_native_step.h"

#ifdef FORNACE_VOICE_CPU_ONLY

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#if defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>
#include <arm_sve.h>
#endif
#include <mlx/backend/cpu/encoder.h>
#include <mlx/3rdparty/pocketfft.h>
#include <mlx/primitives.h>
#include <complex>
#include <simd/math.h>
#include <simd/vector.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "common/dims.h"
#include "model/lm_prefill_sme.h"
#include "model/vendor_team.h"

namespace fornace_voice {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#if defined(__ARM_FEATURE_SME2)

namespace {

constexpr int kLayers = kLmLayers;         // 24
constexpr int kH = kLmHidden;              // 896
constexpr int kInter = kLmIntermediate;    // 4864
constexpr int kInterHalf = kInter / 2;        // 2432
constexpr int kHeads = kLmHeads;           // 14
constexpr int kKvHeads = kLmKvHeads;       // 2
constexpr int kHeadDim = kLmHeadDim;       // 64
constexpr int kQkvOut = kLmQkvDim;         // 1152
constexpr int kHeadOut = 3530;                // 2 * 1765
constexpr int kMagBinsLocal = 1765;
constexpr int kHeadOutPad = 3584;             // 56 * 64
constexpr int kMaxRows = 160;                 // 10 blocks of 16 rows max (up to 39 ticks!)
constexpr int kMaxBlocks = 10;
constexpr int kMaxChunks = 48;
constexpr int kMaxKvLen = kVaeWindow + kMaxRows;  // 84
constexpr float kRmsEps = 1.0e-6f;
constexpr float kRopeTheta = 1000000.0f;

static_assert(kH % 64 == 0);
static_assert(kInter % 64 == 0);
static_assert(kInterHalf % 2 == 0);
static_assert(kQkvOut % 64 == 0);
static_assert(kHeadOutPad % 64 == 0);
static_assert(kHeads == kKvHeads * 7);

using U = uint16_t;

static void* alloc_aligned_128(size_t bytes) {
  size_t aligned = (bytes + 127) & ~size_t(127);
  void* p = nullptr;
  if (posix_memalign(&p, 128, aligned ? aligned : 128) != 0 || !p) {
    throw std::bad_alloc();
  }
  return p;
}

struct AlignedBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  AlignedBuf() = default;
  explicit AlignedBuf(size_t nbytes) : ptr(alloc_aligned_128(nbytes)), bytes(nbytes) {}
  ~AlignedBuf() {
    if (ptr) std::free(ptr);
  }
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
  AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  AlignedBuf& operator=(AlignedBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) std::free(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  template <typename T>
  T* as() {
    return static_cast<T*>(ptr);
  }
  template <typename T>
  const T* as() const {
    return static_cast<const T*>(ptr);
  }
};

static inline float widen_bf16(U x) {
  return std::bit_cast<float>(static_cast<uint32_t>(x) << 16);
}

static inline U narrow_rne(float x) {
  if (std::isnan(x)) return 0x7FC0u;
  uint32_t u = std::bit_cast<uint32_t>(x);
  u += ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<U>(u >> 16);
}

#pragma clang fp contract(off)
static inline U bf16_add(U a, U b) { return narrow_rne(widen_bf16(a) + widen_bf16(b)); }
static inline U bf16_sub(U a, U b) { return narrow_rne(widen_bf16(a) - widen_bf16(b)); }
static inline U bf16_mul(U a, U b) { return narrow_rne(widen_bf16(a) * widen_bf16(b)); }

// Exact MLX simd::exp<float, 1>
static inline float mlx_exp_f32_scalar(float x_init) {
  float x = x_init * 1.442695f;
  float ipart = std::floor(x + 0.5f);
  float fpart = x - ipart;
  x = 1.535336188319500e-4f;
  x = std::fma(x, fpart, 1.339887440266574e-3f);
  x = std::fma(x, fpart, 9.618437357674640e-3f);
  x = std::fma(x, fpart, 5.550332471162809e-2f);
  x = std::fma(x, fpart, 2.402264791363012e-1f);
  x = std::fma(x, fpart, 6.931472028550421e-1f);
  x = std::fma(x, fpart, 1.000000000000000f);
  int32_t epart = (static_cast<int32_t>(ipart) + 127) << 23;
  float res = std::isnan(x_init) ? x_init : (std::bit_cast<float>(epart) * x);
  if (x_init > 88.0f) res = std::numeric_limits<float>::infinity();
  if (x_init < -88.0f) res = 0.0f;
  return res;
}

// Exact MLX simd::sincos<Sine, float, 1>
template <bool Sine>
static inline float mlx_sincos_f32_scalar(float in) {
  if (std::fabs(in) > 8388608.0f) return Sine ? std::sin(in) : std::cos(in);
  bool sign_sin = (in < 0.0f);
  float x = std::fabs(in);
  float y = x * 1.27323954473516f;
  uint32_t emm2 = static_cast<uint32_t>(y);
  emm2 = (emm2 + 1u) & ~1u;
  y = static_cast<float>(emm2);
  bool poly_mask = ((emm2 & 2u) != 0u);
  x = std::fma(y, -0.78515625f, x);
  x = std::fma(y, -2.4187564849853515625e-4f, x);
  x = std::fma(y, -3.77489497744594108e-8f, x);
  sign_sin = sign_sin ^ ((emm2 & 4u) != 0u);
  bool sign_cos = (((emm2 - 2u) & 4u) != 0u);
  float z = x * x;
  float y1 = std::fma(z, 2.443315711809948e-5f, -1.388731625493765e-3f);
  float y2 = std::fma(z, -1.9515295891e-4f, 8.3321608736e-3f);
  y1 = std::fma(y1, z, 4.166664568298827e-2f);
  y2 = std::fma(y2, z, -1.6666654611e-1f);
  y1 = (y1 * z) * z;
  y2 = y2 * z;
  y2 = std::fma(x, y2, x);
  y1 = std::fma(z, -0.5f, y1) + 1.0f;
  if constexpr (Sine) {
    float ys = poly_mask ? y1 : y2;
    return sign_sin ? -ys : ys;
  } else {
    float yc = poly_mask ? y2 : y1;
    return sign_cos ? yc : -yc;
  }
}

// Exact MLX simd::sincos<Sine, float, 8>
template <bool Sine>
static inline simd_float8 mlx_sincos_f32_8(simd_float8 in) {
  if (simd::any(simd::abs(in) > 8388608.0f)) {
    float tmp[8];
    std::memcpy(tmp, &in, sizeof(tmp));
    for (float& v : tmp) v = Sine ? std::sin(v) : std::cos(v);
    simd_float8 out;
    std::memcpy(&out, tmp, sizeof(tmp));
    return out;
  }
  auto sign_mask_sin = simd::convert<int>(in < 0.0f);
  simd_float8 x = simd::abs(in);
  simd_float8 y = x * 1.27323954473516f;
  simd_uint8 emm2 = simd::convert<uint32_t>(y);
  emm2 = (emm2 + 1u) & ~1u;
  y = simd::convert<float>(emm2);
  auto poly_mask = simd::convert<int>((emm2 & 2u) != 0u);
  x = simd::muladd(y, simd_float8(-0.78515625f), x);
  x = simd::muladd(y, simd_float8(-2.4187564849853515625e-4f), x);
  x = simd::muladd(y, simd_float8(-3.77489497744594108e-8f), x);
  sign_mask_sin = sign_mask_sin ^ simd::convert<int>((emm2 & 4u) != 0u);
  auto sign_mask_cos = simd::convert<int>(((emm2 - 2u) & 4u) != 0u);
  simd_float8 z = x * x;
  simd_float8 y1 =
      simd::muladd(z, simd_float8(2.443315711809948e-5f), simd_float8(-1.388731625493765e-3f));
  simd_float8 y2 =
      simd::muladd(z, simd_float8(-1.9515295891e-4f), simd_float8(8.3321608736e-3f));
  y1 = simd::muladd(y1, z, simd_float8(4.166664568298827e-2f));
  y2 = simd::muladd(y2, z, simd_float8(-1.6666654611e-1f));
  y1 = (y1 * z) * z;
  y2 = y2 * z;
  y2 = simd::muladd(x, y2, x);
  y1 = simd::muladd(z, simd_float8(-0.5f), y1) + 1.0f;
  if constexpr (Sine) {
    simd_float8 ys = simd::bitselect(y2, y1, poly_mask);
    return simd::bitselect(ys, -ys, sign_mask_sin);
  } else {
    simd_float8 yc = simd::bitselect(y1, y2, poly_mask);
    return simd::bitselect(-yc, yc, sign_mask_cos);
  }
}

static const std::array<U, 65536>& silu_bf16_lut() {
  static const auto lut = []() {
    std::array<U, 65536> t{};
    for (uint32_t bits = 0; bits < 65536; ++bits) {
      U g = static_cast<U>(bits);
      float gf = widen_bf16(g);
      U abs_g = narrow_rne(std::abs(gf));
      U exp_g = narrow_rne(mlx_exp_f32_scalar(widen_bf16(abs_g)));
      float y = 1.0f / (1.0f + widen_bf16(exp_g));
      U sig = (gf < 0.0f) ? narrow_rne(y) : narrow_rne(1.0f - y);
      t[bits] = bf16_mul(g, sig);
    }
    return t;
  }();
  return lut;
}

// Exact MLX simd::exp<float, 8>
static inline simd_float8 mlx_exp_f32_8(simd_float8 x_init) {
  simd_float8 x = x_init * 1.442695f;
  simd_float8 ipart = simd::floor(x + 0.5f);
  simd_float8 fpart = x - ipart;
  x = simd_float8(1.535336188319500e-4f);
  x = simd::muladd(x, fpart, simd_float8(1.339887440266574e-3f));
  x = simd::muladd(x, fpart, simd_float8(9.618437357674640e-3f));
  x = simd::muladd(x, fpart, simd_float8(5.550332471162809e-2f));
  x = simd::muladd(x, fpart, simd_float8(2.402264791363012e-1f));
  x = simd::muladd(x, fpart, simd_float8(6.931472028550421e-1f));
  x = simd::muladd(x, fpart, simd_float8(1.000000000000000f));
  simd_int8 epart = (simd::convert<int>(ipart) + 127) << 23;
  simd_float8 eflt;
  std::memcpy(&eflt, &epart, sizeof(eflt));
  simd_float8 res =
      simd::bitselect(eflt * x, x_init, simd::convert<int>(x_init != x_init));
  res = simd::bitselect(res, simd_float8(std::numeric_limits<float>::infinity()),
                        simd::convert<int>(x_init > 88.0f));
  res = simd::bitselect(res, simd_float8(0.0f), simd::convert<int>(x_init < -88.0f));
  return res;
}

static const std::array<float, 32>& rope_inv_freqs() {
  static const auto inv = []() {
    std::array<float, 32> a{};
    const float c = std::log(kRopeTheta) / 32.0f;
    for (int i = 0; i < 32; i += 8) {
      simd_float8 ar = {-float(i),     -float(i + 1), -float(i + 2), -float(i + 3),
                        -float(i + 4), -float(i + 5), -float(i + 6), -float(i + 7)};
      simd_float8 e = mlx_exp_f32_8(ar * c);
      std::memcpy(a.data() + i, &e, 32);
    }
    return a;
  }();
  return inv;
}

static inline void compute_rope_cos_sin(float pos, U* coss, U* sins) {
  const auto& inv = rope_inv_freqs();
  for (int i = 0; i < 32; i += 8) {
    simd_float8 iv;
    std::memcpy(&iv, inv.data() + i, sizeof(iv));
    simd_float8 th = simd_float8(pos) * iv;
    simd_float8 cs = mlx_sincos_f32_8<false>(th);
    simd_float8 sn = mlx_sincos_f32_8<true>(th);
    float ctmp[8], stmp[8];
    std::memcpy(ctmp, &cs, sizeof(ctmp));
    std::memcpy(stmp, &sn, sizeof(stmp));
    for (int k = 0; k < 8; ++k) {
      coss[i + k] = narrow_rne(ctmp[k]);
      sins[i + k] = narrow_rne(stmp[k]);
    }
  }
}

static inline void apply_rope_head_inplace(U* h, const U* coss, const U* sins) {
  for (int i = 0; i < 32; ++i) {
    const U x0 = h[i];
    const U x1 = h[i + 32];
    const U c = coss[i];
    const U s = sins[i];
    h[i] = bf16_sub(bf16_mul(x0, c), bf16_mul(x1, s));
    h[i + 32] = bf16_add(bf16_mul(x0, s), bf16_mul(x1, c));
  }
}

static BNNSNDArrayDescriptor bnns_desc(size_t rows, size_t cols) {
  BNNSNDArrayDescriptor d{};
  d.layout = BNNSDataLayoutRowMajorMatrix;
  d.size[0] = cols;
  d.size[1] = rows;
  d.stride[0] = 1;
  d.stride[1] = cols;
  d.data_type = BNNSDataTypeBFloat16;
  d.data_scale = 1.0f;
  d.flags = BNNSNDArrayFlagBackpropSet;
  return d;
}

// Per-thread cached 1-thread BNNS filters for the rare L < 32 SV regime
// (first ~7 ticks of an utterance, where Apple BNNS uses its small-K path).
struct SmallSvBnns {
  BNNSFilter filters[8][32]{};
  ~SmallSvBnns() {
    for (int m = 0; m < 8; ++m)
      for (int l = 0; l < 32; ++l)
        if (filters[m][l]) BNNSFilterDestroy(filters[m][l]);
  }
  BNNSFilter get(int cn, int L) {
    BNNSFilter& f = filters[cn][L];
    if (!f) {
      BNNSLayerParametersBroadcastMatMul p{};
      p.alpha = 1.0f;
      p.beta = 0.0f;
      p.transB = false;
      p.iA_desc = bnns_desc(static_cast<size_t>(cn), static_cast<size_t>(L));
      p.iB_desc = bnns_desc(static_cast<size_t>(L), kHeadDim);
      p.o_desc = bnns_desc(static_cast<size_t>(cn), kHeadDim);
      BNNSFilterParameters opt{};
      opt.n_threads = 1;
      f = BNNSFilterCreateLayerBroadcastMatMul(&p, &opt);
      if (!f) throw std::runtime_error("VaeNative: BNNS small-SV filter creation failed");
    }
    return f;
  }
};

struct SpinBarrier {
  size_t total = 1;
  alignas(64) std::atomic<size_t> arrived{0};
  alignas(64) std::atomic<uint32_t> gen{0};
  alignas(64) std::atomic<uint32_t> sleepers{0};

  void wait() {
    if (total <= 1) return;
    const uint32_t g = gen.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      arrived.store(0, std::memory_order_relaxed);
      gen.fetch_add(1, std::memory_order_seq_cst);
      if (__builtin_expect(sleepers.load(std::memory_order_seq_cst) != 0, 0)) {
        gen.notify_all();
      }
    } else {
      for (int spin = 0; spin < 256; ++spin) {
        if (gen.load(std::memory_order_acquire) != g) return;
        __builtin_arm_yield();
      }
      for (int y = 0; y < 8; ++y) {
        if (gen.load(std::memory_order_acquire) != g) return;
        std::this_thread::yield();
      }
      sleepers.fetch_add(1, std::memory_order_seq_cst);
      while (gen.load(std::memory_order_seq_cst) == g) {
        gen.wait(g, std::memory_order_acquire);
      }
      sleepers.fetch_sub(1, std::memory_order_release);
    }
  }
};

// Pack BF16 weight matrix W (logical [K, N]) into planar SME2 tiles:
// [ceil(N/64), K, 64] BF16, zero-padding columns [N, N_pad).
static void pack_sme2_weights(const mx::array& w, U* dst, int K, int N, int N_pad) {
  const bool trans_contig =
      (!w.flags().row_contiguous && w.strides()[0] == 1 && w.strides()[1] == K);
  const bool row_contig =
      (w.flags().row_contiguous && w.strides()[0] == N && w.strides()[1] == 1);
  if (!trans_contig && !row_contig) {
    throw std::runtime_error("VaeNative: unexpected weight layout");
  }
  const U* src = reinterpret_cast<const U*>(w.data<mx::bfloat16_t>());
  const int n_tiles = N_pad / 64;
  for (int t = 0; t < n_tiles; ++t) {
    U* tile_dst = dst + static_cast<size_t>(t) * K * 64;
    for (int k = 0; k < K; ++k) {
      U* row_dst = tile_dst + static_cast<size_t>(k) * 64;
      for (int c = 0; c < 64; ++c) {
        const int col = t * 64 + c;
        if (col < N) {
          row_dst[c] = trans_contig ? src[static_cast<size_t>(col) * K + k]
                                    : src[static_cast<size_t>(k) * N + col];
        } else {
          row_dst[c] = 0;
        }
      }
    }
  }
}

// Pack fused gate|up [K=896, 2*I=9728] into interleaved tile pairs:
// [76][2 (gate, up)][896][64] BF16 for sequential L2 prefetching.
static void pack_sme2_gate_up(const mx::array& w, U* dst) {
  const bool trans_contig =
      (!w.flags().row_contiguous && w.strides()[0] == 1 && w.strides()[1] == kH);
  const bool row_contig =
      (w.flags().row_contiguous && w.strides()[0] == 2 * kInter && w.strides()[1] == 1);
  if (!trans_contig && !row_contig) {
    throw std::runtime_error("VaeNative: unexpected gate_up weight layout");
  }
  const U* src = reinterpret_cast<const U*>(w.data<mx::bfloat16_t>());
  constexpr int n_tiles = kInter / 64;  // 76
  for (int t = 0; t < n_tiles; ++t) {
    U* g_dst = dst + static_cast<size_t>(t) * 2 * kH * 64;
    U* u_dst = g_dst + static_cast<size_t>(kH) * 64;
    for (int k = 0; k < kH; ++k) {
      U* gr = g_dst + static_cast<size_t>(k) * 64;
      U* ur = u_dst + static_cast<size_t>(k) * 64;
      for (int c = 0; c < 64; ++c) {
        const int col_g = t * 64 + c;
        const int col_u = kInter + col_g;
        if (trans_contig) {
          gr[c] = src[static_cast<size_t>(col_g) * kH + k];
          ur[c] = src[static_cast<size_t>(col_u) * kH + k];
        } else {
          gr[c] = src[static_cast<size_t>(k) * (2 * kInter) + col_g];
          ur[c] = src[static_cast<size_t>(k) * (2 * kInter) + col_u];
        }
      }
    }
  }
}

static void widen_vec_bf16(const mx::array& v, float* dst, int n, int n_pad) {
  const U* src = reinterpret_cast<const U*>(v.data<mx::bfloat16_t>());
  for (int i = 0; i < n; ++i) dst[i] = widen_bf16(src[i]);
  for (int i = n; i < n_pad; ++i) dst[i] = 0.0f;
}

// Strict-K FP32 FMOPA core over K (even) for 1 block of <=16 rows and 64 cols.
// `a` is [K, 16] BF16, `w` is [K, 64] BF16. Leaves results in ZA0..ZA3.
static inline void fmopa_64_core(const U* a, const U* w, int K)
    __arm_streaming __arm_inout("za") {
  auto pn16 = svptrue_c16();
  auto pg16 = svptrue_b16();
  auto p32 = svptrue_b32();
  auto zero = svdup_u16(0);
  svzero_za();
  for (int p = 0; p < K; p += 2, a += 32, w += 128) {
    svuint16_t xv = svld1_u16(pg16, a);
    svuint16x2_t xz = svzip_u16_x2(svcreate2_u16(zero, xv));
    svfloat32_t x0 = svreinterpret_f32_u16(svget2_u16(xz, 0));
    svfloat32_t x1 = svreinterpret_f32_u16(svget2_u16(xz, 1));

    svuint16x2_t ww0 = svld1_u16_x2(pn16, w);
    svuint16x2_t z01 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww0, 0)));
    svuint16x2_t z23 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww0, 1)));
    svmopa_za32_f32_m(0, p32, p32, x0, svreinterpret_f32_u16(svget2_u16(z01, 0)));
    svmopa_za32_f32_m(1, p32, p32, x0, svreinterpret_f32_u16(svget2_u16(z01, 1)));
    svmopa_za32_f32_m(2, p32, p32, x0, svreinterpret_f32_u16(svget2_u16(z23, 0)));
    svmopa_za32_f32_m(3, p32, p32, x0, svreinterpret_f32_u16(svget2_u16(z23, 1)));

    svuint16x2_t ww1 = svld1_u16_x2(pn16, w + 64);
    svuint16x2_t y01 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww1, 0)));
    svuint16x2_t y23 = svzip_u16_x2(svcreate2_u16(zero, svget2_u16(ww1, 1)));
    svmopa_za32_f32_m(0, p32, p32, x1, svreinterpret_f32_u16(svget2_u16(y01, 0)));
    svmopa_za32_f32_m(1, p32, p32, x1, svreinterpret_f32_u16(svget2_u16(y01, 1)));
    svmopa_za32_f32_m(2, p32, p32, x1, svreinterpret_f32_u16(svget2_u16(y23, 0)));
    svmopa_za32_f32_m(3, p32, p32, x1, svreinterpret_f32_u16(svget2_u16(y23, 1)));
  }
}

// Stage B: QKV [M, 896] @ [896, 1152] + qkv_b (in BF16) directly into per-head buffers.
// Returns count of claimed tiles written into `claimed`.
__arm_locally_streaming __arm_new("za")
static int run_qkv_streaming(const U* x_pack, const U* qkv_w, const float* qkv_b,
                             U* q_buf, U* k_base, U* v_base, int c0, int M,
                             std::atomic<int>& cursor, int* claimed) {
  auto p32 = svptrue_b32();
  int n_claimed = 0;
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kQkvOut / 64) break;
    claimed[n_claimed++] = tile;
    const U* w = qkv_w + static_cast<size_t>(tile) * kH * 64;
    const float* b = qkv_b + tile * 64;
    svfloat32_t b0 = svld1_f32(p32, b);
    svfloat32_t b1 = svld1_f32(p32, b + 16);
    svfloat32_t b2 = svld1_f32(p32, b + 32);
    svfloat32_t b3 = svld1_f32(p32, b + 48);

    U* dst_head = nullptr;
    if (tile < kHeads) {
      dst_head = q_buf + static_cast<size_t>(tile) * M * kHeadDim;
    } else if (tile < kHeads + kKvHeads) {
      dst_head = k_base + static_cast<size_t>(tile - kHeads) * kMaxKvLen * kHeadDim +
                 static_cast<size_t>(c0) * kHeadDim;
    } else {
      dst_head = v_base + static_cast<size_t>(tile - kHeads - kKvHeads) * kMaxKvLen * kHeadDim +
                 static_cast<size_t>(c0) * kHeadDim;
    }

    for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
      const int nr = std::min(M - r0, 16);
      fmopa_64_core(x_pack + static_cast<size_t>(blk) * kH * 16, w, kH);
      for (int r = 0; r < nr; ++r) {
        U* dst = dst_head + static_cast<size_t>(r0 + r) * kHeadDim;
#define STORE_QKV(I, BV)                                                                      \
  do {                                                                                        \
    svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), p32, I, r);                        \
    svbfloat16_t m_bf = svcvt_bf16_f32_z(p32, v);                                             \
    svfloat32_t m_f = svreinterpret_f32_u32(svlsl_n_u32_x(p32, svreinterpret_u32(m_bf), 16)); \
    svbfloat16_t out_bf = svcvt_bf16_f32_z(p32, svadd_f32_x(p32, m_f, BV));                   \
    svst1h_u32(p32, dst + (I) * 16, svreinterpret_u32(out_bf));                               \
  } while (0)
        STORE_QKV(0, b0);
        STORE_QKV(1, b1);
        STORE_QKV(2, b2);
        STORE_QKV(3, b3);
#undef STORE_QKV
      }
    }
  }
  return n_claimed;
}

// Stage D: O projection [M, 896] @ [896, 896] + in-place FP32 residual x += widen(bf16(acc)).
__arm_locally_streaming __arm_new("za")
static void run_o_proj_streaming(const U* x_pack, const U* o_w, float* x_f32, int M,
                                 std::atomic<int>& cursor) {
  auto p32 = svptrue_b32();
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kH / 64) break;
    const int col = tile * 64;
    const U* w = o_w + static_cast<size_t>(tile) * kH * 64;
    for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
      const int nr = std::min(M - r0, 16);
      fmopa_64_core(x_pack + static_cast<size_t>(blk) * kH * 16, w, kH);
      for (int r = 0; r < nr; ++r) {
        float* xr = x_f32 + static_cast<size_t>(r0 + r) * kH + col;
#define STORE_RES(I)                                                                          \
  do {                                                                                        \
    svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), p32, I, r);                        \
    svbfloat16_t b = svcvt_bf16_f32_z(p32, v);                                                \
    svfloat32_t bf_f = svreinterpret_f32_u32(svlsl_n_u32_x(p32, svreinterpret_u32(b), 16));   \
    svfloat32_t cur = svld1_f32(p32, xr + (I) * 16);                                          \
    svst1_f32(p32, xr + (I) * 16, svadd_f32_x(p32, cur, bf_f));                               \
  } while (0)
        STORE_RES(0);
        STORE_RES(1);
        STORE_RES(2);
        STORE_RES(3);
#undef STORE_RES
      }
    }
  }
}

// Stage F: Paired gate_up [M, 896] @ [896, 9728] + SiLU_LUT(gate)*up directly packed into
// `a_pack` ([blk][4864][16] BF16) using vertical ZA reads (zero transpose, zero u_buf,
// 16-wide SVE multiply/convert/store, ONE streaming entry per worker).
__arm_locally_streaming __arm_new("za")
static void run_gate_up_streaming(const U* x_pack, const U* gu_w, const U* lut, U* a_pack, int M,
                                  std::atomic<int>& cursor) {
  auto p32 = svptrue_b32();
  alignas(64) U g_col[64 * 16];
  alignas(64) U s_col[16];
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kInter / 64) break;
    const int col = tile * 64;
    const U* wg = gu_w + static_cast<size_t>(tile) * 2 * kH * 64;
    const U* wu = wg + static_cast<size_t>(kH) * 64;
    for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
      const int nr = std::min(M - r0, 16);
      svbool_t p_nr = svwhilelt_b32(0, nr);
      const U* xp = x_pack + static_cast<size_t>(blk) * kH * 16;

      fmopa_64_core(xp, wg, kH);
      for (int c = 0; c < 16; ++c) {
#define READ_G_VER(I)                                                                          \
  do {                                                                                         \
    svfloat32_t v = svread_ver_za32_f32_m(svdup_f32(0.0f), p_nr, I, c);                        \
    svst1h_u32(p32, g_col + ((I) * 16 + c) * 16, svreinterpret_u32(svcvt_bf16_f32_z(p_nr, v))); \
  } while (0)
        READ_G_VER(0);
        READ_G_VER(1);
        READ_G_VER(2);
        READ_G_VER(3);
#undef READ_G_VER
      }

      fmopa_64_core(xp, wu, kH);
      U* a_dst = a_pack + static_cast<size_t>(blk) * kInter * 16 + static_cast<size_t>(col) * 16;
      for (int c = 0; c < 16; ++c) {
#define FUSE_U_VER(I)                                                                          \
  do {                                                                                         \
    const int cc = (I) * 16 + c;                                                               \
    const U* gc = g_col + cc * 16;                                                             \
    for (int r = 0; r < nr; ++r) s_col[r] = lut[gc[r]];                                        \
    svfloat32_t sf = svreinterpret_f32_u32(svlsl_n_u32_x(p_nr, svld1uh_u32(p_nr, s_col), 16)); \
    svfloat32_t uv = svread_ver_za32_f32_m(svdup_f32(0.0f), p_nr, I, c);                       \
    svbfloat16_t ub = svcvt_bf16_f32_z(p_nr, uv);                                              \
    svfloat32_t uf = svreinterpret_f32_u32(svlsl_n_u32_x(p_nr, svreinterpret_u32(ub), 16));    \
    svbfloat16_t ob = svcvt_bf16_f32_z(p_nr, svmul_f32_x(p_nr, sf, uf));                       \
    svst1h_u32(p32, a_dst + cc * 16, svreinterpret_u32(ob));                                   \
  } while (0)
        FUSE_U_VER(0);
        FUSE_U_VER(1);
        FUSE_U_VER(2);
        FUSE_U_VER(3);
#undef FUSE_U_VER
      }
    }
  }
}

// Stage G: Down projection [M, 4864] @ [4864, 896] preserving exact K=2432 BF16 midpoint
// in L1 stack memory, then adding in-place FP32 residual x += widen(bf16(acc2 + widen(half1))).
__arm_locally_streaming __arm_new("za")
static void run_down_streaming(const U* a_pack, const U* d_w, float* x_f32, int M,
                               std::atomic<int>& cursor) {
  auto p32 = svptrue_b32();
  alignas(64) U half1[16 * 64];
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kH / 64) break;
    const int col = tile * 64;
    const U* w0 = d_w + static_cast<size_t>(tile) * kInter * 64;
    const U* w1 = w0 + static_cast<size_t>(kInterHalf) * 64;
    for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
      const int nr = std::min(M - r0, 16);
      const U* a0 = a_pack + static_cast<size_t>(blk) * kInter * 16;
      const U* a1 = a0 + static_cast<size_t>(kInterHalf) * 16;

      // First half K = 0..2431 -> BF16 checkpoint in L1
      fmopa_64_core(a0, w0, kInterHalf);
      for (int r = 0; r < nr; ++r) {
        U* h1 = half1 + r * 64;
#define STORE_H1(I)                                                                     \
  do {                                                                                  \
    svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), p32, I, r);                  \
    svst1h_u32(p32, h1 + (I) * 16, svreinterpret_u32(svcvt_bf16_f32_z(p32, v)));        \
  } while (0)
        STORE_H1(0);
        STORE_H1(1);
        STORE_H1(2);
        STORE_H1(3);
#undef STORE_H1
      }

      // Second half K = 2432..4863 + widen(half1) -> BF16 -> widen -> x += ...
      fmopa_64_core(a1, w1, kInterHalf);
      for (int r = 0; r < nr; ++r) {
        const U* h1 = half1 + r * 64;
        float* xr = x_f32 + static_cast<size_t>(r0 + r) * kH + col;
#define STORE_DOWN(I)                                                                         \
  do {                                                                                        \
    svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), p32, I, r);                        \
    svfloat32_t b1 = svreinterpret_f32_u32(svlsl_n_u32_x(p32, svld1uh_u32(p32, h1 + (I)*16), 16)); \
    svbfloat16_t b = svcvt_bf16_f32_z(p32, svadd_f32_x(p32, v, b1));                          \
    svfloat32_t bf_f = svreinterpret_f32_u32(svlsl_n_u32_x(p32, svreinterpret_u32(b), 16));   \
    svfloat32_t cur = svld1_f32(p32, xr + (I) * 16);                                          \
    svst1_f32(p32, xr + (I) * 16, svadd_f32_x(p32, cur, bf_f));                               \
  } while (0)
        STORE_DOWN(0);
        STORE_DOWN(1);
        STORE_DOWN(2);
        STORE_DOWN(3);
#undef STORE_DOWN
      }
    }
  }
}

// Stage H: Head projection [M, 896] @ [896, 3530] (padded to 3584) + head_b in BF16.
__arm_locally_streaming __arm_new("za")
static void run_head_streaming(const U* x_pack, const U* head_w, const float* head_b,
                               U* head_out, int M, std::atomic<int>& cursor) {
  auto p32 = svptrue_b32();
  for (;;) {
    const int tile = cursor.fetch_add(1, std::memory_order_relaxed);
    if (tile >= kHeadOutPad / 64) break;
    const int col = tile * 64;
    const U* w = head_w + static_cast<size_t>(tile) * kH * 64;
    const float* b = head_b + col;
    svfloat32_t b0 = svld1_f32(p32, b);
    svfloat32_t b1 = svld1_f32(p32, b + 16);
    svfloat32_t b2 = svld1_f32(p32, b + 32);
    svfloat32_t b3 = svld1_f32(p32, b + 48);
    for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
      const int nr = std::min(M - r0, 16);
      fmopa_64_core(x_pack + static_cast<size_t>(blk) * kH * 16, w, kH);
      for (int r = 0; r < nr; ++r) {
        U* dst = head_out + static_cast<size_t>(r0 + r) * kHeadOutPad + col;
#define STORE_HEAD(I, BV)                                                                     \
  do {                                                                                        \
    svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0.0f), p32, I, r);                        \
    svbfloat16_t m_bf = svcvt_bf16_f32_z(p32, v);                                             \
    svfloat32_t m_f = svreinterpret_f32_u32(svlsl_n_u32_x(p32, svreinterpret_u32(m_bf), 16)); \
    svbfloat16_t out_bf = svcvt_bf16_f32_z(p32, svadd_f32_x(p32, m_f, BV));                   \
    svst1h_u32(p32, dst + (I) * 16, svreinterpret_u32(out_bf));                               \
  } while (0)
        STORE_HEAD(0, b0);
        STORE_HEAD(1, b1);
        STORE_HEAD(2, b2);
        STORE_HEAD(3, b3);
#undef STORE_HEAD
      }
    }
  }
}

// Exact NEON-vectorized RMSNorm + pack for all M rows into x_pack ([blk][896][16]),
// running on a single lane to avoid 128-byte cache-line false sharing across workers.
#pragma clang fp contract(off)
static void rms_norm_pack_all(const float* x, const float* w, U* x_pack, int M) {
  float invs[kMaxRows];
  for (int r = 0; r < M; ++r) {
    const float* xr = x + static_cast<size_t>(r) * kH;
    simd_float8 acc = simd_float8(0.0f);
    for (int k = 0; k < kH; k += 8) {
      simd_float8 v;
      std::memcpy(&v, xr + k, sizeof(v));
      acc = acc + v * v;
    }
    const float mean = simd::reduce_add(acc) * (1.0f / static_cast<float>(kH));
    invs[r] = 1.0f / std::sqrt(mean + kRmsEps);
  }
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  for (int r0 = 0, blk = 0; r0 < M; r0 += 16, ++blk) {
    const int nr = std::min(M - r0, 16);
    U* blk_dst = x_pack + static_cast<size_t>(blk) * kH * 16;
    for (int k = 0; k < kH; k += 4) {
      const float32x4_t wk = vld1q_f32(w + k);
      alignas(16) U tmp[16][4];
      for (int r = 0; r < nr; ++r) {
        const float32x4_t xv = vld1q_f32(x + static_cast<size_t>(r0 + r) * kH + k);
        const float32x4_t yv = vmulq_f32(vmulq_f32(xv, vdupq_n_f32(invs[r0 + r])), wk);
        const uint32x4_t u = vreinterpretq_u32_f32(yv);
        const uint32x4_t rn = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
        vst1_u16(tmp[r], vshrn_n_u32(rn, 16));
      }
      for (int r = nr; r < 16; ++r) tmp[r][0] = tmp[r][1] = tmp[r][2] = tmp[r][3] = 0;
      for (int j = 0; j < 4; ++j) {
        U* dst = blk_dst + static_cast<size_t>(k + j) * 16;
        for (int r = 0; r < 16; ++r) dst[r] = tmp[r][j];
      }
    }
  }
}

// Exact per-chunk causal sliding-window SDPA for one (head, chunk) task.
// Writes BF16 output directly into x_pack ([blk][896][16]) at rows [q_off, q_off+cn)
// and channels [h*64, h*64+64).
static void sdpa_head_chunk(const U* q_head, const U* k_kv, const U* v_kv,
                            int h, int q_off, int cn, int cur_cached, U* x_pack) {
  const int L = cur_cached + cn;
  const U scale_bf = narrow_rne(0.125f);
  // Pre-scale Q in BF16 and transpose [cn, 64] -> [64, 4] FP32 for vectorized QK^T.
  alignas(64) float q_col[kHeadDim * 4];
  const U* q_chunk = q_head + static_cast<size_t>(q_off) * kHeadDim;
  for (int d = 0; d < kHeadDim; ++d) {
    q_col[d * 4 + 0] = widen_bf16(bf16_mul(scale_bf, q_chunk[0 * kHeadDim + d]));
    q_col[d * 4 + 1] = (cn > 1) ? widen_bf16(bf16_mul(scale_bf, q_chunk[1 * kHeadDim + d])) : 0.0f;
    q_col[d * 4 + 2] = (cn > 2) ? widen_bf16(bf16_mul(scale_bf, q_chunk[2 * kHeadDim + d])) : 0.0f;
    q_col[d * 4 + 3] = (cn > 3) ? widen_bf16(bf16_mul(scale_bf, q_chunk[3 * kHeadDim + d])) : 0.0f;
  }

  // QK^T: strict sequential d = 0..63 FP32 FMA using NEON lane-broadcast (no scalar->SIMD hops).
  float scores[4][kMaxKvLen];
  if (cn <= 4) {
    int j = 0;
    for (; j + 1 < L; j += 2) {
      const U* kj0 = k_kv + static_cast<size_t>(j) * kHeadDim;
      const U* kj1 = kj0 + kHeadDim;
      float32x4_t s0 = vdupq_n_f32(0.0f);
      float32x4_t s1 = vdupq_n_f32(0.0f);
      for (int d = 0; d < kHeadDim; d += 8) {
        const uint16x8_t raw0 = vld1q_u16(kj0 + d);
        const uint16x8_t raw1 = vld1q_u16(kj1 + d);
        const float32x4_t k0a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw0), 16));
        const float32x4_t k0b = vreinterpretq_f32_u32(vshll_high_n_u16(raw0, 16));
        const float32x4_t k1a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw1), 16));
        const float32x4_t k1b = vreinterpretq_f32_u32(vshll_high_n_u16(raw1, 16));
        const float* qc = q_col + d * 4;
        const float32x4_t q0 = vld1q_f32(qc + 0);
        const float32x4_t q1 = vld1q_f32(qc + 4);
        const float32x4_t q2 = vld1q_f32(qc + 8);
        const float32x4_t q3 = vld1q_f32(qc + 12);
        s0 = vfmaq_laneq_f32(s0, q0, k0a, 0);
        s1 = vfmaq_laneq_f32(s1, q0, k1a, 0);
        s0 = vfmaq_laneq_f32(s0, q1, k0a, 1);
        s1 = vfmaq_laneq_f32(s1, q1, k1a, 1);
        s0 = vfmaq_laneq_f32(s0, q2, k0a, 2);
        s1 = vfmaq_laneq_f32(s1, q2, k1a, 2);
        s0 = vfmaq_laneq_f32(s0, q3, k0a, 3);
        s1 = vfmaq_laneq_f32(s1, q3, k1a, 3);
        const float32x4_t q4 = vld1q_f32(qc + 16);
        const float32x4_t q5 = vld1q_f32(qc + 20);
        const float32x4_t q6 = vld1q_f32(qc + 24);
        const float32x4_t q7 = vld1q_f32(qc + 28);
        s0 = vfmaq_laneq_f32(s0, q4, k0b, 0);
        s1 = vfmaq_laneq_f32(s1, q4, k1b, 0);
        s0 = vfmaq_laneq_f32(s0, q5, k0b, 1);
        s1 = vfmaq_laneq_f32(s1, q5, k1b, 1);
        s0 = vfmaq_laneq_f32(s0, q6, k0b, 2);
        s1 = vfmaq_laneq_f32(s1, q6, k1b, 2);
        s0 = vfmaq_laneq_f32(s0, q7, k0b, 3);
        s1 = vfmaq_laneq_f32(s1, q7, k1b, 3);
      }
      float t0[4], t1[4];
      vst1q_f32(t0, s0);
      vst1q_f32(t1, s1);
      for (int i = 0; i < cn; ++i) {
        const int off0 = i + cur_cached - j;
        scores[i][j] = (off0 >= 0 && off0 <= kVaeWindow)
                           ? widen_bf16(narrow_rne(t0[i]))
                           : -std::numeric_limits<float>::infinity();
        const int off1 = i + cur_cached - (j + 1);
        scores[i][j + 1] = (off1 >= 0 && off1 <= kVaeWindow)
                               ? widen_bf16(narrow_rne(t1[i]))
                               : -std::numeric_limits<float>::infinity();
      }
    }
    for (; j < L; ++j) {
      const U* kj = k_kv + static_cast<size_t>(j) * kHeadDim;
      float32x4_t s0 = vdupq_n_f32(0.0f);
      for (int d = 0; d < kHeadDim; d += 8) {
        const uint16x8_t raw0 = vld1q_u16(kj + d);
        const float32x4_t k0a = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw0), 16));
        const float32x4_t k0b = vreinterpretq_f32_u32(vshll_high_n_u16(raw0, 16));
        const float* qc = q_col + d * 4;
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 0), k0a, 0);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 4), k0a, 1);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 8), k0a, 2);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 12), k0a, 3);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 16), k0b, 0);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 20), k0b, 1);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 24), k0b, 2);
        s0 = vfmaq_laneq_f32(s0, vld1q_f32(qc + 28), k0b, 3);
      }
      float t0[4];
      vst1q_f32(t0, s0);
      for (int i = 0; i < cn; ++i) {
        const int off = i + cur_cached - j;
        scores[i][j] = (off >= 0 && off <= kVaeWindow)
                           ? widen_bf16(narrow_rne(t0[i]))
                           : -std::numeric_limits<float>::infinity();
      }
    }
  }

  // Exact MLX BF16 precise=true softmax: 8-wide exact MLX exp + strict sequential sum.
  alignas(64) U probs[4 * kMaxKvLen];
  for (int i = 0; i < cn; ++i) {
    float mxv = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < L; ++j) {
      const float v = scores[i][j];
      if (std::isnan(v)) {
        mxv = v;
      } else if (!std::isnan(mxv) && v > mxv) {
        mxv = v;
      }
    }
    alignas(32) float ex[kMaxKvLen];
    const simd_float8 vmx = simd_float8(mxv);
    int j = 0;
    for (; j + 8 <= L; j += 8) {
      simd_float8 sv;
      std::memcpy(&sv, scores[i] + j, sizeof(sv));
      const simd_float8 ev = mlx_exp_f32_8(sv - vmx);
      std::memcpy(ex + j, &ev, sizeof(ev));
    }
    for (; j < L; ++j) ex[j] = mlx_exp_f32_scalar(scores[i][j] - mxv);
    float sum = 0.0f;
    for (int t = 0; t < L; ++t) sum += ex[t];
    const float inv = 1.0f / sum;
    U* pr = probs + i * L;
    for (int t = 0; t < L; ++t) pr[t] = narrow_rne(ex[t] * inv);
  }

  // SV: [cn, L] @ [L, 64] -> write directly into x_pack ([blk][896][16]).
  alignas(64) U out_mat[4 * kHeadDim];
  if (L >= 32) {
    // Exact NEON strict sequential t = 0..L-1 FMA + RNE (0 diffs vs MLX/BNNS for L >= 32).
    const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
    const uint32x4_t v1 = vdupq_n_u32(1u);
    for (int i = 0; i < cn; ++i) {
      float32x4_t acc[16];
      for (int k = 0; k < 16; ++k) acc[k] = vdupq_n_f32(0.0f);
      const U* pr = probs + i * L;
      for (int t = 0; t < L; ++t) {
        const float32x4_t vp = vdupq_n_f32(widen_bf16(pr[t]));
        const U* vt = v_kv + static_cast<size_t>(t) * kHeadDim;
        for (int k = 0; k < 16; k += 2) {
          uint16x8_t raw = vld1q_u16(vt + k * 4);
          acc[k] = vfmaq_f32(acc[k], vp, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
          acc[k + 1] =
              vfmaq_f32(acc[k + 1], vp, vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
        }
      }
      U* dst = out_mat + i * kHeadDim;
      for (int k = 0; k < 16; ++k) {
        uint32x4_t u = vreinterpretq_u32_f32(acc[k]);
        uint32x4_t r = vaddq_u32(u, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u, 16), v1)));
        vst1_u16(dst + k * 4, vshrn_n_u32(r, 16));
      }
    }
  } else {
    // Rare first-7-ticks regime (L < 32): exact 1-thread cached BNNS filter.
    thread_local SmallSvBnns sv_bnns;
    if (BNNSFilterApplyTwoInput(sv_bnns.get(cn, L), probs, v_kv, out_mat) != 0) {
      throw std::runtime_error("VaeNative: BNNS small-SV apply failed");
    }
  }

  // Scatter directly into x_pack ([blk][896][16]) at channels [h*64, h*64+64).
  const int ch_base = h * kHeadDim;
  for (int i = 0; i < cn; ++i) {
    const int r = q_off + i;
    const int blk = r >> 4;
    const int lr = r & 15;
    U* dst = x_pack + static_cast<size_t>(blk) * kH * 16 + static_cast<size_t>(ch_base) * 16 + lr;
    const U* src = out_mat + i * kHeadDim;
    for (int d = 0; d < kHeadDim; ++d) {
      dst[static_cast<size_t>(d) * 16] = src[d];
    }
  }
}

struct PackedVaeLayer {
  alignas(64) float input_ln_w[kH];
  alignas(64) float post_ln_w[kH];
  alignas(64) float qkv_b[kQkvOut];
  AlignedBuf qkv_w;      // [18, 896, 64] BF16
  AlignedBuf o_w;        // [14, 896, 64] BF16
  AlignedBuf gate_up_w;  // [76, 2, 896, 64] BF16 (interleaved gate, up per tile)
  AlignedBuf down_w;     // [14, 4864, 64] BF16
};

struct VaeNativeWorkspace {
  alignas(128) float x[kMaxRows * kH];
  alignas(128) U x_pack[kMaxBlocks * kH * 16];
  alignas(128) U q[kHeads * kMaxRows * kHeadDim];
  alignas(128) U a_pack[kMaxBlocks * kInter * 16];
  alignas(128) U head_out[kMaxRows * kHeadOutPad];
  alignas(64) U rope_cos[kMaxRows * 32];
  alignas(64) U rope_sin[kMaxRows * 32];
};

// ============================================================================
// Pure Arm NEON sdot Q4_0 (g=32, fp16 scale) 12-thread fast path (FORNACE_VOICE_VAE_Q4)
// ============================================================================

constexpr int kQ4Group = 32;
constexpr int kQ4GroupBytes = 72;  // 4 x fp16 scales (8B) + 4x4 interleaved nibbles (64B)
constexpr int kMaxB4 = (kMaxRows + 3) / 4;  // 5 four-row blocks (M <= 20)
constexpr int kXStrideG = kMaxRows * 32;    // 640B = 5 x 128B cache lines (zero false sharing)
constexpr int kScStrideG = kMaxRows;        // 256B = 2 x 128B cache lines (for mid_sc, M <= 64)
constexpr int kXscStrideG = kMaxB4 * 32;    // 5 x 128B cache lines (1 per 4-row block, zero false sharing)
constexpr int kMagBinsPad4 = ((kMagBinsLocal + 3) / 4) * 4;  // 1768
constexpr int kMagTiles4 = kMagBinsPad4 / 4;                 // 442

static bool use_vae_q4() {
  static const bool enabled = []() {
    const char* env = std::getenv("FORNACE_VOICE_VAE_Q4");
    if (!env || !*env) return true;
    return std::atoi(env) != 0;
  }();
  return enabled;
}

// 4-row x 32-col Q4_0 matrix packed in 4x4 block-interleaved nibble layout for
// Arm NEON vdotq_laneq_s32 (zero horizontal vpaddq_s32 reductions in inner loop).
// Each (tile b, group g) occupies 72 bytes:
//   [0..7]   : 4 x __fp16 scales (amax / 7.0f) for rows 0..3
//   [8..71]  : 4 x 16B blocks c=0..3; block c byte [r*4 + j] stores:
//              low  nibble = q_signed[r][c*4 + j]      + 8  (in [1..15])
//              high nibble = q_signed[r][16 + c*4 + j] + 8  (in [1..15])
struct Q4Matrix4x4 {
  int N = 0;
  int K = 0;
  int ng = 0;
  AlignedBuf data;

  void pack_from_mx_kn(const mx::array& w_kn, int k, int n, bool interleave_gate_up = false) {
    N = n;
    K = k;
    ng = k / kQ4Group;
    const int n4 = n / 4;
    data = AlignedBuf(static_cast<size_t>(n4) * static_cast<size_t>(ng) * kQ4GroupBytes);

    const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
    const int64_t sk = w_kn.strides(0);
    const int64_t sn = w_kn.strides(1);
    const bool sk_contig = (sk == 1);
    uint8_t* out_base = data.as<uint8_t>();

    const float32x4_t vmin7 = vdupq_n_f32(-7.0f);
    const float32x4_t vmax7 = vdupq_n_f32(7.0f);
    const int32x4_t vbias8 = vdupq_n_s32(8);

    for (int b = 0; b < n4; ++b) {
      int src_row_base = b * 4;
      if (interleave_gate_up) {
        const int pair = b >> 1;
        src_row_base = (b & 1) ? (kInter + pair * 4) : (pair * 4);
      }
      uint8_t* dst_tile =
          out_base + static_cast<size_t>(b) * static_cast<size_t>(ng) * kQ4GroupBytes;

      for (int g = 0; g < ng; ++g) {
        uint8_t* p = dst_tile + static_cast<size_t>(g) * kQ4GroupBytes;
        auto* sc_out = reinterpret_cast<__fp16*>(p);
        uint8_t* q_out = p + 8;

        for (int r = 0; r < 4; ++r) {
          const int row = src_row_base + r;
          float32x4_t vf[8];
          if (sk_contig) {
            const U* rp = base + static_cast<int64_t>(row) * sn + g * 32;
            for (int i = 0; i < 4; ++i) {
              uint16x8_t raw = vld1q_u16(rp + i * 8);
              vf[2 * i + 0] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
              vf[2 * i + 1] = vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16));
            }
          } else {
            alignas(16) float tmp[32];
            for (int i = 0; i < 32; ++i) {
              tmp[i] = widen_bf16(
                  base[static_cast<int64_t>(g * 32 + i) * sk + static_cast<int64_t>(row) * sn]);
            }
            for (int i = 0; i < 8; ++i) vf[i] = vld1q_f32(tmp + i * 4);
          }

          float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(vf[0]), vabsq_f32(vf[1])),
                                     vmaxq_f32(vabsq_f32(vf[2]), vabsq_f32(vf[3])));
          float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(vf[4]), vabsq_f32(vf[5])),
                                     vmaxq_f32(vabsq_f32(vf[6]), vabsq_f32(vf[7])));
          const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
          const __fp16 sc_h = static_cast<__fp16>(amax > 0.0f ? (amax / 7.0f) : 0.0f);
          const float sc = static_cast<float>(sc_h);
          const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
          sc_out[r] = sc_h;

          const float32x4_t vinv = vdupq_n_f32(inv);
          alignas(16) uint8_t qlo[16];
          auto quant4 = [&](float32x4_t v) -> int16x4_t {
            float32x4_t qf = vmaxq_f32(vmin7, vminq_f32(vmax7, vmulq_f32(v, vinv)));
            return vmovn_s32(vaddq_s32(vcvtnq_s32_f32(qf), vbias8));
          };
          uint8x16_t lo_u8 = vreinterpretq_u8_s8(vcombine_s8(
              vmovn_s16(vcombine_s16(quant4(vf[0]), quant4(vf[1]))),
              vmovn_s16(vcombine_s16(quant4(vf[2]), quant4(vf[3])))));
          uint8x16_t hi_u8 = vreinterpretq_u8_s8(vcombine_s8(
              vmovn_s16(vcombine_s16(quant4(vf[4]), quant4(vf[5]))),
              vmovn_s16(vcombine_s16(quant4(vf[6]), quant4(vf[7])))));
          uint8x16_t packed = vorrq_u8(lo_u8, vshlq_n_u8(hi_u8, 4));
          vst1q_u8(qlo, packed);
          // Scatter 4x4 chunks: chunk c (4 bytes) goes to q_out[c*16 + r*4 .. +3].
          std::memcpy(q_out + 0 * 16 + r * 4, qlo + 0, 4);
          std::memcpy(q_out + 1 * 16 + r * 4, qlo + 4, 4);
          std::memcpy(q_out + 2 * 16 + r * 4, qlo + 8, 4);
          std::memcpy(q_out + 3 * 16 + r * 4, qlo + 12, 4);
        }
      }
    }
  }
};

struct PackedVaeLayerQ4 {
  alignas(64) float input_ln_w[kH];
  alignas(64) float post_ln_w[kH];
  alignas(64) float qkv_b[kQkvOut];
  Q4Matrix4x4 qkv_q4;   // [1152, 896]
  Q4Matrix4x4 o_q4;     // [896, 896]
  Q4Matrix4x4 gu_q4;    // [9728, 896] interleaved 4 gate + 4 up rows
  Q4Matrix4x4 down_q4;  // [896, 4864]
};

struct VaeNativeWorkspaceQ4 {
  alignas(128) float x[kMaxRows * kH];
  alignas(128) int8_t xq[(kH / kQ4Group) * kXStrideG];
  alignas(128) float xsc[(kH / kQ4Group) * kXscStrideG];
  alignas(128) float q_f32[kHeads * kMaxRows * kHeadDim];
  alignas(128) int8_t mid_q[(kInter / kQ4Group) * kXStrideG];
  alignas(128) float mid_sc[(kInter / kQ4Group) * kScStrideG];
  alignas(128) U x_final_bf16[kMaxRows * kH];
  alignas(64) float rope_cos[kMaxRows * 32];
  alignas(64) float rope_sin[kMaxRows * 32];
};

static inline void quantize_32_regs(float32x4_t v0, float32x4_t v1, float32x4_t v2,
                                    float32x4_t v3, float32x4_t v4, float32x4_t v5,
                                    float32x4_t v6, float32x4_t v7,
                                    int8_t* __restrict xq_out, float* __restrict xsc_out) {
  float32x4_t m0 = vmaxq_f32(vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1)),
                             vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3)));
  float32x4_t m1 = vmaxq_f32(vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5)),
                             vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7)));
  const float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
  const float sc = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
  *xsc_out = sc;
  const float32x4_t vinv = vdupq_n_f32(inv);
  const float32x4_t vmin_q = vdupq_n_f32(-127.0f);
  const float32x4_t vmax_q = vdupq_n_f32(127.0f);
  auto cvt4 = [&](float32x4_t v) -> int16x4_t {
    float32x4_t q = vmaxq_f32(vmin_q, vminq_f32(vmax_q, vmulq_f32(v, vinv)));
    return vmovn_s32(vcvtnq_s32_f32(q));
  };
  int16x8_t q01 = vcombine_s16(cvt4(v0), cvt4(v1));
  int16x8_t q23 = vcombine_s16(cvt4(v2), cvt4(v3));
  int16x8_t q45 = vcombine_s16(cvt4(v4), cvt4(v5));
  int16x8_t q67 = vcombine_s16(cvt4(v6), cvt4(v7));
  vst1q_s8(xq_out + 0, vcombine_s8(vmovn_s16(q01), vmovn_s16(q23)));
  vst1q_s8(xq_out + 16, vcombine_s8(vmovn_s16(q45), vmovn_s16(q67)));
}

// High-throughput barrier for the 12-thread pure-NEON Q4 path:
// 128B-aligned atomics (Apple Silicon cache line size) and longer spin (~15 us)
// so fast Super cores never drop into kernel futex sleep waiting for Perf cores.
struct FastSpinBarrierQ4 {
  size_t total = 1;
  alignas(128) std::atomic<size_t> arrived{0};
  alignas(128) std::atomic<uint32_t> gen{0};
  alignas(128) std::atomic<uint32_t> sleepers{0};

  void wait() {
    if (total <= 1) return;
    const uint32_t g = gen.load(std::memory_order_relaxed);
    if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == total) {
      arrived.store(0, std::memory_order_relaxed);
      gen.fetch_add(1, std::memory_order_seq_cst);
      if (__builtin_expect(sleepers.load(std::memory_order_seq_cst) != 0, 0)) {
        gen.notify_all();
      }
    } else {
      for (int spin = 0; spin < 8192; ++spin) {
        if (gen.load(std::memory_order_acquire) != g) return;
        __builtin_arm_yield();
      }
      for (int y = 0; y < 8; ++y) {
        if (gen.load(std::memory_order_acquire) != g) return;
        std::this_thread::yield();
      }
      sleepers.fetch_add(1, std::memory_order_seq_cst);
      while (gen.load(std::memory_order_seq_cst) == g) {
        gen.wait(g, std::memory_order_acquire);
      }
      sleepers.fetch_sub(1, std::memory_order_release);
    }
  }
};

static inline void rms_norm_quant_rows_q4(const float* __restrict x, const float* __restrict w,
                                          int8_t* __restrict xq, float* __restrict xsc, int r0,
                                          int r1) {
  for (int r = r0; r < r1; ++r) {
    const float* xr = x + static_cast<size_t>(r) * kH;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < kH; i += 16) {
      float32x4_t v0 = vld1q_f32(xr + i + 0);
      float32x4_t v1 = vld1q_f32(xr + i + 4);
      float32x4_t v2 = vld1q_f32(xr + i + 8);
      float32x4_t v3 = vld1q_f32(xr + i + 12);
      s0 = vfmaq_f32(s0, v0, v0);
      s1 = vfmaq_f32(s1, v1, v1);
      s2 = vfmaq_f32(s2, v2, v2);
      s3 = vfmaq_f32(s3, v3, v3);
    }
    const float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    const float32x4_t vinv =
        vdupq_n_f32(1.0f / std::sqrt(sum * (1.0f / static_cast<float>(kH)) + kRmsEps));
    for (int g = 0; g < kH / kQ4Group; ++g) {
      const float* xg = xr + g * 32;
      const float* wg = w + g * 32;
      float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 0), vinv), vld1q_f32(wg + 0));
      float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 4), vinv), vld1q_f32(wg + 4));
      float32x4_t v2 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 8), vinv), vld1q_f32(wg + 8));
      float32x4_t v3 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 12), vinv), vld1q_f32(wg + 12));
      float32x4_t v4 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 16), vinv), vld1q_f32(wg + 16));
      float32x4_t v5 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 20), vinv), vld1q_f32(wg + 20));
      float32x4_t v6 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 24), vinv), vld1q_f32(wg + 24));
      float32x4_t v7 = vmulq_f32(vmulq_f32(vld1q_f32(xg + 28), vinv), vld1q_f32(wg + 28));
      quantize_32_regs(v0, v1, v2, v3, v4, v5, v6, v7,
                       xq + static_cast<size_t>(g) * kXStrideG + r * 32,
                       xsc + static_cast<size_t>(g) * kXscStrideG + (r >> 2) * 32 + (r & 3));
    }
  }
}

static inline void rms_norm_to_bf16_rows(const float* __restrict x, const float* __restrict w,
                                         U* __restrict dst_bf16, int r0, int r1) {
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  for (int r = r0; r < r1; ++r) {
    const float* xr = x + static_cast<size_t>(r) * kH;
    U* dr = dst_bf16 + static_cast<size_t>(r) * kH;
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int i = 0; i < kH; i += 16) {
      float32x4_t v0 = vld1q_f32(xr + i + 0);
      float32x4_t v1 = vld1q_f32(xr + i + 4);
      float32x4_t v2 = vld1q_f32(xr + i + 8);
      float32x4_t v3 = vld1q_f32(xr + i + 12);
      s0 = vfmaq_f32(s0, v0, v0);
      s1 = vfmaq_f32(s1, v1, v1);
      s2 = vfmaq_f32(s2, v2, v2);
      s3 = vfmaq_f32(s3, v3, v3);
    }
    const float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    const float32x4_t vinv =
        vdupq_n_f32(1.0f / std::sqrt(sum * (1.0f / static_cast<float>(kH)) + kRmsEps));
    for (int i = 0; i < kH; i += 8) {
      float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(xr + i + 0), vinv), vld1q_f32(w + i + 0));
      float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(xr + i + 4), vinv), vld1q_f32(w + i + 4));
      uint32x4_t u0 = vreinterpretq_u32_f32(y0);
      uint32x4_t u1 = vreinterpretq_u32_f32(y1);
      u0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), v1)));
      u1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), v1)));
      vst1q_u16(dr + i, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
    }
  }
}

static inline void compute_rope_cos_sin_f32(float pos, float* coss, float* sins) {
  const auto& inv = rope_inv_freqs();
  for (int i = 0; i < 32; i += 8) {
    simd_float8 iv;
    std::memcpy(&iv, inv.data() + i, sizeof(iv));
    simd_float8 th = simd_float8(pos) * iv;
    simd_float8 cs = mlx_sincos_f32_8<false>(th);
    simd_float8 sn = mlx_sincos_f32_8<true>(th);
    std::memcpy(coss + i, &cs, sizeof(cs));
    std::memcpy(sins + i, &sn, sizeof(sn));
  }
}

static inline void apply_rope_q_scaled_f32(float* __restrict h, const float* __restrict coss,
                                           const float* __restrict sins, float scale) {
  const float32x4_t vs = vdupq_n_f32(scale);
  for (int i = 0; i < 32; i += 4) {
    float32x4_t x0 = vld1q_f32(h + i);
    float32x4_t x1 = vld1q_f32(h + i + 32);
    float32x4_t c = vld1q_f32(coss + i);
    float32x4_t s = vld1q_f32(sins + i);
    float32x4_t y0 = vmulq_f32(vfmsq_f32(vmulq_f32(x0, c), x1, s), vs);
    float32x4_t y1 = vmulq_f32(vfmaq_f32(vmulq_f32(x0, s), x1, c), vs);
    vst1q_f32(h + i, y0);
    vst1q_f32(h + i + 32, y1);
  }
}

static inline void apply_rope_k_to_bf16(const float* __restrict src, const float* __restrict coss,
                                        const float* __restrict sins, U* __restrict dst) {
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  for (int i = 0; i < 32; i += 4) {
    float32x4_t x0 = vld1q_f32(src + i);
    float32x4_t x1 = vld1q_f32(src + i + 32);
    float32x4_t c = vld1q_f32(coss + i);
    float32x4_t s = vld1q_f32(sins + i);
    float32x4_t y0 = vfmsq_f32(vmulq_f32(x0, c), x1, s);
    float32x4_t y1 = vfmaq_f32(vmulq_f32(x0, s), x1, c);
    uint32x4_t u0 = vreinterpretq_u32_f32(y0);
    uint32x4_t u1 = vreinterpretq_u32_f32(y1);
    u0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), v1)));
    u1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), v1)));
    vst1_u16(dst + i, vshrn_n_u32(u0, 16));
    vst1_u16(dst + i + 32, vshrn_n_u32(u1, 16));
  }
}

static inline void narrow_32_f32_to_bf16(const float* __restrict src, U* __restrict dst) {
  const uint32x4_t v7fff = vdupq_n_u32(0x7fffu);
  const uint32x4_t v1 = vdupq_n_u32(1u);
  for (int i = 0; i < 32; i += 8) {
    uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i + 0));
    uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
    u0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), v1)));
    u1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), v1)));
    vst1q_u16(dst + i, vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
  }
}

static inline float32x4_t fast_rcp_f32_4(float32x4_t x) {
  float32x4_t r = vrecpeq_f32(x);
  r = vmulq_f32(r, vrecpsq_f32(x, r));
  r = vmulq_f32(r, vrecpsq_f32(x, r));
  return r;
}

static inline float32x4_t fast_exp_f32_4(float32x4_t x_init) {
  float32x4_t xc = vmaxq_f32(vdupq_n_f32(-88.0f), vminq_f32(vdupq_n_f32(88.0f), x_init));
  float32x4_t x = vmulq_f32(xc, vdupq_n_f32(1.44269504089f));
  float32x4_t ipart = vrndnq_f32(x);
  float32x4_t fpart = vsubq_f32(x, ipart);
  float32x4_t p = vdupq_n_f32(1.535336188319500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.339887440266574e-3f), p, fpart);
  p = vfmaq_f32(vdupq_n_f32(9.618437357674640e-3f), p, fpart);
  p = vfmaq_f32(vdupq_n_f32(5.550332471162809e-2f), p, fpart);
  p = vfmaq_f32(vdupq_n_f32(2.402264791363012e-1f), p, fpart);
  p = vfmaq_f32(vdupq_n_f32(6.931472028550421e-1f), p, fpart);
  p = vfmaq_f32(vdupq_n_f32(1.000000000000000f), p, fpart);
  int32x4_t epart = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(ipart), vdupq_n_s32(127)), 23);
  return vmulq_f32(vreinterpretq_f32_s32(epart), p);
}

// Single-pass multi-M Q4_0 x Q8_0 Arm NEON vdotq_laneq_s32 microkernel:
// Loads and unpacks each 4-row x 32-col Q4 weight block ONCE from DRAM,
// then computes dot products against ALL M rows in 4-row register groups
// (1.74 TMAC/s on 12-core M5 Max, zero horizontal vpaddq_s32 overhead).
template <int kScGroupStride, int kScB4Stride>
static inline void gemm_q4_tile4_M(const uint8_t* __restrict p, int ng,
                                   const int8_t* __restrict xq,
                                   const float* __restrict xsc, int M,
                                   const float* __restrict bias4,
                                   float32x4_t* __restrict acc) {
  const float32x4_t init = bias4 ? vld1q_f32(bias4) : vdupq_n_f32(0.0f);
  for (int m = 0; m < M; ++m) acc[m] = init;

  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  const int8x16_t bias8 = vdupq_n_s8(8);

  for (int g = 0; g < ng; ++g) {
    __builtin_prefetch(p + 4 * kQ4GroupBytes, 0, 0);

    const float32x4_t wsc = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(p)));
    const uint8_t* qp = p + 8;
    const uint8x16_t r0u = vld1q_u8(qp + 0);
    const uint8x16_t r1u = vld1q_u8(qp + 16);
    const uint8x16_t r2u = vld1q_u8(qp + 32);
    const uint8x16_t r3u = vld1q_u8(qp + 48);
    const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0u, mask0f)), bias8);
    const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1u, mask0f)), bias8);
    const int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2u, mask0f)), bias8);
    const int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3u, mask0f)), bias8);
    const int8x16_t w4 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0u, 4)), bias8);
    const int8x16_t w5 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1u, 4)), bias8);
    const int8x16_t w6 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2u, 4)), bias8);
    const int8x16_t w7 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3u, 4)), bias8);
    p += kQ4GroupBytes;

    const int8_t* xq_g = xq + static_cast<size_t>(g) * kXStrideG;
    const float* xsc_g = xsc + static_cast<size_t>(g) * kScGroupStride;

    int m = 0;
    for (; m + 4 <= M; m += 4) {
      const int8_t* xm = xq_g + m * 32;
      int8x16_t xa = vld1q_s8(xm + 0);
      int8x16_t xb = vld1q_s8(xm + 32);
      int8x16_t xc = vld1q_s8(xm + 64);
      int8x16_t xd = vld1q_s8(xm + 96);

      int32x4_t s0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, xa, 0);
      int32x4_t s1 = vdotq_laneq_s32(vdupq_n_s32(0), w0, xb, 0);
      int32x4_t s2 = vdotq_laneq_s32(vdupq_n_s32(0), w0, xc, 0);
      int32x4_t s3 = vdotq_laneq_s32(vdupq_n_s32(0), w0, xd, 0);
      s0 = vdotq_laneq_s32(s0, w1, xa, 1);
      s1 = vdotq_laneq_s32(s1, w1, xb, 1);
      s2 = vdotq_laneq_s32(s2, w1, xc, 1);
      s3 = vdotq_laneq_s32(s3, w1, xd, 1);
      s0 = vdotq_laneq_s32(s0, w2, xa, 2);
      s1 = vdotq_laneq_s32(s1, w2, xb, 2);
      s2 = vdotq_laneq_s32(s2, w2, xc, 2);
      s3 = vdotq_laneq_s32(s3, w2, xd, 2);
      s0 = vdotq_laneq_s32(s0, w3, xa, 3);
      s1 = vdotq_laneq_s32(s1, w3, xb, 3);
      s2 = vdotq_laneq_s32(s2, w3, xc, 3);
      s3 = vdotq_laneq_s32(s3, w3, xd, 3);

      xa = vld1q_s8(xm + 16);
      xb = vld1q_s8(xm + 48);
      xc = vld1q_s8(xm + 80);
      xd = vld1q_s8(xm + 112);

      s0 = vdotq_laneq_s32(s0, w4, xa, 0);
      s1 = vdotq_laneq_s32(s1, w4, xb, 0);
      s2 = vdotq_laneq_s32(s2, w4, xc, 0);
      s3 = vdotq_laneq_s32(s3, w4, xd, 0);
      s0 = vdotq_laneq_s32(s0, w5, xa, 1);
      s1 = vdotq_laneq_s32(s1, w5, xb, 1);
      s2 = vdotq_laneq_s32(s2, w5, xc, 1);
      s3 = vdotq_laneq_s32(s3, w5, xd, 1);
      s0 = vdotq_laneq_s32(s0, w6, xa, 2);
      s1 = vdotq_laneq_s32(s1, w6, xb, 2);
      s2 = vdotq_laneq_s32(s2, w6, xc, 2);
      s3 = vdotq_laneq_s32(s3, w6, xd, 2);
      s0 = vdotq_laneq_s32(s0, w7, xa, 3);
      s1 = vdotq_laneq_s32(s1, w7, xb, 3);
      s2 = vdotq_laneq_s32(s2, w7, xc, 3);
      s3 = vdotq_laneq_s32(s3, w7, xd, 3);

      const float32x4_t xsc4 = vld1q_f32(xsc_g + (m >> 2) * kScB4Stride);
      acc[m + 0] = vfmaq_f32(acc[m + 0], vcvtq_f32_s32(s0), vmulq_laneq_f32(wsc, xsc4, 0));
      acc[m + 1] = vfmaq_f32(acc[m + 1], vcvtq_f32_s32(s1), vmulq_laneq_f32(wsc, xsc4, 1));
      acc[m + 2] = vfmaq_f32(acc[m + 2], vcvtq_f32_s32(s2), vmulq_laneq_f32(wsc, xsc4, 2));
      acc[m + 3] = vfmaq_f32(acc[m + 3], vcvtq_f32_s32(s3), vmulq_laneq_f32(wsc, xsc4, 3));
    }
    for (; m < M; ++m) {
      const int8_t* xm = xq_g + m * 32;
      const int8x16_t xa = vld1q_s8(xm);
      const int8x16_t xb = vld1q_s8(xm + 16);
      int32x4_t s0 = vdotq_laneq_s32(vdupq_n_s32(0), w0, xa, 0);
      int32x4_t s1 = vdotq_laneq_s32(vdupq_n_s32(0), w4, xb, 0);
      s0 = vdotq_laneq_s32(s0, w1, xa, 1);
      s1 = vdotq_laneq_s32(s1, w5, xb, 1);
      s0 = vdotq_laneq_s32(s0, w2, xa, 2);
      s1 = vdotq_laneq_s32(s1, w6, xb, 2);
      s0 = vdotq_laneq_s32(s0, w3, xa, 3);
      s1 = vdotq_laneq_s32(s1, w7, xb, 3);
      const float sc_m = xsc_g[(m >> 2) * kScB4Stride + (m & 3)];
      acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(vaddq_s32(s0, s1)), vmulq_n_f32(wsc, sc_m));
    }
  }
}

// Causal sliding-window SDPA for one head & one chunk in pure FP32 NEON,
// fused directly with per-32 Q8 activation quantization into xq/xsc (zero
// intermediate attn_f32 buffer and zero false sharing across heads).
static inline void sdpa_head_chunk_q4(const float* __restrict q_head, const U* __restrict k_ptr,
                                      const U* __restrict v_ptr, int h, int q_off, int cn,
                                      int cur_cached, int8_t* __restrict xq,
                                      float* __restrict xsc) {
  const int L = cur_cached + cn;
  alignas(64) float q_col[kHeadDim * 4]{};
  for (int i = 0; i < cn; ++i) {
    const float* qi = q_head + static_cast<size_t>(q_off + i) * kHeadDim;
    for (int d = 0; d < kHeadDim; ++d) q_col[d * 4 + i] = qi[d];
  }

  alignas(64) float scores[4][kMaxKvLen];
  int j = 0;
  for (; j + 1 < L; j += 2) {
    const U* k0 = k_ptr + static_cast<size_t>(j) * kHeadDim;
    const U* k1 = k0 + kHeadDim;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < kHeadDim; d += 4) {
      float32x4_t kv0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(k0 + d), 16));
      float32x4_t kv1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(k1 + d), 16));
      float32x4_t qc0 = vld1q_f32(q_col + (d + 0) * 4);
      float32x4_t qc1 = vld1q_f32(q_col + (d + 1) * 4);
      float32x4_t qc2 = vld1q_f32(q_col + (d + 2) * 4);
      float32x4_t qc3 = vld1q_f32(q_col + (d + 3) * 4);
      a0 = vfmaq_laneq_f32(a0, qc0, kv0, 0);
      a1 = vfmaq_laneq_f32(a1, qc0, kv1, 0);
      a0 = vfmaq_laneq_f32(a0, qc1, kv0, 1);
      a1 = vfmaq_laneq_f32(a1, qc1, kv1, 1);
      a0 = vfmaq_laneq_f32(a0, qc2, kv0, 2);
      a1 = vfmaq_laneq_f32(a1, qc2, kv1, 2);
      a0 = vfmaq_laneq_f32(a0, qc3, kv0, 3);
      a1 = vfmaq_laneq_f32(a1, qc3, kv1, 3);
    }
    alignas(16) float s0[4], s1[4];
    vst1q_f32(s0, a0);
    vst1q_f32(s1, a1);
    for (int i = 0; i < cn; ++i) {
      const int off0 = i + cur_cached - j;
      const int off1 = off0 - 1;
      scores[i][j] =
          (off0 >= 0 && off0 <= kVaeWindow) ? s0[i] : -std::numeric_limits<float>::infinity();
      scores[i][j + 1] =
          (off1 >= 0 && off1 <= kVaeWindow) ? s1[i] : -std::numeric_limits<float>::infinity();
    }
  }
  if (j < L) {
    const U* k0 = k_ptr + static_cast<size_t>(j) * kHeadDim;
    float32x4_t a0 = vdupq_n_f32(0.0f);
    for (int d = 0; d < kHeadDim; d += 4) {
      float32x4_t kv0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(k0 + d), 16));
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(q_col + (d + 0) * 4), kv0, 0);
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(q_col + (d + 1) * 4), kv0, 1);
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(q_col + (d + 2) * 4), kv0, 2);
      a0 = vfmaq_laneq_f32(a0, vld1q_f32(q_col + (d + 3) * 4), kv0, 3);
    }
    alignas(16) float s0[4];
    vst1q_f32(s0, a0);
    for (int i = 0; i < cn; ++i) {
      const int off0 = i + cur_cached - j;
      scores[i][j] =
          (off0 >= 0 && off0 <= kVaeWindow) ? s0[i] : -std::numeric_limits<float>::infinity();
    }
  }

  // Exact FP32 softmax + SV in pure NEON -> direct register-to-Q8 quantization!
  const int g0 = 2 * h;
  const int g1 = 2 * h + 1;
  for (int i = 0; i < cn; ++i) {
    float mx_v = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < L; ++t) mx_v = std::max(mx_v, scores[i][t]);
    alignas(32) float ex[kMaxKvLen];
    float sum = 0.0f;
    int t = 0;
    for (; t + 8 <= L; t += 8) {
      simd_float8 v;
      std::memcpy(&v, scores[i] + t, sizeof(v));
      simd_float8 e = mlx_exp_f32_8(v - simd_float8(mx_v));
      std::memcpy(ex + t, &e, sizeof(e));
      sum += simd::reduce_add(e);
    }
    for (; t < L; ++t) {
      float e = mlx_exp_f32_scalar(scores[i][t] - mx_v);
      ex[t] = e;
      sum += e;
    }
    const float inv_sum = 1.0f / sum;

    float32x4_t acc[16];
    for (int k = 0; k < 16; ++k) acc[k] = vdupq_n_f32(0.0f);
    for (int tt = 0; tt < L; ++tt) {
      const float pval = ex[tt] * inv_sum;
      if (pval == 0.0f) continue;
      const float32x4_t vp = vdupq_n_f32(pval);
      const U* vt = v_ptr + static_cast<size_t>(tt) * kHeadDim;
      for (int k = 0; k < 16; k += 2) {
        uint16x8_t raw = vld1q_u16(vt + k * 4);
        acc[k + 0] =
            vfmaq_f32(acc[k + 0], vp, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
        acc[k + 1] =
            vfmaq_f32(acc[k + 1], vp, vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
      }
    }
    const int r = q_off + i;
    quantize_32_regs(acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                     xq + static_cast<size_t>(g0) * kXStrideG + r * 32,
                     xsc + static_cast<size_t>(g0) * kXscStrideG + (r >> 2) * 32 + (r & 3));
    quantize_32_regs(acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                     xq + static_cast<size_t>(g1) * kXStrideG + r * 32,
                     xsc + static_cast<size_t>(g1) * kXscStrideG + (r >> 2) * 32 + (r & 3));
  }
}

// Pure NEON BF16 4-row matmul for head_proj (zero SME streaming mode).
static inline void bf16_gemm_tile4_M(const U* __restrict w_rows, const U* __restrict x_bf16,
                                     int M, const float* __restrict bias4,
                                     float32x4_t* __restrict out) {
  const bfloat16_t* w0p = reinterpret_cast<const bfloat16_t*>(w_rows + 0 * kH);
  const bfloat16_t* w1p = reinterpret_cast<const bfloat16_t*>(w_rows + 1 * kH);
  const bfloat16_t* w2p = reinterpret_cast<const bfloat16_t*>(w_rows + 2 * kH);
  const bfloat16_t* w3p = reinterpret_cast<const bfloat16_t*>(w_rows + 3 * kH);
  const float32x4_t vb = vld1q_f32(bias4);
  int m = 0;
  for (; m + 4 <= M; m += 4) {
    const bfloat16_t* x0p = reinterpret_cast<const bfloat16_t*>(x_bf16 + (m + 0) * kH);
    const bfloat16_t* x1p = reinterpret_cast<const bfloat16_t*>(x_bf16 + (m + 1) * kH);
    const bfloat16_t* x2p = reinterpret_cast<const bfloat16_t*>(x_bf16 + (m + 2) * kH);
    const bfloat16_t* x3p = reinterpret_cast<const bfloat16_t*>(x_bf16 + (m + 3) * kH);
    float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0), a02 = vdupq_n_f32(0),
                a03 = vdupq_n_f32(0);
    float32x4_t a10 = vdupq_n_f32(0), a11 = vdupq_n_f32(0), a12 = vdupq_n_f32(0),
                a13 = vdupq_n_f32(0);
    float32x4_t a20 = vdupq_n_f32(0), a21 = vdupq_n_f32(0), a22 = vdupq_n_f32(0),
                a23 = vdupq_n_f32(0);
    float32x4_t a30 = vdupq_n_f32(0), a31 = vdupq_n_f32(0), a32 = vdupq_n_f32(0),
                a33 = vdupq_n_f32(0);
    for (int k = 0; k < kH; k += 8) {
      bfloat16x8_t w0 = vld1q_bf16(w0p + k);
      bfloat16x8_t w1 = vld1q_bf16(w1p + k);
      bfloat16x8_t w2 = vld1q_bf16(w2p + k);
      bfloat16x8_t w3 = vld1q_bf16(w3p + k);
      bfloat16x8_t x0 = vld1q_bf16(x0p + k);
      bfloat16x8_t x1 = vld1q_bf16(x1p + k);
      bfloat16x8_t x2 = vld1q_bf16(x2p + k);
      bfloat16x8_t x3 = vld1q_bf16(x3p + k);
      a00 = vbfdotq_f32(a00, w0, x0);
      a01 = vbfdotq_f32(a01, w1, x0);
      a02 = vbfdotq_f32(a02, w2, x0);
      a03 = vbfdotq_f32(a03, w3, x0);
      a10 = vbfdotq_f32(a10, w0, x1);
      a11 = vbfdotq_f32(a11, w1, x1);
      a12 = vbfdotq_f32(a12, w2, x1);
      a13 = vbfdotq_f32(a13, w3, x1);
      a20 = vbfdotq_f32(a20, w0, x2);
      a21 = vbfdotq_f32(a21, w1, x2);
      a22 = vbfdotq_f32(a22, w2, x2);
      a23 = vbfdotq_f32(a23, w3, x2);
      a30 = vbfdotq_f32(a30, w0, x3);
      a31 = vbfdotq_f32(a31, w1, x3);
      a32 = vbfdotq_f32(a32, w2, x3);
      a33 = vbfdotq_f32(a33, w3, x3);
    }
    out[m + 0] = vaddq_f32(vpaddq_f32(vpaddq_f32(a00, a01), vpaddq_f32(a02, a03)), vb);
    out[m + 1] = vaddq_f32(vpaddq_f32(vpaddq_f32(a10, a11), vpaddq_f32(a12, a13)), vb);
    out[m + 2] = vaddq_f32(vpaddq_f32(vpaddq_f32(a20, a21), vpaddq_f32(a22, a23)), vb);
    out[m + 3] = vaddq_f32(vpaddq_f32(vpaddq_f32(a30, a31), vpaddq_f32(a32, a33)), vb);
  }
  for (; m < M; ++m) {
    const bfloat16_t* x0p = reinterpret_cast<const bfloat16_t*>(x_bf16 + m * kH);
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    for (int k = 0; k < kH; k += 8) {
      bfloat16x8_t x0 = vld1q_bf16(x0p + k);
      a0 = vbfdotq_f32(a0, vld1q_bf16(w0p + k), x0);
      a1 = vbfdotq_f32(a1, vld1q_bf16(w1p + k), x0);
      a2 = vbfdotq_f32(a2, vld1q_bf16(w2p + k), x0);
      a3 = vbfdotq_f32(a3, vld1q_bf16(w3p + k), x0);
    }
    out[m] = vaddq_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3)), vb);
  }
}

static void pack_head_bf16_interleaved(const mx::array& w, U* dst) {
  const U* src = reinterpret_cast<const U*>(w.data<mx::bfloat16_t>());
  const int64_t sk = w.strides(0);
  const int64_t sn = w.strides(1);
  const bool sk_contig = (sk == 1);
  for (int t = 0; t < kMagTiles4; ++t) {
    U* mag_tile = dst + static_cast<size_t>(t * 2 + 0) * 4 * kH;
    U* phs_tile = dst + static_cast<size_t>(t * 2 + 1) * 4 * kH;
    for (int r = 0; r < 4; ++r) {
      const int f = t * 4 + r;
      U* md = mag_tile + r * kH;
      U* pd = phs_tile + r * kH;
      if (f < kMagBinsLocal) {
        const int col_m = f;
        const int col_p = kMagBinsLocal + f;
        if (sk_contig) {
          std::memcpy(md, src + static_cast<int64_t>(col_m) * sn, kH * sizeof(U));
          std::memcpy(pd, src + static_cast<int64_t>(col_p) * sn, kH * sizeof(U));
        } else {
          for (int k = 0; k < kH; ++k) {
            md[k] = src[static_cast<int64_t>(k) * sk + static_cast<int64_t>(col_m) * sn];
            pd[k] = src[static_cast<int64_t>(k) * sk + static_cast<int64_t>(col_p) * sn];
          }
        }
      } else {
        std::memset(md, 0, kH * sizeof(U));
        std::memset(pd, 0, kH * sizeof(U));
      }
    }
  }
}

}  // namespace

struct VaeNativeKvState {
  struct LayerKv {
    int count = 0;
    alignas(64) U k[kKvHeads * kMaxKvLen * kHeadDim];
    alignas(64) U v[kKvHeads * kMaxKvLen * kHeadDim];
  };
  std::array<LayerKv, kLayers> layers{};
  bool active = false;

  void reset() {
    for (auto& l : layers) l.count = 0;
    active = false;
  }
};


static bool use_vae_smopa() {
  static const bool enabled = [] {
    const char* env = std::getenv("FORNACE_VOICE_VAE_SMOPA");
    if (!env) return true;
    return env[0] != '0';
  }();
  return enabled;
}

static void pack_sme_int8_padded_head(const mx::array& w_kn, sme_bf16::SmeInt8Matrix& dst) {
  constexpr int N = kHeadOutPad;
  constexpr int K = kH;
  constexpr int n16 = N / 16;
  constexpr int k4 = K / 4;
  constexpr size_t tile_bytes = static_cast<size_t>(k4) * 64;
  dst.N = N;
  dst.K = K;
  dst.data.alloc(static_cast<size_t>(n16) * tile_bytes);
  std::memset(dst.data.ptr, 0, static_cast<size_t>(n16) * tile_bytes);
  dst.scales.assign(static_cast<size_t>(N), 0.0f);
  const U* base = reinterpret_cast<const U*>(w_kn.data<mx::bfloat16_t>());
  const int64_t sk = w_kn.strides(0);
  const int64_t sn = w_kn.strides(1);
  auto* out = reinterpret_cast<int8_t*>(dst.data.ptr);
  float tmp[K];
  for (int t = 0; t < n16; ++t) {
    int8_t* td = out + static_cast<size_t>(t) * tile_bytes;
    for (int r = 0; r < 16; ++r) {
      const int row = t * 16 + r;
      if (row >= kHeadOut) continue;
      float amax = 0.0f;
      for (int i = 0; i < K; ++i) {
        const float v = widen_bf16(base[static_cast<int64_t>(i) * sk + static_cast<int64_t>(row) * sn]);
        tmp[i] = v;
        amax = std::max(amax, std::abs(v));
      }
      const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
      dst.scales[row] = sc;
      for (int k4i = 0; k4i < k4; ++k4i) {
        int8_t* d = td + static_cast<size_t>(k4i) * 64 + r * 4;
        d[0] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 0] * inv)), -127, 127));
        d[1] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 1] * inv)), -127, 127));
        d[2] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 2] * inv)), -127, 127));
        d[3] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[k4i * 4 + 3] * inv)), -127, 127));
      }
    }
  }
}

struct PackedVaeLayerSmopa {
  alignas(64) float input_ln_w[kH]{};
  alignas(64) float post_ln_w[kH]{};
  alignas(64) float qkv_b[kQkvOut]{};
  sme_bf16::SmeInt8Matrix qkv_sme;
  sme_bf16::SmeInt8Matrix o_sme;
  sme_bf16::SmeInt8Matrix gu_sme;
  sme_bf16::SmeInt8Matrix down_sme;
};

struct VaeNativeWorkspaceSmopa {
  alignas(128) float x[kMaxRows * kH];
  alignas(128) float qkv[kMaxRows * kQkvOut];
  alignas(128) float attn[kMaxRows * kH];
  alignas(128) float mid_f32[kMaxRows * kInter];
  alignas(128) float head_out[kMaxRows * kHeadOutPad];
  alignas(128) int8_t x_sme[kMaxBlocks * (kH / 4) * 64];
  alignas(128) int8_t mid_sme[kMaxBlocks * (kInter / 4) * 64];
  alignas(64) float x_sc[kMaxRows];
  alignas(64) float mid_sc[kMaxRows];
  alignas(64) float rope_cos[kMaxRows * 32];
  alignas(64) float rope_sin[kMaxRows * 32];
};

static inline void rms_norm_row_f32(const float* __restrict x, const float* __restrict w,
                                    float* __restrict out) {
  float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
  for (int i = 0; i < kH; i += 16) {
    const float32x4_t v0 = vld1q_f32(x + i);
    const float32x4_t v1 = vld1q_f32(x + i + 4);
    const float32x4_t v2 = vld1q_f32(x + i + 8);
    const float32x4_t v3 = vld1q_f32(x + i + 12);
    s0 = vfmaq_f32(s0, v0, v0);
    s1 = vfmaq_f32(s1, v1, v1);
    s2 = vfmaq_f32(s2, v2, v2);
    s3 = vfmaq_f32(s3, v3, v3);
  }
  const float ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
  const float32x4_t vinv = vdupq_n_f32(1.0f / std::sqrt(ss * (1.0f / static_cast<float>(kH)) + kRmsEps));
  for (int i = 0; i < kH; i += 16) {
    vst1q_f32(out + i,      vmulq_f32(vmulq_f32(vld1q_f32(x + i),      vinv), vld1q_f32(w + i)));
    vst1q_f32(out + i + 4,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4),  vinv), vld1q_f32(w + i + 4)));
    vst1q_f32(out + i + 8,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8),  vinv), vld1q_f32(w + i + 8)));
    vst1q_f32(out + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv), vld1q_f32(w + i + 12)));
  }
}

static inline void sdpa_head_chunk_smopa(const float* __restrict qkv, const U* __restrict k_ptr,
                                         const U* __restrict v_ptr, const float* __restrict rope_cos,
                                         const float* __restrict rope_sin, int h, int q_off, int cn,
                                         int cur_cached, float* __restrict attn_out) {
  alignas(64) float q_rot[4][kHeadDim];
  for (int i = 0; i < cn; ++i) {
    const int r = q_off + i;
    const float* qs = qkv + static_cast<size_t>(r) * kQkvOut + h * kHeadDim;
    const float* cs = rope_cos + static_cast<size_t>(r) * 32;
    const float* sn = rope_sin + static_cast<size_t>(r) * 32;
    for (int d = 0; d < 32; ++d) {
      const float x0 = qs[d];
      const float x1 = qs[d + 32];
      q_rot[i][d]      = (x0 * cs[d] - x1 * sn[d]) * 0.125f;
      q_rot[i][d + 32] = (x1 * cs[d] + x0 * sn[d]) * 0.125f;
    }
  }

  for (int i = 0; i < cn; ++i) {
    const int j_hi = cur_cached + i;
    const int j_lo = std::max(0, j_hi - kVaeWindow);
    const int wlen = j_hi - j_lo + 1;
    alignas(32) float sc[kVaeWindow + 2];
    float mx_v = -std::numeric_limits<float>::infinity();
    const float* qr = q_rot[i];
    for (int jj = 0; jj < wlen; ++jj) {
      const U* kp = k_ptr + static_cast<size_t>(j_lo + jj) * kHeadDim;
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
      for (int d = 0; d < kHeadDim; d += 8) {
        uint16x8_t raw = vld1q_u16(kp + d);
        a0 = vfmaq_f32(a0, vld1q_f32(qr + d),
                       vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
        a1 = vfmaq_f32(a1, vld1q_f32(qr + d + 4),
                       vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
      }
      const float dot = vaddvq_f32(vaddq_f32(a0, a1));
      sc[jj] = dot;
      if (dot > mx_v) mx_v = dot;
    }
    alignas(32) float ex[kVaeWindow + 2];
    float sum = 0.0f;
    for (int jj = 0; jj < wlen; ++jj) {
      const float e = mlx_exp_f32_scalar(sc[jj] - mx_v);
      ex[jj] = e;
      sum += e;
    }
    const float inv_sum = 1.0f / sum;
    float32x4_t acc[16];
    for (int k = 0; k < 16; ++k) acc[k] = vdupq_n_f32(0.0f);
    for (int jj = 0; jj < wlen; ++jj) {
      const float32x4_t vp = vdupq_n_f32(ex[jj] * inv_sum);
      const U* vp_row = v_ptr + static_cast<size_t>(j_lo + jj) * kHeadDim;
      for (int k = 0; k < 16; k += 2) {
        uint16x8_t raw = vld1q_u16(vp_row + k * 4);
        acc[k + 0] = vfmaq_f32(acc[k + 0], vp,
                               vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
        acc[k + 1] = vfmaq_f32(acc[k + 1], vp,
                               vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
      }
    }
    float* dst = attn_out + static_cast<size_t>(q_off + i) * kH + h * kHeadDim;
    for (int k = 0; k < 16; ++k) vst1q_f32(dst + k * 4, acc[k]);
  }
}

struct VaeNativeDecoderCache {
  struct RawLayer {
    mx::array input_ln_w = mx::array(0.0f);
    mx::array post_ln_w = mx::array(0.0f);
    mx::array qkv_w = mx::array(0.0f);
    mx::array qkv_b = mx::array(0.0f);
    mx::array o_w = mx::array(0.0f);
    mx::array gate_up_w = mx::array(0.0f);
    mx::array down_w = mx::array(0.0f);
  };

  std::vector<RawLayer> raw_layers;
  mx::array raw_norm_w = mx::array(0.0f);
  mx::array raw_head_w = mx::array(0.0f);
  mx::array raw_head_b = mx::array(0.0f);

  std::once_flag once;
  bool q4_mode = false;
  bool smopa_mode = false;
  std::array<PackedVaeLayer, kLayers> layers;
  std::array<PackedVaeLayerQ4, kLayers> layers_q4;
  std::array<PackedVaeLayerSmopa, kLayers> layers_smopa;
  sme_bf16::SmeInt8Matrix head_sme;
  alignas(64) float norm_w[kH]{};
  alignas(64) float head_b[kHeadOutPad]{};
  alignas(64) float head_b_mag[kMagBinsPad4]{};
  alignas(64) float head_b_phase[kMagBinsPad4]{};
  AlignedBuf head_w;       // SME2 path: [56, 896, 64] BF16
  AlignedBuf head_w_bf16;  // Q4 path:   [442, 2, 4, 896] BF16 (interleaved mag/phase)
  const U* silu_lut = nullptr;

  std::mutex exec_mutex;
  std::unique_ptr<VaeNativeWorkspace> ws;
  std::unique_ptr<VaeNativeWorkspaceQ4> ws_q4;
  std::unique_ptr<VaeNativeWorkspaceSmopa> ws_smopa;

  void ensure_prepared() {
    std::call_once(once, [this] {
      // Materialize all raw weight arrays once on the caller thread before reading .data().
      std::vector<mx::array> to_eval;
      to_eval.reserve(kLayers * 7 + 3);
      for (auto& rl : raw_layers) {
        to_eval.push_back(rl.input_ln_w);
        to_eval.push_back(rl.post_ln_w);
        to_eval.push_back(rl.qkv_w);
        to_eval.push_back(rl.qkv_b);
        to_eval.push_back(rl.o_w);
        to_eval.push_back(rl.gate_up_w);
        to_eval.push_back(rl.down_w);
      }
      to_eval.push_back(raw_norm_w);
      to_eval.push_back(raw_head_w);
      to_eval.push_back(raw_head_b);
      mx::eval(to_eval);
      (void)rope_inv_freqs();

      if (smopa_mode) {
        ws_smopa = std::make_unique<VaeNativeWorkspaceSmopa>();
        for (int li = 0; li < kLayers; ++li) {
          const auto& rl = raw_layers[li];
          auto& pl = layers_smopa[li];
          widen_vec_bf16(rl.input_ln_w, pl.input_ln_w, kH, kH);
          widen_vec_bf16(rl.post_ln_w, pl.post_ln_w, kH, kH);
          widen_vec_bf16(rl.qkv_b, pl.qkv_b, kQkvOut, kQkvOut);
          pl.qkv_sme.pack_parallel(rl.qkv_w, kH, kQkvOut);
          pl.o_sme.pack_parallel(rl.o_w, kH, kH);
          pl.gu_sme.pack_parallel(rl.gate_up_w, kH, 2 * kInter);
          pl.down_sme.pack_parallel(rl.down_w, kInter, kH);
        }
        widen_vec_bf16(raw_norm_w, norm_w, kH, kH);
        widen_vec_bf16(raw_head_b, head_b, kHeadOut, kHeadOutPad);
        pack_sme_int8_padded_head(raw_head_w, head_sme);
      } else if (q4_mode) {
        // Skip allocating the 722 MB BF16 SME2 packed weights; allocate only Q4 (~201 MB)
        // + tiny BF16 head_proj (~6.3 MB) + L2-resident Q4 workspace (~322 KB).
        head_w_bf16 = AlignedBuf(static_cast<size_t>(kMagTiles4) * 2 * 4 * kH * sizeof(U));
        ws_q4 = std::make_unique<VaeNativeWorkspaceQ4>();

        struct PackJobQ4 {
          VaeNativeDecoderCache* self;
          alignas(128) std::atomic<int> next{0};
        };
        PackJobQ4 pj{this};
        VendorTeam::get().run(&pj, [](void* p, size_t) {
          auto& j = *static_cast<PackJobQ4*>(p);
          auto* c = j.self;
          for (;;) {
            const int idx = j.next.fetch_add(1, std::memory_order_relaxed);
            if (idx > kLayers) break;
            if (idx < kLayers) {
              const auto& rl = c->raw_layers[idx];
              auto& pl = c->layers_q4[idx];
              widen_vec_bf16(rl.input_ln_w, pl.input_ln_w, kH, kH);
              widen_vec_bf16(rl.post_ln_w, pl.post_ln_w, kH, kH);
              widen_vec_bf16(rl.qkv_b, pl.qkv_b, kQkvOut, kQkvOut);
              pl.qkv_q4.pack_from_mx_kn(rl.qkv_w, kH, kQkvOut, false);
              pl.o_q4.pack_from_mx_kn(rl.o_w, kH, kH, false);
              pl.gu_q4.pack_from_mx_kn(rl.gate_up_w, kH, 2 * kInter, true);
              pl.down_q4.pack_from_mx_kn(rl.down_w, kInter, kH, false);
            } else {
              widen_vec_bf16(c->raw_norm_w, c->norm_w, kH, kH);
              widen_vec_bf16(c->raw_head_b, c->head_b, kHeadOut, kHeadOutPad);
              for (int f = 0; f < kMagBinsPad4; ++f) {
                c->head_b_mag[f] = (f < kMagBinsLocal) ? c->head_b[f] : 0.0f;
                c->head_b_phase[f] = (f < kMagBinsLocal) ? c->head_b[kMagBinsLocal + f] : 0.0f;
              }
              pack_head_bf16_interleaved(c->raw_head_w, c->head_w_bf16.as<U>());
            }
          }
        });
      } else {
        // Allocate aligned BF16 SME2 weight buffers.
        for (int li = 0; li < kLayers; ++li) {
          auto& pl = layers[li];
          pl.qkv_w = AlignedBuf(static_cast<size_t>(kH) * kQkvOut * sizeof(U));
          pl.o_w = AlignedBuf(static_cast<size_t>(kH) * kH * sizeof(U));
          pl.gate_up_w = AlignedBuf(static_cast<size_t>(kH) * 2 * kInter * sizeof(U));
          pl.down_w = AlignedBuf(static_cast<size_t>(kInter) * kH * sizeof(U));
        }
        head_w = AlignedBuf(static_cast<size_t>(kH) * kHeadOutPad * sizeof(U));
        ws = std::make_unique<VaeNativeWorkspace>();
        silu_lut = silu_bf16_lut().data();

        // Pack all 24 layers + head in parallel across VendorTeam.
        struct PackJob {
          VaeNativeDecoderCache* self;
          alignas(128) std::atomic<int> next{0};
        };
        PackJob pj{this};
        VendorTeam::get().run(&pj, [](void* p, size_t) {
          auto& j = *static_cast<PackJob*>(p);
          auto* c = j.self;
          for (;;) {
            const int idx = j.next.fetch_add(1, std::memory_order_relaxed);
            if (idx > kLayers) break;
            if (idx < kLayers) {
              const auto& rl = c->raw_layers[idx];
              auto& pl = c->layers[idx];
              widen_vec_bf16(rl.input_ln_w, pl.input_ln_w, kH, kH);
              widen_vec_bf16(rl.post_ln_w, pl.post_ln_w, kH, kH);
              widen_vec_bf16(rl.qkv_b, pl.qkv_b, kQkvOut, kQkvOut);
              pack_sme2_weights(rl.qkv_w, pl.qkv_w.as<U>(), kH, kQkvOut, kQkvOut);
              pack_sme2_weights(rl.o_w, pl.o_w.as<U>(), kH, kH, kH);
              pack_sme2_gate_up(rl.gate_up_w, pl.gate_up_w.as<U>());
              pack_sme2_weights(rl.down_w, pl.down_w.as<U>(), kInter, kH, kH);
            } else {
              widen_vec_bf16(c->raw_norm_w, c->norm_w, kH, kH);
              widen_vec_bf16(c->raw_head_b, c->head_b, kHeadOut, kHeadOutPad);
              pack_sme2_weights(c->raw_head_w, c->head_w.as<U>(), kH, kHeadOut, kHeadOutPad);
            }
          }
        });
      }

      // Release duplicate MLX array references after packing.
      raw_layers.clear();
      raw_layers.shrink_to_fit();
      raw_norm_w = mx::array(0.0f);
      raw_head_w = mx::array(0.0f);
      raw_head_b = mx::array(0.0f);
    });
  }


  void run_frames_smopa(const U* rows_bf16, int M, const int* chunks, int n_chunks,
                        int64_t abs_row0, VaeNativeKvState& kv, float* out_frames_f32,
                        bool use_dedicated_vae_team = false) {
    std::lock_guard<std::mutex> lock(exec_mutex);
    auto& team = use_dedicated_vae_team ? VendorTeam::vae_team() : VendorTeam::get();
    const size_t nw = team.size();
    VendorTeam::VaeBusyGuard vae_busy_guard(use_dedicated_vae_team, nw);

    int chunk_offs[kMaxChunks];
    {
      int off = 0;
      for (int c = 0; c < n_chunks; ++c) {
        chunk_offs[c] = off;
        off += chunks[c];
      }
    }

    static const bool prof_vae = (std::getenv("FORNACE_VOICE_PROF_VAE") && std::atoi(std::getenv("FORNACE_VOICE_PROF_VAE")) != 0);
    double t_qkv = 0, t_kv = 0, t_sdpa = 0, t_o = 0, t_gu = 0, t_pk = 0, t_dn = 0, t_hd = 0, t_fft = 0;
    struct JobSmopa {
      bool prof = false;
      double *t_qkv = nullptr, *t_kv = nullptr, *t_sdpa = nullptr, *t_o = nullptr;
      double *t_gu = nullptr, *t_pk = nullptr, *t_dn = nullptr, *t_hd = nullptr, *t_fft = nullptr;
      const VaeNativeDecoderCache* cache;
      VaeNativeWorkspaceSmopa* ws;
      VaeNativeKvState* kv;
      const U* rows_bf16;
      float* out_frames_f32;
      int M;
      int n_chunks;
      int chunks[kMaxChunks];
      int chunk_offs[kMaxChunks];
      int64_t abs_row0;
      size_t nw;
      FastSpinBarrierQ4 bar;
      struct LayerCur {
        alignas(64) std::atomic<int> qkv{0};
        alignas(64) std::atomic<int> sdpa{0};
        alignas(64) std::atomic<int> o{0};
        alignas(64) std::atomic<int> gu{0};
        alignas(64) std::atomic<int> dn{0};
      };
      std::array<LayerCur, kLayers> cur{};
      alignas(64) std::atomic<int> head_cur{0};
      alignas(64) std::atomic<int> fft_cur{0};
    };

    JobSmopa job;
    job.prof = prof_vae;
    job.t_qkv = &t_qkv; job.t_kv = &t_kv; job.t_sdpa = &t_sdpa; job.t_o = &t_o;
    job.t_gu = &t_gu; job.t_pk = &t_pk; job.t_dn = &t_dn; job.t_hd = &t_hd; job.t_fft = &t_fft;
    job.cache = this;
    job.ws = ws_smopa.get();
    job.kv = &kv;
    job.rows_bf16 = rows_bf16;
    job.out_frames_f32 = out_frames_f32;
    job.M = M;
    job.n_chunks = n_chunks;
    for (int c = 0; c < n_chunks; ++c) {
      job.chunks[c] = chunks[c];
      job.chunk_offs[c] = chunk_offs[c];
    }
    job.abs_row0 = abs_row0;
    job.nw = nw;
    job.bar.total = nw;

    const int m16 = (M + 15) >> 4;
    std::memset(ws_smopa->x_sme, 0, static_cast<size_t>(m16) * (kH / 4) * 64);
    std::memset(ws_smopa->mid_sme, 0, static_cast<size_t>(m16) * (kInter / 4) * 64);

    team.run(nw, &job, [](void* p, size_t tid) {
      auto& j = *static_cast<JobSmopa*>(p);
      const auto* c = j.cache;
      auto* w = j.ws;
      const int M = j.M;
      const int n_chunks = j.n_chunks;
      const size_t nw = j.nw;
      constexpr int kH4 = kH / 4;
      constexpr size_t kHTileBytes = static_cast<size_t>(kH4) * 64;
      constexpr int kInter4 = kInter / 4;
      constexpr size_t kMidTileBytes = static_cast<size_t>(kInter4) * 64;

      alignas(64) float h_tmp[kH];
      for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
        const U* src = j.rows_bf16 + static_cast<size_t>(r) * kH;
        float* xr = w->x + static_cast<size_t>(r) * kH;
        for (int k = 0; k < kH; ++k) xr[k] = widen_bf16(src[k]);
        compute_rope_cos_sin_f32(static_cast<float>(j.abs_row0 + r),
                                 w->rope_cos + static_cast<size_t>(r) * 32,
                                 w->rope_sin + static_cast<size_t>(r) * 32);
        rms_norm_row_f32(xr, c->layers_smopa[0].input_ln_w, h_tmp);
        w->x_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(
            h_tmp, kH, w->x_sme + static_cast<size_t>(r >> 4) * kHTileBytes, r & 15);
      }
      j.bar.wait();

      const int total_sdpa = kHeads * n_chunks;
      for (int li = 0; li < kLayers; ++li) {
        const auto& pl = c->layers_smopa[li];
        auto& lkv = j.kv->layers[li];
        auto& lc = j.cur[li];
        const int c0 = lkv.count;

        auto now_ms = []() {
          return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch()).count()) * 1e-6;
        };
        double ts0 = (j.prof && tid == 0) ? now_ms() : 0.0;
        {
          const auto* wb = reinterpret_cast<const int8_t*>(pl.qkv_sme.data.ptr);
          for (int nt32; (nt32 = lc.qkv.fetch_add(1, std::memory_order_relaxed)) < (kQkvOut / 32);) {
            const int8_t* wa = wb + static_cast<size_t>(nt32 * 2) * kHTileBytes;
            const int8_t* wb2 = wa + kHTileBytes;
            sme_bf16::smopa_all_m_x32(w->x_sme, w->x_sc, wa, wb2,
                                      pl.qkv_sme.scales.data() + nt32 * 32,
                                      pl.qkv_b + nt32 * 32,
                                      w->qkv + nt32 * 32, kQkvOut, kH4, M, false);
          }
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_qkv += ts1 - ts0; ts0 = ts1; }
        for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
          const float* qr = w->qkv + static_cast<size_t>(r) * kQkvOut;
          const float* cs = w->rope_cos + static_cast<size_t>(r) * 32;
          const float* sn = w->rope_sin + static_cast<size_t>(r) * 32;
          for (int kh = 0; kh < kKvHeads; ++kh) {
            const float* ks = qr + kH + kh * kHeadDim;
            const float* vs = qr + kH + (kKvHeads + kh) * kHeadDim;
            U* kd = lkv.k + static_cast<size_t>(kh) * kMaxKvLen * kHeadDim +
                    static_cast<size_t>(c0 + r) * kHeadDim;
            U* vd = lkv.v + static_cast<size_t>(kh) * kMaxKvLen * kHeadDim +
                    static_cast<size_t>(c0 + r) * kHeadDim;
            for (int d = 0; d < 32; ++d) {
              const float x0 = ks[d];
              const float x1 = ks[d + 32];
              kd[d]      = narrow_rne(x0 * cs[d] - x1 * sn[d]);
              kd[d + 32] = narrow_rne(x1 * cs[d] + x0 * sn[d]);
            }
            for (int d = 0; d < kHeadDim; ++d) vd[d] = narrow_rne(vs[d]);
          }
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_kv += ts1 - ts0; ts0 = ts1; }
        for (int task; (task = lc.sdpa.fetch_add(1, std::memory_order_relaxed)) < total_sdpa;) {
          const int h = task / n_chunks;
          const int ci = task % n_chunks;
          const int q_off = j.chunk_offs[ci];
          const int cn = j.chunks[ci];
          const int kvh = h / 7;
          const int cur_cached = std::min(c0 + q_off, kVaeWindow);
          const int k_start = (c0 + q_off) - cur_cached;
          const U* k_ptr = lkv.k + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                           static_cast<size_t>(k_start) * kHeadDim;
          const U* v_ptr = lkv.v + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                           static_cast<size_t>(k_start) * kHeadDim;
          sdpa_head_chunk_smopa(w->qkv, k_ptr, v_ptr, w->rope_cos, w->rope_sin, h, q_off, cn,
                                cur_cached, w->attn);
        }
        j.bar.wait();

        {
          const int total = c0 + M;
          const int keep = std::min(total, kVaeWindow);
          const int drop = total - keep;
          if (drop > 0) {
            for (int lane = static_cast<int>(tid); lane < 4; lane += static_cast<int>(nw)) {
              const int kvh = lane & 1;
              U* buf = ((lane & 2) == 0 ? lkv.k : lkv.v) +
                       static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim;
              std::memmove(buf, buf + static_cast<size_t>(drop) * kHeadDim,
                           static_cast<size_t>(keep) * kHeadDim * sizeof(U));
            }
          }
          if (tid == 0) lkv.count = keep;
        }
        for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
          w->x_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(
              w->attn + static_cast<size_t>(r) * kH, kH,
              w->x_sme + static_cast<size_t>(r >> 4) * kHTileBytes, r & 15);
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_sdpa += ts1 - ts0; ts0 = ts1; }
        {
          const auto* wb = reinterpret_cast<const int8_t*>(pl.o_sme.data.ptr);
          for (int nt32; (nt32 = lc.o.fetch_add(1, std::memory_order_relaxed)) < (kH / 32);) {
            const int8_t* wa = wb + static_cast<size_t>(nt32 * 2) * kHTileBytes;
            const int8_t* wb2 = wa + kHTileBytes;
            sme_bf16::smopa_all_m_x32(w->x_sme, w->x_sc, wa, wb2,
                                      pl.o_sme.scales.data() + nt32 * 32, nullptr,
                                      w->x + nt32 * 32, kH, kH4, M, true);
          }
        }
        j.bar.wait();

        for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
          rms_norm_row_f32(w->x + static_cast<size_t>(r) * kH, pl.post_ln_w, h_tmp);
          w->x_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(
              h_tmp, kH, w->x_sme + static_cast<size_t>(r >> 4) * kHTileBytes, r & 15);
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_o += ts1 - ts0; ts0 = ts1; }
        {
          const auto* wb = reinterpret_cast<const int8_t*>(pl.gu_sme.data.ptr);
          constexpr int kUpBaseTile16 = kInter / 16;
          alignas(64) float g_blk[kMaxRows * 32];
          alignas(64) float u_blk[kMaxRows * 32];
          for (int col32; (col32 = lc.gu.fetch_add(1, std::memory_order_relaxed)) < (kInter / 32);) {
            const int8_t* ga = wb + static_cast<size_t>(col32 * 2) * kHTileBytes;
            const int8_t* gb = ga + kHTileBytes;
            const int8_t* ua = wb + static_cast<size_t>(kUpBaseTile16 + col32 * 2) * kHTileBytes;
            const int8_t* ub = ua + kHTileBytes;
            sme_bf16::smopa_all_m_x32(w->x_sme, w->x_sc, ga, gb,
                                      pl.gu_sme.scales.data() + col32 * 32, nullptr,
                                      g_blk, 32, kH4, M, false);
            sme_bf16::smopa_all_m_x32(w->x_sme, w->x_sc, ua, ub,
                                      pl.gu_sme.scales.data() + kInter + col32 * 32, nullptr,
                                      u_blk, 32, kH4, M, false);
            for (int r = 0; r < M; ++r) {
              const float* gr = g_blk + static_cast<size_t>(r) * 32;
              const float* ur = u_blk + static_cast<size_t>(r) * 32;
              float* dst = w->mid_f32 + static_cast<size_t>(r) * kInter + col32 * 32;
              for (int d = 0; d < 32; d += 8) {
                simd_float8 gv, uv;
                std::memcpy(&gv, gr + d, sizeof(gv));
                std::memcpy(&uv, ur + d, sizeof(uv));
                simd_float8 res = (gv / (1.0f + mlx_exp_f32_8(-gv))) * uv;
                std::memcpy(dst + d, &res, sizeof(res));
              }
            }
          }
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_gu += ts1 - ts0; ts0 = ts1; }
        for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
          w->mid_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(
              w->mid_f32 + static_cast<size_t>(r) * kInter, kInter,
              w->mid_sme + static_cast<size_t>(r >> 4) * kMidTileBytes, r & 15);
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_pk += ts1 - ts0; ts0 = ts1; }
        {
          const auto* wb = reinterpret_cast<const int8_t*>(pl.down_sme.data.ptr);
          for (int nt32; (nt32 = lc.dn.fetch_add(1, std::memory_order_relaxed)) < (kH / 32);) {
            const int8_t* wa = wb + static_cast<size_t>(nt32 * 2) * kMidTileBytes;
            const int8_t* wb2 = wa + kMidTileBytes;
            sme_bf16::smopa_all_m_x32(w->mid_sme, w->mid_sc, wa, wb2,
                                      pl.down_sme.scales.data() + nt32 * 32, nullptr,
                                      w->x + nt32 * 32, kH, kInter4, M, true);
          }
        }
        j.bar.wait();

        if (j.prof && tid == 0) { double ts1 = now_ms(); *j.t_dn += ts1 - ts0; ts0 = ts1; }
        const float* next_ln = (li + 1 < kLayers) ? c->layers_smopa[li + 1].input_ln_w : c->norm_w;
        for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
          rms_norm_row_f32(w->x + static_cast<size_t>(r) * kH, next_ln, h_tmp);
          w->x_sc[r] = sme_bf16::pack_f32_to_int8_tile_row(
              h_tmp, kH, w->x_sme + static_cast<size_t>(r >> 4) * kHTileBytes, r & 15);
        }
        j.bar.wait();
      }

      auto now_ms2 = []() {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count()) * 1e-6;
      };
      double th0 = (j.prof && tid == 0) ? now_ms2() : 0.0;
      {
        const auto* wb = reinterpret_cast<const int8_t*>(c->head_sme.data.ptr);
        for (int nt32; (nt32 = j.head_cur.fetch_add(1, std::memory_order_relaxed)) < (kHeadOutPad / 32);) {
          const int8_t* wa = wb + static_cast<size_t>(nt32 * 2) * kHTileBytes;
          const int8_t* wb2 = wa + kHTileBytes;
          sme_bf16::smopa_all_m_x32(w->x_sme, w->x_sc, wa, wb2,
                                    c->head_sme.scales.data() + nt32 * 32,
                                    c->head_b + nt32 * 32,
                                    w->head_out + nt32 * 32, kHeadOutPad, kH4, M, false);
        }
      }
      j.bar.wait();

      if (j.prof && tid == 0) { double th1 = now_ms2(); *j.t_hd += th1 - th0; th0 = th1; }
      {
        constexpr int kNfftLocal = 3528;
        std::complex<float> spec_row[kMagBinsLocal];
        for (int r; (r = j.fft_cur.fetch_add(1, std::memory_order_relaxed)) < M;) {
          const float* hr = w->head_out + static_cast<size_t>(r) * kHeadOutPad;
          for (int f = 0; f < kMagBinsLocal; ++f) {
            float mval = mlx_exp_f32_scalar(hr[f]);
            if (mval > 100.0f) mval = 100.0f;
            const float pval = hr[kMagBinsLocal + f];
            spec_row[f] = std::complex<float>(mval * mlx_sincos_f32_scalar<false>(pval),
                                              mval * mlx_sincos_f32_scalar<true>(pval));
          }
          pocketfft::c2r(pocketfft::shape_t{kNfftLocal},
                         pocketfft::stride_t{sizeof(std::complex<float>)},
                         pocketfft::stride_t{sizeof(float)}, 0, false, spec_row,
                         j.out_frames_f32 + static_cast<size_t>(r) * kNfftLocal,
                         1.0f / static_cast<float>(kNfftLocal), 1);
        }
      }
      j.bar.wait();
      if (j.prof && tid == 0) { *j.t_fft += now_ms2() - th0; }
    });
    if (prof_vae) {
      std::fprintf(stderr,
          "[VAE_SMOPA M=%d] qkv=%.2f kv=%.2f sdpa=%.2f o=%.2f gu=%.2f pk=%.2f dn=%.2f hd=%.2f fft=%.2f tot=%.2f\n",
          M, t_qkv, t_kv, t_sdpa, t_o, t_gu, t_pk, t_dn, t_hd, t_fft,
          t_qkv+t_kv+t_sdpa+t_o+t_gu+t_pk+t_dn+t_hd+t_fft);
    }

    kv.active = true;
  }

  void run_spec_q4(const U* rows_bf16, int M, const int* chunks, int n_chunks, int64_t abs_row0,
                   VaeNativeKvState& kv, float* out_spec_f32) {
    std::lock_guard<std::mutex> lock(exec_mutex);
    auto& team = VendorTeam::get();
    const size_t nworkers = team.size();  // All 12 cores on M5 Max (pure NEON, zero SME!)

    int chunk_offs[kMaxChunks];
    {
      int off = 0;
      for (int c = 0; c < n_chunks; ++c) {
        chunk_offs[c] = off;
        off += chunks[c];
      }
    }

    struct JobQ4 {
      const VaeNativeDecoderCache* cache;
      VaeNativeWorkspaceQ4* ws;
      VaeNativeKvState* kv;
      const U* rows_bf16;
      float* out_spec_f32;
      int M;
      int n_chunks;
      int chunks[kMaxChunks];
      int chunk_offs[kMaxChunks];
      int64_t abs_row0;
      size_t nworkers;
      FastSpinBarrierQ4 bar;
      struct LayerCursorsQ4 {
        alignas(128) std::atomic<int> qkv{0};
        alignas(128) std::atomic<int> sdpa{0};
        alignas(128) std::atomic<int> o_proj{0};
        alignas(128) std::atomic<int> rms1{0};
        alignas(128) std::atomic<int> gate_up{0};
        alignas(128) std::atomic<int> down{0};
        alignas(128) std::atomic<int> rms2{0};
      };
      std::array<LayerCursorsQ4, kLayers> cur{};
      alignas(128) std::atomic<int> head_cur{0};
    };

    JobQ4 job;
    job.cache = this;
    job.ws = ws_q4.get();
    job.kv = &kv;
    job.rows_bf16 = rows_bf16;
    job.out_spec_f32 = out_spec_f32;
    job.M = M;
    job.n_chunks = n_chunks;
    for (int c = 0; c < n_chunks; ++c) {
      job.chunks[c] = chunks[c];
      job.chunk_offs[c] = chunk_offs[c];
    }
    job.abs_row0 = abs_row0;
    job.nworkers = nworkers;
    job.bar.total = nworkers;

    team.run(nworkers, &job, [](void* p, size_t tid) {
      auto& j = *static_cast<JobQ4*>(p);
      const auto* c = j.cache;
      auto* w = j.ws;
      const int M = j.M;
      const int n_chunks = j.n_chunks;
      const size_t nw = j.nworkers;

      // Prologue: parallel 4-row widen + layer-0 input_rms_norm + Q8 quantize across threads
      // (100% disjoint 128B cache lines in both xq and xsc), and parallel FP32 RoPE cos/sin.
      const int n_b4 = (M + 3) / 4;
      for (int b4 = static_cast<int>(tid); b4 < n_b4; b4 += static_cast<int>(nw)) {
        const int r0 = b4 * 4;
        const int r1 = std::min(r0 + 4, M);
        for (int r = r0; r < r1; ++r) {
          const U* src = j.rows_bf16 + static_cast<size_t>(r) * kH;
          float* xr = w->x + static_cast<size_t>(r) * kH;
          for (int k = 0; k < kH; k += 8) {
            uint16x8_t raw = vld1q_u16(src + k);
            vst1q_f32(xr + k + 0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16)));
            vst1q_f32(xr + k + 4, vreinterpretq_f32_u32(vshll_high_n_u16(raw, 16)));
          }
        }
        rms_norm_quant_rows_q4(w->x, c->layers_q4[0].input_ln_w, w->xq, w->xsc, r0, r1);
      }
      for (int r = static_cast<int>(tid); r < M; r += static_cast<int>(nw)) {
        compute_rope_cos_sin_f32(static_cast<float>(j.abs_row0 + r),
                                 w->rope_cos + static_cast<size_t>(r) * 32,
                                 w->rope_sin + static_cast<size_t>(r) * 32);
      }
      j.bar.wait();

      constexpr int kNgH = kH / kQ4Group;          // 28
      constexpr int kNgInter = kInter / kQ4Group;  // 152
      constexpr size_t kTileBytesH = static_cast<size_t>(kNgH) * kQ4GroupBytes;
      constexpr size_t kTileBytesInter = static_cast<size_t>(kNgInter) * kQ4GroupBytes;
      const int total_sdpa_tasks = kHeads * n_chunks;

      for (int li = 0; li < kLayers; ++li) {
        const auto& pl = c->layers_q4[li];
        auto& lkv = j.kv->layers[li];
        auto& lc = j.cur[li];
        const int c0 = lkv.count;

        // Stage B: QKV + qkv_b (62 dynamic items: 2 K heads (64 rows, claimed first),
        // 4 V half-heads (32 rows), 56 Q quarter-heads (16 rows) for tight load balance).
        const uint8_t* qkv_base = pl.qkv_q4.data.as<uint8_t>();
        for (;;) {
          const int item = lc.qkv.fetch_add(1, std::memory_order_relaxed);
          if (item >= 62) break;
          if (item < 2) {
            const int row0 = (kHeads + item) * kHeadDim;
            const int b0 = row0 / 4;
            alignas(64) float head_buf[kMaxRows * kHeadDim];
            for (int t = 0; t < 16; ++t) {
              alignas(64) float32x4_t acc[kMaxRows];
              gemm_q4_tile4_M<kXscStrideG, 32>(qkv_base + static_cast<size_t>(b0 + t) * kTileBytesH,
                                               kNgH, w->xq, w->xsc, M, pl.qkv_b + row0 + t * 4,
                                               acc);
              for (int m = 0; m < M; ++m) {
                vst1q_f32(head_buf + static_cast<size_t>(m) * kHeadDim + t * 4, acc[m]);
              }
            }
            U* k_dst = lkv.k + static_cast<size_t>(item) * kMaxKvLen * kHeadDim +
                       static_cast<size_t>(c0) * kHeadDim;
            for (int m = 0; m < M; ++m) {
              apply_rope_k_to_bf16(head_buf + static_cast<size_t>(m) * kHeadDim,
                                   w->rope_cos + static_cast<size_t>(m) * 32,
                                   w->rope_sin + static_cast<size_t>(m) * 32,
                                   k_dst + static_cast<size_t>(m) * kHeadDim);
            }
          } else if (item < 6) {
            const int vidx = item - 2;
            const int vh = vidx >> 1;
            const int half = vidx & 1;
            const int row0 = (kHeads + kKvHeads + vh) * kHeadDim + half * 32;
            const int b0 = row0 / 4;
            alignas(64) float v_buf[kMaxRows * 32];
            for (int t = 0; t < 8; ++t) {
              alignas(64) float32x4_t acc[kMaxRows];
              gemm_q4_tile4_M<kXscStrideG, 32>(qkv_base + static_cast<size_t>(b0 + t) * kTileBytesH,
                                               kNgH, w->xq, w->xsc, M, pl.qkv_b + row0 + t * 4,
                                               acc);
              for (int m = 0; m < M; ++m) {
                vst1q_f32(v_buf + static_cast<size_t>(m) * 32 + t * 4, acc[m]);
              }
            }
            U* v_dst = lkv.v + static_cast<size_t>(vh) * kMaxKvLen * kHeadDim +
                       static_cast<size_t>(c0) * kHeadDim + half * 32;
            for (int m = 0; m < M; ++m) {
              narrow_32_f32_to_bf16(v_buf + static_cast<size_t>(m) * 32,
                                    v_dst + static_cast<size_t>(m) * kHeadDim);
            }
          } else {
            const int idx = item - 6;
            const int h = idx >> 2;
            const int qtr = idx & 3;
            const int row0 = h * kHeadDim + qtr * 16;
            const int b0 = row0 / 4;
            float* qh = w->q_f32 + static_cast<size_t>(h) * kMaxRows * kHeadDim + qtr * 16;
            for (int t = 0; t < 4; ++t) {
              alignas(64) float32x4_t acc[kMaxRows];
              gemm_q4_tile4_M<kXscStrideG, 32>(qkv_base + static_cast<size_t>(b0 + t) * kTileBytesH,
                                               kNgH, w->xq, w->xsc, M, pl.qkv_b + row0 + t * 4,
                                               acc);
              for (int m = 0; m < M; ++m) {
                vst1q_f32(qh + static_cast<size_t>(m) * kHeadDim + t * 4, acc[m]);
              }
            }
          }
        }
        j.bar.wait();

        // Stage C: Per-(head, chunk) Q RoPE (pre-scaled by 0.125) + causal sliding-window SDPA +
        // fused Q8 activation quantization directly into disjoint xq/xsc lines (56 tasks for M=16).
        for (;;) {
          const int task = lc.sdpa.fetch_add(1, std::memory_order_relaxed);
          if (task >= total_sdpa_tasks) break;
          const int h = task / n_chunks;
          const int ci = task % n_chunks;
          const int q_off = j.chunk_offs[ci];
          const int cn = j.chunks[ci];
          float* qh = w->q_f32 + static_cast<size_t>(h) * kMaxRows * kHeadDim;
          for (int m = q_off; m < q_off + cn; ++m) {
            apply_rope_q_scaled_f32(qh + static_cast<size_t>(m) * kHeadDim,
                                    w->rope_cos + static_cast<size_t>(m) * 32,
                                    w->rope_sin + static_cast<size_t>(m) * 32, 0.125f);
          }
          const int kvh = h / 7;
          const int cur_cached = std::min(c0 + q_off, kVaeWindow);
          const int k_start = (c0 + q_off) - cur_cached;
          const U* k_ptr = lkv.k + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                           static_cast<size_t>(k_start) * kHeadDim;
          const U* v_ptr = lkv.v + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                           static_cast<size_t>(k_start) * kHeadDim;
          sdpa_head_chunk_q4(qh, k_ptr, v_ptr, h, q_off, cn, cur_cached, w->xq, w->xsc);
        }
        j.bar.wait();

        // Evict sliding-window KV prefix in parallel across lanes 0..3 before Stage D.
        {
          const int total = c0 + M;
          const int keep = std::min(total, kVaeWindow);
          const int drop = total - keep;
          if (drop > 0) {
            for (int lane = static_cast<int>(tid); lane < 4; lane += static_cast<int>(nw)) {
              const int kvh = lane & 1;
              U* buf = ((lane & 2) == 0 ? lkv.k : lkv.v) +
                       static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim;
              std::memmove(buf, buf + static_cast<size_t>(drop) * kHeadDim,
                           static_cast<size_t>(keep) * kHeadDim * sizeof(U));
            }
          }
          if (tid == 0) lkv.count = keep;
        }

        // Stage D: O projection [M, 896] @ [896, 896] + in-place FP32 residual into ws.x
        // (56 dynamic chunks of 16 output rows for tight Super+Perf load balance).
        const uint8_t* o_base = pl.o_q4.data.as<uint8_t>();
        for (;;) {
          const int chunk = lc.o_proj.fetch_add(1, std::memory_order_relaxed);
          if (chunk >= kH / 16) break;
          const int r0 = chunk * 16;
          const int b0 = r0 / 4;
          for (int t = 0; t < 4; ++t) {
            alignas(64) float32x4_t acc[kMaxRows];
            gemm_q4_tile4_M<kXscStrideG, 32>(o_base + static_cast<size_t>(b0 + t) * kTileBytesH,
                                             kNgH, w->xq, w->xsc, M, nullptr, acc);
            const int col = r0 + t * 4;
            for (int m = 0; m < M; ++m) {
              float* dst = w->x + static_cast<size_t>(m) * kH + col;
              vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc[m]));
            }
          }
        }
        j.bar.wait();

        // Stage E: Dynamic 4-row post_rms_norm + Q8 quantize (zero 128B false sharing).
        for (;;) {
          const int b4 = lc.rms1.fetch_add(1, std::memory_order_relaxed);
          if (b4 >= n_b4) break;
          rms_norm_quant_rows_q4(w->x, pl.post_ln_w, w->xq, w->xsc, b4 * 4,
                                 std::min(b4 * 4 + 4, M));
        }
        j.bar.wait();

        // Stage F: Fused interleaved gate_up + SwiGLU + per-32 Q8 quantize -> mid_q / mid_sc
        // (152 dynamic 32-element SwiGLU groups across 12 threads; zero false sharing).
        const uint8_t* gu_base = pl.gu_q4.data.as<uint8_t>();
        for (;;) {
          const int g32 = lc.gate_up.fetch_add(1, std::memory_order_relaxed);
          if (g32 >= kNgInter) break;
          alignas(64) float mid32[kMaxRows][32];
          const int tile0 = g32 * 16;  // 8 interleaved pairs (gate4, up4)
          for (int p = 0; p < 8; ++p) {
            alignas(64) float32x4_t gv[kMaxRows];
            alignas(64) float32x4_t uv[kMaxRows];
            gemm_q4_tile4_M<kXscStrideG, 32>(
                gu_base + static_cast<size_t>(tile0 + 2 * p + 0) * kTileBytesH, kNgH, w->xq, w->xsc,
                M, nullptr, gv);
            gemm_q4_tile4_M<kXscStrideG, 32>(
                gu_base + static_cast<size_t>(tile0 + 2 * p + 1) * kTileBytesH, kNgH, w->xq, w->xsc,
                M, nullptr, uv);
            const float32x4_t vone = vdupq_n_f32(1.0f);
            for (int m = 0; m < M; ++m) {
              float32x4_t denom = vaddq_f32(vone, fast_exp_f32_4(vnegq_f32(gv[m])));
              float32x4_t silu = vmulq_f32(gv[m], fast_rcp_f32_4(denom));
              vst1q_f32(&mid32[m][p * 4], vmulq_f32(silu, uv[m]));
            }
          }
          int8_t* mq_g = w->mid_q + static_cast<size_t>(g32) * kXStrideG;
          float* msc_g = w->mid_sc + static_cast<size_t>(g32) * kScStrideG;
          for (int m = 0; m < M; ++m) {
            const float* mp = mid32[m];
            quantize_32_regs(vld1q_f32(mp + 0), vld1q_f32(mp + 4), vld1q_f32(mp + 8),
                             vld1q_f32(mp + 12), vld1q_f32(mp + 16), vld1q_f32(mp + 20),
                             vld1q_f32(mp + 24), vld1q_f32(mp + 28), mq_g + m * 32, msc_g + m);
          }
        }
        j.bar.wait();

        // Stage G: Down projection [M, 4864] @ [4864, 896] + in-place FP32 residual into ws.x
        // (56 dynamic chunks of 16 output rows for tight Super+Perf load balance).
        const uint8_t* dn_base = pl.down_q4.data.as<uint8_t>();
        for (;;) {
          const int chunk = lc.down.fetch_add(1, std::memory_order_relaxed);
          if (chunk >= kH / 16) break;
          const int r0 = chunk * 16;
          const int b0 = r0 / 4;
          for (int t = 0; t < 4; ++t) {
            alignas(64) float32x4_t acc[kMaxRows];
            gemm_q4_tile4_M<kScStrideG, 4>(dn_base + static_cast<size_t>(b0 + t) * kTileBytesInter,
                                           kNgInter, w->mid_q, w->mid_sc, M, nullptr, acc);
            const int col = r0 + t * 4;
            for (int m = 0; m < M; ++m) {
              float* dst = w->x + static_cast<size_t>(m) * kH + col;
              vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc[m]));
            }
          }
        }
        j.bar.wait();

        // Next layer's input_rms_norm -> Q8 (dynamic 4-row chunks, zero false sharing),
        // or final rms_norm -> BF16 for head_proj.
        if (li + 1 < kLayers) {
          for (;;) {
            const int b4 = lc.rms2.fetch_add(1, std::memory_order_relaxed);
            if (b4 >= n_b4) break;
            rms_norm_quant_rows_q4(w->x, c->layers_q4[li + 1].input_ln_w, w->xq, w->xsc, b4 * 4,
                                   std::min(b4 * 4 + 4, M));
          }
        } else {
          for (;;) {
            const int r = lc.rms2.fetch_add(1, std::memory_order_relaxed);
            if (r >= M) break;
            rms_norm_to_bf16_rows(w->x, c->norm_w, w->x_final_bf16, r, r + 1);
          }
        }
        j.bar.wait();
      }

      // Stage H + I fused: pure NEON BF16 head_proj [M, 896] @ [896, 3530] + head_b
      // + exp/clamp(100) + cos/sin -> complex64 spec [1, 1765, M].
      const U* hw_base = c->head_w_bf16.as<U>();
      for (;;) {
        const int t0 = j.head_cur.fetch_add(4, std::memory_order_relaxed);
        if (t0 >= kMagTiles4) break;
        const int t1 = std::min(t0 + 4, kMagTiles4);
        for (int t = t0; t < t1; ++t) {
          alignas(64) float32x4_t mag_v[kMaxRows];
          alignas(64) float32x4_t phs_v[kMaxRows];
          bf16_gemm_tile4_M(hw_base + static_cast<size_t>(t * 2 + 0) * 4 * kH, w->x_final_bf16, M,
                            c->head_b_mag + t * 4, mag_v);
          bf16_gemm_tile4_M(hw_base + static_cast<size_t>(t * 2 + 1) * 4 * kH, w->x_final_bf16, M,
                            c->head_b_phase + t * 4, phs_v);
          alignas(16) float mag_s[kMaxRows][4];
          alignas(16) float phs_s[kMaxRows][4];
          for (int m = 0; m < M; ++m) {
            vst1q_f32(mag_s[m], mag_v[m]);
            vst1q_f32(phs_s[m], phs_v[m]);
          }
          for (int lane = 0; lane < 4; ++lane) {
            const int f = t * 4 + lane;
            if (f >= kMagBinsLocal) break;
            float* dst_f = j.out_spec_f32 + static_cast<size_t>(f) * M * 2;
            for (int r = 0; r < M; ++r) {
              float mval = mlx_exp_f32_scalar(mag_s[r][lane]);
              if (mval > 100.0f) mval = 100.0f;
              const float pval = phs_s[r][lane];
              dst_f[r * 2 + 0] = mval * mlx_sincos_f32_scalar<false>(pval);
              dst_f[r * 2 + 1] = mval * mlx_sincos_f32_scalar<true>(pval);
            }
          }
        }
      }
    });

    kv.active = true;
  }

  void run_spec(const U* rows_bf16, int M, const int* chunks, int n_chunks, int64_t abs_row0,
                VaeNativeKvState& kv, float* out_spec_f32) {
    if (q4_mode) {
      run_spec_q4(rows_bf16, M, chunks, n_chunks, abs_row0, kv, out_spec_f32);
      return;
    }
    std::lock_guard<std::mutex> lock(exec_mutex);
    auto& team = VendorTeam::get();
    const size_t nworkers = std::min(team.size(), size_t(10));

    // Precompute chunk offsets once.
    int chunk_offs[kMaxChunks];
    {
      int off = 0;
      for (int c = 0; c < n_chunks; ++c) {
        chunk_offs[c] = off;
        off += chunks[c];
      }
    }

    struct Job {
      const VaeNativeDecoderCache* cache;
      VaeNativeWorkspace* ws;
      VaeNativeKvState* kv;
      const U* rows_bf16;
      float* out_spec_f32;
      int M;
      int n_chunks;
      int chunks[kMaxChunks];
      int chunk_offs[kMaxChunks];
      int64_t abs_row0;
      size_t nworkers;
      SpinBarrier bar;
      // Per-layer dynamic work cursors (reset by worker 0 before barrier release?
      // Simpler: per-layer array of cursors so zero reset races between layers!).
      struct LayerCursors {
        alignas(64) std::atomic<int> qkv{0};
        alignas(64) std::atomic<int> sdpa{0};
        alignas(64) std::atomic<int> o_proj{0};
        alignas(64) std::atomic<int> gate_up{0};
        alignas(64) std::atomic<int> down{0};
      };
      std::array<LayerCursors, kLayers> cur{};
      alignas(64) std::atomic<int> head_cur{0};
    };

    Job job;
    job.cache = this;
    job.ws = ws.get();
    job.kv = &kv;
    job.rows_bf16 = rows_bf16;
    job.out_spec_f32 = out_spec_f32;
    job.M = M;
    job.n_chunks = n_chunks;
    for (int c = 0; c < n_chunks; ++c) {
      job.chunks[c] = chunks[c];
      job.chunk_offs[c] = chunk_offs[c];
    }
    job.abs_row0 = abs_row0;
    job.nworkers = nworkers;
    job.bar.total = nworkers;

    team.run(nworkers, &job, [](void* p, size_t tid) {
      auto& j = *static_cast<Job*>(p);
      const auto* c = j.cache;
      auto* w = j.ws;
      const int M = j.M;
      const int n_chunks = j.n_chunks;
      const size_t nw = j.nworkers;

      // Prologue: lane 0 widens rows -> ws.x and runs layer-0 input_rms_norm -> ws.x_pack
      // (zero false sharing on 128B cache lines); other lanes compute RoPE cos/sin once.
      if (tid == 0) {
        for (int r = 0; r < M; ++r) {
          const U* src = j.rows_bf16 + static_cast<size_t>(r) * kH;
          float* xr = w->x + static_cast<size_t>(r) * kH;
          for (int k = 0; k < kH; ++k) xr[k] = widen_bf16(src[k]);
        }
        rms_norm_pack_all(w->x, c->layers[0].input_ln_w, w->x_pack, M);
        if (nw == 1) {
          for (int r = 0; r < M; ++r) {
            compute_rope_cos_sin(static_cast<float>(j.abs_row0 + r),
                                 w->rope_cos + static_cast<size_t>(r) * 32,
                                 w->rope_sin + static_cast<size_t>(r) * 32);
          }
        }
      } else {
        for (int r = static_cast<int>(tid) - 1; r < M; r += static_cast<int>(nw) - 1) {
          compute_rope_cos_sin(static_cast<float>(j.abs_row0 + r),
                               w->rope_cos + static_cast<size_t>(r) * 32,
                               w->rope_sin + static_cast<size_t>(r) * 32);
        }
      }
      j.bar.wait();

      for (int li = 0; li < kLayers; ++li) {
        const auto& pl = c->layers[li];
        auto& lkv = j.kv->layers[li];
        auto& lc = j.cur[li];
        const int c0 = lkv.count;

        // Stage B: QKV + qkv_b + in-place RoPE on claimed Q/K heads.
        int my_tiles[kQkvOut / 64];
        const int n_my = run_qkv_streaming(w->x_pack, pl.qkv_w.as<U>(), pl.qkv_b,
                                           w->q, lkv.k, lkv.v, c0, M, lc.qkv, my_tiles);
        for (int ti = 0; ti < n_my; ++ti) {
          const int tile = my_tiles[ti];
          if (tile < kHeads) {
            U* qh = w->q + static_cast<size_t>(tile) * M * kHeadDim;
            for (int r = 0; r < M; ++r) {
              apply_rope_head_inplace(qh + static_cast<size_t>(r) * kHeadDim,
                                      w->rope_cos + static_cast<size_t>(r) * 32,
                                      w->rope_sin + static_cast<size_t>(r) * 32);
            }
          } else if (tile < kHeads + kKvHeads) {
            U* kh = lkv.k + static_cast<size_t>(tile - kHeads) * kMaxKvLen * kHeadDim +
                    static_cast<size_t>(c0) * kHeadDim;
            for (int r = 0; r < M; ++r) {
              apply_rope_head_inplace(kh + static_cast<size_t>(r) * kHeadDim,
                                      w->rope_cos + static_cast<size_t>(r) * 32,
                                      w->rope_sin + static_cast<size_t>(r) * 32);
            }
          }
        }
        j.bar.wait();

        // Stage C: Per-head causal sliding-window SDPA directly into disjoint x_pack channels
        // (zero 128B cache-line false sharing across workers).
        for (;;) {
          const int h = lc.sdpa.fetch_add(1, std::memory_order_relaxed);
          if (h >= kHeads) break;
          const int kvh = h / 7;
          const U* qh = w->q + static_cast<size_t>(h) * M * kHeadDim;
          for (int ci = 0; ci < n_chunks; ++ci) {
            const int q_off = j.chunk_offs[ci];
            const int cn = j.chunks[ci];
            const int cur_cached = std::min(c0 + q_off, kVaeWindow);
            const int k_start = (c0 + q_off) - cur_cached;
            const U* k_ptr = lkv.k + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                             static_cast<size_t>(k_start) * kHeadDim;
            const U* v_ptr = lkv.v + static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim +
                             static_cast<size_t>(k_start) * kHeadDim;
            sdpa_head_chunk(qh, k_ptr, v_ptr, h, q_off, cn, cur_cached, w->x_pack);
          }
        }
        j.bar.wait();

        // Evict sliding-window KV prefix in parallel across 4 lanes (K0, K1, V0, V1)
        // before Stage D (o_proj does not touch KV).
        {
          const int total = c0 + M;
          const int keep = std::min(total, kVaeWindow);
          const int drop = total - keep;
          if (drop > 0 && tid < 4) {
            const int kvh = static_cast<int>(tid & 1);
            U* buf = ((tid & 2) == 0 ? lkv.k : lkv.v) +
                     static_cast<size_t>(kvh) * kMaxKvLen * kHeadDim;
            std::memmove(buf, buf + static_cast<size_t>(drop) * kHeadDim,
                         static_cast<size_t>(keep) * kHeadDim * sizeof(U));
          }
          if (tid == 0) lkv.count = keep;
        }

        // Stage D: O projection + in-place FP32 residual.
        run_o_proj_streaming(w->x_pack, pl.o_w.as<U>(), w->x, M, lc.o_proj);
        j.bar.wait();

        // Stage E: post_rms_norm -> x_pack (zero false sharing, NEON vectorized).
        if (tid == 0) {
          rms_norm_pack_all(w->x, pl.post_ln_w, w->x_pack, M);
        }
        j.bar.wait();

        // Stage F: Paired gate_up + SiLU*up -> packed a_pack.
        run_gate_up_streaming(w->x_pack, pl.gate_up_w.as<U>(), c->silu_lut, w->a_pack, M,
                              lc.gate_up);
        j.bar.wait();

        // Stage G: Down projection (exact K=2432 BF16 checkpoint) + in-place FP32 residual.
        run_down_streaming(w->a_pack, pl.down_w.as<U>(), w->x, M, lc.down);
        j.bar.wait();

        // Next layer's input_rms_norm (or final rms_norm after layer 23) -> x_pack.
        if (tid == 0) {
          const float* next_ln_w = (li + 1 < kLayers) ? c->layers[li + 1].input_ln_w : c->norm_w;
          rms_norm_pack_all(w->x, next_ln_w, w->x_pack, M);
        }
        j.bar.wait();
      }

      // Stage H: Head projection [M, 896] @ [896, 3530] + head_b (BF16).
      run_head_streaming(w->x_pack, c->head_w.as<U>(), c->head_b, w->head_out, M, j.head_cur);
      j.bar.wait();

      // Stage I: Parallel exp + clamp(100) + cos/sin -> complex64 spec [1, 1765, M].
      const int bins_per = (kMagBinsLocal + static_cast<int>(nw) - 1) / static_cast<int>(nw);
      const int f0 = static_cast<int>(tid) * bins_per;
      const int f1 = std::min(f0 + bins_per, kMagBinsLocal);
      for (int f = f0; f < f1; ++f) {
        float* dst_f = j.out_spec_f32 + static_cast<size_t>(f) * M * 2;
        for (int r = 0; r < M; ++r) {
          const U* row = w->head_out + static_cast<size_t>(r) * kHeadOutPad;
          const U mag_exp = narrow_rne(mlx_exp_f32_scalar(widen_bf16(row[f])));
          float mval = widen_bf16(mag_exp);
          if (mval > 100.0f) mval = 100.0f;
          const float pval = widen_bf16(row[f + kMagBinsLocal]);
          dst_f[r * 2 + 0] = mval * mlx_sincos_f32_scalar<false>(pval);
          dst_f[r * 2 + 1] = mval * mlx_sincos_f32_scalar<true>(pval);
        }
      }
    });

    kv.active = true;
  }
};

namespace {

bool sme_svl64_supported() { return cpu_caps::has_sme2(); }

class VaeNativeDecoderSpecOp final : public mx::Primitive {
 public:
  VaeNativeDecoderSpecOp(mx::Stream s, std::shared_ptr<VaeNativeDecoderCache> cache,
                         std::shared_ptr<VaeNativeKvState> kv,
                         const std::vector<int>& chunk_sizes, int64_t abs_row0)
      : mx::Primitive(s),
        cache_(std::move(cache)),
        kv_(std::move(kv)),
        n_chunks_(static_cast<int>(chunk_sizes.size())),
        abs_row0_(abs_row0) {
    for (int i = 0; i < n_chunks_; ++i) chunks_[i] = chunk_sizes[i];
  }

  const char* name() const override { return "VaeNativeDecoderSpec"; }

  void eval_cpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    mx::array& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(inputs[0]);
    enc.set_output_array(out);
    const int M = static_cast<int>(inputs[0].shape(1));
    std::array<int, kMaxChunks> chunks = chunks_;
    enc.dispatch([cache = cache_, kv = kv_, rows = reinterpret_cast<const U*>(inputs[0].data<mx::bfloat16_t>()),
                  out_ptr = reinterpret_cast<float*>(out.data<mx::complex64_t>()), M, chunks,
                  n_chunks = n_chunks_, abs_row0 = abs_row0_]() {
      cache->run_spec(rows, M, chunks.data(), n_chunks, abs_row0, *kv, out_ptr);
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::logic_error("VaeNativeDecoderSpecOp on GPU");
  }

 private:
  std::shared_ptr<VaeNativeDecoderCache> cache_;
  std::shared_ptr<VaeNativeKvState> kv_;
  std::array<int, kMaxChunks> chunks_{};
  int n_chunks_ = 0;
  int64_t abs_row0_ = 0;
};


class VaeNativeDecoderFramesOp final : public mx::Primitive {
 public:
  VaeNativeDecoderFramesOp(mx::Stream stream, std::shared_ptr<VaeNativeDecoderCache> cache,
                           std::shared_ptr<VaeNativeKvState> kv,
                           const std::vector<int>& chunk_sizes, int64_t abs_row0)
      : mx::Primitive(stream),
        cache_(std::move(cache)),
        kv_(std::move(kv)),
        n_chunks_(static_cast<int>(chunk_sizes.size())),
        abs_row0_(abs_row0) {
    for (int i = 0; i < n_chunks_; ++i) chunks_[i] = chunk_sizes[i];
  }

  const char* name() const override { return "VaeNativeDecoderFrames"; }

  void eval_cpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    mx::array& out = outputs[0];
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc = mx::cpu::get_command_encoder(stream());
    enc.set_input_array(inputs[0]);
    enc.set_output_array(out);
    const int M = static_cast<int>(inputs[0].shape(1));
    std::array<int, kMaxChunks> chunks = chunks_;
    enc.dispatch([cache = cache_, kv = kv_,
                  rows = reinterpret_cast<const U*>(inputs[0].data<mx::bfloat16_t>()),
                  out_ptr = out.data<float>(), M, chunks, n_chunks = n_chunks_,
                  abs_row0 = abs_row0_]() {
      cache->run_frames_smopa(rows, M, chunks.data(), n_chunks, abs_row0, *kv, out_ptr);
    });
  }

  void eval_gpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::logic_error("VaeNativeDecoderFramesOp on GPU");
  }

 private:
  std::shared_ptr<VaeNativeDecoderCache> cache_;
  std::shared_ptr<VaeNativeKvState> kv_;
  std::array<int, kMaxChunks> chunks_{};
  int n_chunks_ = 0;
  int64_t abs_row0_ = 0;
};

void sync_mlx_kv_to_native(const std::vector<TrunkKV>& mlx_kv, VaeNativeKvState& native_kv) {
  std::vector<mx::array> to_eval;
  to_eval.reserve(kLayers * 2);
  for (int li = 0; li < kLayers; ++li) {
    if (li < static_cast<int>(mlx_kv.size()) && mlx_kv[li].count > 0) {
      to_eval.push_back(mlx_kv[li].k);
      to_eval.push_back(mlx_kv[li].v);
    }
  }
  if (!to_eval.empty()) mx::eval(to_eval);

  for (int li = 0; li < kLayers; ++li) {
    auto& lkv = native_kv.layers[li];
    if (li >= static_cast<int>(mlx_kv.size()) || mlx_kv[li].count <= 0) {
      lkv.count = 0;
      continue;
    }
    const int cnt = mlx_kv[li].count;
    if (cnt > kVaeWindow) {
      throw std::runtime_error("VaeNative: mlx_kv count exceeds sliding window");
    }
    lkv.count = cnt;
    const mx::array kc = mx::contiguous(mlx_kv[li].k);
    const mx::array vc = mx::contiguous(mlx_kv[li].v);
    mx::eval(kc, vc);
    const float* kp = kc.data<float>();
    const float* vp = vc.data<float>();
    for (int h = 0; h < kKvHeads; ++h) {
      U* kd = lkv.k + static_cast<size_t>(h) * kMaxKvLen * kHeadDim;
      U* vd = lkv.v + static_cast<size_t>(h) * kMaxKvLen * kHeadDim;
      const float* ks = kp + static_cast<size_t>(h) * cnt * kHeadDim;
      const float* vs = vp + static_cast<size_t>(h) * cnt * kHeadDim;
      for (int i = 0; i < cnt * kHeadDim; ++i) {
        kd[i] = narrow_rne(ks[i]);
        vd[i] = narrow_rne(vs[i]);
      }
    }
  }
  native_kv.active = true;
}

}  // namespace

std::shared_ptr<VaeNativeDecoderCache> make_vae_native_decoder_cache(
    const VaeTrunk& trunk, const mx::array& head_w, const mx::array& head_b, mx::Dtype dtype) {
  const bool smopa = use_vae_smopa() && sme_svl64_supported();
  const bool q4 = !smopa && use_vae_q4();
  if (mx::default_device() != mx::Device::cpu || dtype != mx::bfloat16 ||
      (!q4 && !sme_svl64_supported())) {
    return nullptr;
  }
  if (static_cast<int>(trunk.layers.size()) != kLayers) return nullptr;
  if (head_w.shape() != mx::Shape{kH, kHeadOut} || head_b.shape() != mx::Shape{kHeadOut}) {
    return nullptr;
  }
  auto cache = std::make_shared<VaeNativeDecoderCache>();
  cache->smopa_mode = smopa;
  cache->q4_mode = q4;
  cache->raw_layers.reserve(kLayers);
  for (const auto& l : trunk.layers) {
    if (l.qkv_w.shape() != mx::Shape{kH, kQkvOut} || l.qkv_b.shape() != mx::Shape{kQkvOut} ||
        l.o_w.shape() != mx::Shape{kH, kH} || l.gate_up_w.shape() != mx::Shape{kH, 2 * kInter} ||
        l.down_w.shape() != mx::Shape{kInter, kH} || l.input_ln_w.shape() != mx::Shape{kH} ||
        l.post_ln_w.shape() != mx::Shape{kH}) {
      return nullptr;
    }
    cache->raw_layers.push_back(
        {l.input_ln_w, l.post_ln_w, l.qkv_w, l.qkv_b, l.o_w, l.gate_up_w, l.down_w});
  }
  cache->raw_norm_w = trunk.norm_w;
  cache->raw_head_w = head_w;
  cache->raw_head_b = head_b;
  return cache;
}

void reset_vae_native_kv(const std::shared_ptr<VaeNativeKvState>& kv) {
  if (kv) kv->reset();
}

void sync_vae_native_kv_to_mlx(const std::shared_ptr<VaeNativeKvState>& native_kv,
                               std::vector<TrunkKV>& mlx_kv) {
  if (!native_kv || !native_kv->active) return;
  mx::synchronize(mx::default_stream(mx::Device::cpu));
  if (static_cast<int>(mlx_kv.size()) != kLayers) mlx_kv.assign(kLayers, TrunkKV{});
  for (int li = 0; li < kLayers; ++li) {
    const auto& lkv = native_kv->layers[li];
    mlx_kv[li].count = lkv.count;
    if (lkv.count == 0) {
      mlx_kv[li].k = mx::array(0.0f);
      mlx_kv[li].v = mx::array(0.0f);
      continue;
    }
    std::vector<float> kf(static_cast<size_t>(kKvHeads) * lkv.count * kHeadDim);
    std::vector<float> vf(static_cast<size_t>(kKvHeads) * lkv.count * kHeadDim);
    for (int h = 0; h < kKvHeads; ++h) {
      const U* ks = lkv.k + static_cast<size_t>(h) * kMaxKvLen * kHeadDim;
      const U* vs = lkv.v + static_cast<size_t>(h) * kMaxKvLen * kHeadDim;
      float* kd = kf.data() + static_cast<size_t>(h) * lkv.count * kHeadDim;
      float* vd = vf.data() + static_cast<size_t>(h) * lkv.count * kHeadDim;
      for (int i = 0; i < lkv.count * kHeadDim; ++i) {
        kd[i] = widen_bf16(ks[i]);
        vd[i] = widen_bf16(vs[i]);
      }
    }
    mlx_kv[li].k = mx::array(kf.data(), mx::Shape{1, kKvHeads, lkv.count, kHeadDim}, mx::float32);
    mlx_kv[li].v = mx::array(vf.data(), mx::Shape{1, kKvHeads, lkv.count, kHeadDim}, mx::float32);
  }
  native_kv->active = false;
}

bool vae_decoder_native_spec_cpu(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                 const mx::array& rows,
                                 const std::vector<int>& chunk_sizes,
                                 int64_t abs_row0,
                                 std::shared_ptr<VaeNativeKvState>& native_kv,
                                 std::vector<TrunkKV>& mlx_kv,
                                 mx::array& out_spec) {
  if (!cache || mx::default_device() != mx::Device::cpu) return false;
  if (rows.ndim() != 3 || rows.shape(0) != 1 || rows.shape(2) != kH ||
      rows.dtype() != mx::bfloat16) {
    return false;
  }
  const int M = static_cast<int>(rows.shape(1));
  if (M < 2 || M > kMaxRows) return false;
  if (chunk_sizes.empty() || static_cast<int>(chunk_sizes.size()) > kMaxChunks) return false;
  int sum_cn = 0;
  for (int cn : chunk_sizes) {
    if (cn < 1 || cn > 4) return false;
    sum_cn += cn;
  }
  if (sum_cn != M) return false;

  cache->ensure_prepared();

  if (!native_kv) native_kv = std::make_shared<VaeNativeKvState>();
  if (!native_kv->active) {
    bool mlx_has_data = false;
    for (const auto& kv : mlx_kv) {
      if (kv.count > 0) {
        mlx_has_data = true;
        break;
      }
    }
    if (mlx_has_data) {
      sync_mlx_kv_to_native(mlx_kv, *native_kv);
    } else {
      native_kv->reset();
      native_kv->active = true;
    }
  }

  auto stream = mx::default_stream(mx::Device::cpu);
  auto outs = mx::array::make_arrays(
      {mx::Shape{1, kMagBinsLocal, M}}, {mx::complex64},
      std::make_shared<VaeNativeDecoderSpecOp>(stream, cache, native_kv, chunk_sizes, abs_row0),
      {mx::contiguous(rows)});
  out_spec = std::move(outs[0]);
  return true;
}


bool vae_decoder_native_frames_cpu(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                   const mx::array& rows,
                                   const std::vector<int>& chunk_sizes,
                                   int64_t abs_row0,
                                   std::shared_ptr<VaeNativeKvState>& native_kv,
                                   std::vector<TrunkKV>& mlx_kv,
                                   mx::array& out_frames) {
  if (!cache || !cache->smopa_mode || mx::default_device() != mx::Device::cpu) return false;
  if (rows.ndim() != 3 || rows.shape(0) != 1 || rows.shape(2) != kH ||
      rows.dtype() != mx::bfloat16) {
    return false;
  }
  const int M = static_cast<int>(rows.shape(1));
  if (M < 2 || M > kMaxRows) return false;
  if (chunk_sizes.empty() || static_cast<int>(chunk_sizes.size()) > kMaxChunks) return false;
  int sum_cn = 0;
  for (int cn : chunk_sizes) {
    if (cn < 1 || cn > 4) return false;
    sum_cn += cn;
  }
  if (sum_cn != M) return false;

  cache->ensure_prepared();

  if (!native_kv) native_kv = std::make_shared<VaeNativeKvState>();
  if (!native_kv->active) {
    bool mlx_has_data = false;
    for (const auto& kv : mlx_kv) {
      if (kv.count > 0) {
        mlx_has_data = true;
        break;
      }
    }
    if (mlx_has_data) {
      sync_mlx_kv_to_native(mlx_kv, *native_kv);
    } else {
      native_kv->reset();
      native_kv->active = true;
    }
  }

  auto stream = mx::default_stream(mx::Device::cpu);
  auto outs = mx::array::make_arrays(
      {mx::Shape{1, M, 3528}}, {mx::float32},
      std::make_shared<VaeNativeDecoderFramesOp>(stream, cache, native_kv, chunk_sizes, abs_row0),
      {mx::contiguous(rows)});
  out_frames = std::move(outs[0]);
  return true;
}

bool vae_decoder_native_frames_direct(const std::shared_ptr<VaeNativeDecoderCache>& cache,
                                      const uint16_t* rows_bf16, int M,
                                      const int* chunk_sizes, int n_chunks,
                                      int64_t abs_row0,
                                      std::shared_ptr<VaeNativeKvState>& native_kv,
                                      float* out_frames_f32,
                                      bool use_dedicated_vae_team) {
  if (!cache || !cache->smopa_mode) return false;
  if (M < 2 || M > kMaxRows || n_chunks < 1 || n_chunks > kMaxChunks) return false;
  cache->ensure_prepared();
  if (!native_kv) native_kv = std::make_shared<VaeNativeKvState>();
  if (!native_kv->active) {
    native_kv->reset();
    native_kv->active = true;
  }
  cache->run_frames_smopa(rows_bf16, M, chunk_sizes, n_chunks, abs_row0, *native_kv,
                          out_frames_f32, use_dedicated_vae_team);
  return true;
}

#else  // !__ARM_FEATURE_SME2

struct VaeNativeDecoderCache {};
struct VaeNativeKvState {};

std::shared_ptr<VaeNativeDecoderCache> make_vae_native_decoder_cache(
    const VaeTrunk&, const mx::array&, const mx::array&, mx::Dtype) {
  return nullptr;
}
void reset_vae_native_kv(const std::shared_ptr<VaeNativeKvState>&) {}
void sync_vae_native_kv_to_mlx(const std::shared_ptr<VaeNativeKvState>&, std::vector<TrunkKV>&) {}
bool vae_decoder_native_spec_cpu(const std::shared_ptr<VaeNativeDecoderCache>&, const mx::array&,
                                 const std::vector<int>&, int64_t,
                                 std::shared_ptr<VaeNativeKvState>&, std::vector<TrunkKV>&,
                                 mx::array&) {
  return false;
}
bool vae_decoder_native_frames_cpu(const std::shared_ptr<VaeNativeDecoderCache>&, const mx::array&,
                                   const std::vector<int>&, int64_t,
                                   std::shared_ptr<VaeNativeKvState>&, std::vector<TrunkKV>&,
                                   mx::array&) {
  return false;
}
bool vae_decoder_native_frames_direct(const std::shared_ptr<VaeNativeDecoderCache>&,
                                      const uint16_t*, int, const int*, int, int64_t,
                                      std::shared_ptr<VaeNativeKvState>&, float*, bool) {
  return false;
}

#endif  // __ARM_FEATURE_SME2

#pragma clang diagnostic pop

}  // namespace fornace_voice

#endif  // FORNACE_VOICE_CPU_ONLY
