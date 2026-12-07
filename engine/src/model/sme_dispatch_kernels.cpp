// Dedicated SME / SME2 translation unit (-march=armv8.6-a+bf16+sme+sme2 on arm64).
// NEVER called unless fornace_voice::cpu_caps::has_sme() / has_sme2() returned true at runtime.

#include "model/sme_dispatch.h"

#ifdef FORNACE_VOICE_CPU_ONLY
#if defined(__ARM_FEATURE_SME2)
#define FORNACE_VOICE_SME_TYPES_DEFINED 1
#include "model/lm_prefill_sme.h"
#endif

#if defined(__ARM_FEATURE_SME)
#include "model/vae_matrix.h"
#endif

namespace fornace_voice::sme_bf16 {

void smopa_m16_x64_worker_dispatch(const int8_t* x_tile, const float* x_sc,
                                   const SmeInt8Matrix& mat, const float* bias,
                                   float* y, int y_stride, int M, bool add_in_place,
                                   std::atomic<int>& cursor) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME2)
  smopa_m16_x64_worker(x_tile, x_sc, mat, bias, y, y_stride, M, add_in_place, cursor);
#else
  (void)x_tile; (void)x_sc; (void)mat; (void)bias; (void)y; (void)y_stride;
  (void)M; (void)add_in_place; (void)cursor;
#endif
}

void smopa_proj_worker_dispatch(const int8_t* x_tiles, const float* x_sc,
                                const SmeInt8Matrix& mat, const float* bias,
                                float* y, int y_stride, int T, bool add_in_place,
                                std::atomic<int>& cursor) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME2)
  smopa_proj_worker(x_tiles, x_sc, mat, bias, y, y_stride, T, add_in_place, cursor);
#else
  (void)x_tiles; (void)x_sc; (void)mat; (void)bias; (void)y; (void)y_stride;
  (void)T; (void)add_in_place; (void)cursor;
#endif
}

void smopa_all_m_x32_dispatch(const int8_t* x_tiles, const float* x_sc,
                              const int8_t* wa, const int8_t* wb,
                              const float* w_sc, const float* bias,
                              float* y, int y_stride, int k4_cnt, int T,
                              bool add_in_place) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME2)
  smopa_all_m_x32(x_tiles, x_sc, wa, wb, w_sc, bias, y, y_stride, k4_cnt, T, add_in_place);
#else
  (void)x_tiles; (void)x_sc; (void)wa; (void)wb; (void)w_sc; (void)bias;
  (void)y; (void)y_stride; (void)k4_cnt; (void)T; (void)add_in_place;
#endif
}

void bfmopa_all_m_x32_dispatch(const uint16_t* x_tiles, const uint16_t* wa, const uint16_t* wb,
                               const float* bias, float* y, int y_stride, int k2_cnt, int T,
                               bool add_in_place) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME2)
  bfmopa_all_m_x32(reinterpret_cast<const __bf16*>(x_tiles),
                   reinterpret_cast<const __bf16*>(wa),
                   reinterpret_cast<const __bf16*>(wb),
                   bias, y, y_stride, k2_cnt, T, add_in_place);
#else
  (void)x_tiles; (void)wa; (void)wb; (void)bias; (void)y; (void)y_stride;
  (void)k2_cnt; (void)T; (void)add_in_place;
#endif
}

}  // namespace fornace_voice::sme_bf16

namespace fornace_voice::vae_matrix_dispatch {

void pack_weights(const uint16_t* w, uint16_t* dst, int k, int n) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME)
  fornace_voice::vae_matrix::pack_weights(w, dst, k, n);
#else
  (void)w; (void)dst; (void)k; (void)n;
#endif
}

void pack_rows(const uint16_t* x, uint16_t* dst, int m, int k) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME)
  fornace_voice::vae_matrix::pack_rows(x, dst, m, k);
#else
  (void)x; (void)dst; (void)m; (void)k;
#endif
}

void tile_ordered(const uint16_t* a, const uint16_t* w, const uint16_t* bias,
                  uint16_t* out, int rows, int k, int stride, int bias_stride) {
#if defined(FORNACE_VOICE_CPU_ONLY) && defined(__ARM_FEATURE_SME)
  fornace_voice::vae_matrix::tile<true>(a, w, bias, out, rows, k, stride, bias_stride);
#else
  (void)a; (void)w; (void)bias; (void)out; (void)rows; (void)k; (void)stride; (void)bias_stride;
#endif
}

}  // namespace fornace_voice::vae_matrix_dispatch
#endif  // FORNACE_VOICE_CPU_ONLY
