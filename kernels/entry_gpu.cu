#include "nvfp4.h"
#include "fp8.h"
#include "pmul1.h"
#include "fitq.h"
#include "gguf.h"
#include "q7x.h"
#include "q7x_pf.h"

TF_KERNEL k_nvfp4(
  const tf_u8* w,
  const tf_u8* sc,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_nvfp4_dot(w, sc, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_nvfp4_gemv_cpw4(
  const float4* x4,
  const tf_u8* w,
  const float* bias,
  const float* res,
  float* y,
  tf_u32 n,
  tf_u32 k,
  int mode
) {
  tf_u32 lane = threadIdx.x & 31u;
  tf_u32 warp = threadIdx.x >> 5;
  tf_u32 warps = blockDim.x >> 5;
  tf_u64 col0 = ((tf_u64)blockIdx.x * (tf_u64)warps + (tf_u64)warp) * 4ull;
  if (col0 >= n) return;
  tf_u32 groups = k >> 4;
  tf_u64 rstride = (tf_u64)groups * 9ull;
  const tf_u8* base = w + 4 + col0 * rstride;
  float head = *reinterpret_cast<const float*>(w);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (tf_u32 g = lane; g < groups; g += 32u) {
    float4 v0 = x4[g * 4u + 0u];
    float4 v1 = x4[g * 4u + 1u];
    float4 v2 = x4[g * 4u + 2u];
    float4 v3 = x4[g * 4u + 3u];
    if (col0 + 0ull < n) {
      const tf_u8* gp = base + (tf_u64)g * 9ull;
      acc0 = tf_fma(tf_nvfp4_grp16(gp, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w), tf_e4m3((tf_u32)gp[0]), acc0);
    }
    if (col0 + 1ull < n) {
      const tf_u8* gp = base + rstride + (tf_u64)g * 9ull;
      acc1 = tf_fma(tf_nvfp4_grp16(gp, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w), tf_e4m3((tf_u32)gp[0]), acc1);
    }
    if (col0 + 2ull < n) {
      const tf_u8* gp = base + 2ull * rstride + (tf_u64)g * 9ull;
      acc2 = tf_fma(tf_nvfp4_grp16(gp, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w), tf_e4m3((tf_u32)gp[0]), acc2);
    }
    if (col0 + 3ull < n) {
      const tf_u8* gp = base + 3ull * rstride + (tf_u64)g * 9ull;
      acc3 = tf_fma(tf_nvfp4_grp16(gp, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w), tf_e4m3((tf_u32)gp[0]), acc3);
    }
  }
  acc0 = tf_nvfp4_warp_sum(acc0);
  acc1 = tf_nvfp4_warp_sum(acc1);
  acc2 = tf_nvfp4_warp_sum(acc2);
  acc3 = tf_nvfp4_warp_sum(acc3);
  if (lane == 0u) {
    if (col0 + 0ull < n) y[col0 + 0ull] = tf_epilogue_apply(acc0, head, bias[col0 + 0ull], res[col0 + 0ull], mode);
    if (col0 + 1ull < n) y[col0 + 1ull] = tf_epilogue_apply(acc1, head, bias[col0 + 1ull], res[col0 + 1ull], mode);
    if (col0 + 2ull < n) y[col0 + 2ull] = tf_epilogue_apply(acc2, head, bias[col0 + 2ull], res[col0 + 2ull], mode);
    if (col0 + 3ull < n) y[col0 + 3ull] = tf_epilogue_apply(acc3, head, bias[col0 + 3ull], res[col0 + 3ull], mode);
  }
}

TF_KERNEL k_fp8(
  const tf_u8* w,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_elems,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fp8_dot(w, x, n_elems, scale);
  out[tid] = tf_epilogue_apply(y, 1.0f, bias[tid], res[tid], mode);
}

TF_KERNEL k_pmul1_dot(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 K,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_pmul1_dot_seg(tid * 0x9E3779B9u, K, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_pmul1_swar(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 K,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_pmul1_swar_seg(tid * 0x9E3779B9u, K, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_pmulf4_dot(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_pmulf4_dot_seg(tid * 0x9E3779B9u, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fitq_t2(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 kc,
  tf_u32 seg,
  float unit,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fitq_syav_seg(tid * 0x9E3779B9u, kc, seg, unit, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fitq_t4(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 seg,
  float unit,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 2u, 1u, 4u, 28.5f, seg, unit, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fitq_t5(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 seg,
  float unit,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 3u, 4u, 7u, 114.5f, seg, unit, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fitq_t6(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 seg,
  float unit,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 4u, 4u, 3u, 112.5f, seg, unit, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q4_0(
  const tf_u8* blk,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q4_0_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q8_0(
  const tf_u8* blk,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q8_0_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_iq4_nl(
  const tf_u8* blk,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_iq4_nl_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q4_k(
  const tf_u8* blk,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q4_k_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q6_k(
  const tf_u8* blk,
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q6_k_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_q7x(
  const float* x,
  const float* bias,
  const float* res,
  float* out,
  tf_u32 k4,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_q7x_dot_seg(tid * 0x9E3779B9u, k4, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_q7x_gemv_cpw4(
  const float4* x4,
  const tf_u32* w,
  const float* bias,
  const float* res,
  float* y,
  tf_u32 n,
  tf_u32 k,
  tf_u32 k4,
  float scale,
  int mode
) {
  tf_u32 lane = threadIdx.x & 31u;
  tf_u32 warp = threadIdx.x >> 5;
  tf_u32 warps = blockDim.x >> 5;
  tf_u64 col0 = ((tf_u64)blockIdx.x * (tf_u64)warps + (tf_u64)warp) * 4ull;
  if (col0 >= n) return;
  tf_u32 ring = 64u * k4;
  tf_u32 tw = 2u * k4;
  tf_u32 nt = k >> 6;
  tf_u64 rstride = (tf_u64)nt * (tf_u64)tw;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (tf_u32 t = lane >> 4; t < nt; t += 2u) {
    tf_u32 s = lane & 15u;
    tf_u32 b0 = (k4 * (s + 1u) + ring - 20u) % ring;
    tf_u32 i0 = b0 >> 5;
    tf_u32 i1 = (i0 + 1u == tw) ? 0u : (i0 + 1u);
    tf_u32 sh = b0 & 31u;
    float4 xv = x4[(t << 4) + s];
    if (col0 + 0ull < n) {
      const tf_u32* tp = w + (col0 + 0ull) * rstride + (tf_u64)t * (tf_u64)tw;
      tf_u32 a = tp[i0], b = tp[i1];
      tf_u32 win = (sh == 0u) ? a : ((a << sh) | (b >> (32u - sh)));
      acc0 += tf_q7x_dot4(tf_q7x_counts(win & 0xFFFFF000u), xv.x, xv.y, xv.z, xv.w);
    }
    if (col0 + 1ull < n) {
      const tf_u32* tp = w + (col0 + 1ull) * rstride + (tf_u64)t * (tf_u64)tw;
      tf_u32 a = tp[i0], b = tp[i1];
      tf_u32 win = (sh == 0u) ? a : ((a << sh) | (b >> (32u - sh)));
      acc1 += tf_q7x_dot4(tf_q7x_counts(win & 0xFFFFF000u), xv.x, xv.y, xv.z, xv.w);
    }
    if (col0 + 2ull < n) {
      const tf_u32* tp = w + (col0 + 2ull) * rstride + (tf_u64)t * (tf_u64)tw;
      tf_u32 a = tp[i0], b = tp[i1];
      tf_u32 win = (sh == 0u) ? a : ((a << sh) | (b >> (32u - sh)));
      acc2 += tf_q7x_dot4(tf_q7x_counts(win & 0xFFFFF000u), xv.x, xv.y, xv.z, xv.w);
    }
    if (col0 + 3ull < n) {
      const tf_u32* tp = w + (col0 + 3ull) * rstride + (tf_u64)t * (tf_u64)tw;
      tf_u32 a = tp[i0], b = tp[i1];
      tf_u32 win = (sh == 0u) ? a : ((a << sh) | (b >> (32u - sh)));
      acc3 += tf_q7x_dot4(tf_q7x_counts(win & 0xFFFFF000u), xv.x, xv.y, xv.z, xv.w);
    }
  }
  acc0 = tf_q7x_warp_sum(acc0);
  acc1 = tf_q7x_warp_sum(acc1);
  acc2 = tf_q7x_warp_sum(acc2);
  acc3 = tf_q7x_warp_sum(acc3);
  if (lane == 0u) {
    if (col0 + 0ull < n) y[col0 + 0ull] = tf_epilogue_apply(acc0, scale, bias[col0 + 0ull], res[col0 + 0ull], mode);
    if (col0 + 1ull < n) y[col0 + 1ull] = tf_epilogue_apply(acc1, scale, bias[col0 + 1ull], res[col0 + 1ull], mode);
    if (col0 + 2ull < n) y[col0 + 2ull] = tf_epilogue_apply(acc2, scale, bias[col0 + 2ull], res[col0 + 2ull], mode);
    if (col0 + 3ull < n) y[col0 + 3ull] = tf_epilogue_apply(acc3, scale, bias[col0 + 3ull], res[col0 + 3ull], mode);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)

template <tf_u32 K4, tf_u32 NT, bool MXF4>
TF_FN void tf_q7x_pf_run(const tf_u32* w_g, const tf_u32* b_g, float* out, tf_u32 nblk) {
  constexpr tf_u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
  constexpr tf_u32 BSZ = MXF4 ? 136u : 264u;
  __shared__ tf_u32 wtiles[64u * TW];
  __shared__ tf_u32 btab[NT * BSZ];
  tf_u32 tid = threadIdx.x, lane = tid & 31u, j = tid >> 5u;
  for (tf_u32 i = tid; i < 64u * TW; i += blockDim.x) wtiles[i] = w_g[i];
  for (tf_u32 i = tid; i < NT * BSZ; i += blockDim.x) btab[i] = b_g[i];
  __syncthreads();
  tf_u32 ring = 64u * K4;
  tf_u32 b0 = (K4 * (2u * lane + 1u) + ring - 20u) % ring;
  tf_u32 i0 = b0 >> 5u, i1 = (i0 + 1u == TW) ? 0u : (i0 + 1u), sh = b0 & 31u;
  float acc[NT][4];
#pragma unroll
  for (tf_u32 t = 0u; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  tf_u32 sb4[NQ];
#pragma unroll
  for (tf_u32 q = 0u; q < NQ; q++) sb4[q] = 0x7F7F7F7Fu;
  for (tf_u32 blk = 0u; blk < nblk; blk++) {
    if constexpr (MXF4) tf_q7x_blk_mxf4<K4, NT>(wtiles, btab, j, lane, i0, i1, sh, sb4, acc);
    else tf_q7x_blk_mxf8_pw<K4, NT>(wtiles, btab, j, lane, i0, i1, sh, sb4, acc);
  }
  if (lane == 0u) out[(tf_u64)blockIdx.x * 8ull + (tf_u64)j] = acc[0][0] + acc[NT - 1u][3];
}

TF_KERNEL k_q7x_pf_k3_mxf8_bm64(const tf_u32* w, const tf_u32* b, float* o, tf_u32 n) {
  tf_q7x_pf_run<3u, 8u, false>(w, b, o, n);
}

TF_KERNEL k_q7x_pf_k4_mxf8_bm64(const tf_u32* w, const tf_u32* b, float* o, tf_u32 n) {
  tf_q7x_pf_run<4u, 8u, false>(w, b, o, n);
}

TF_KERNEL k_q7x_pf_k4_mxf8_bm128(const tf_u32* w, const tf_u32* b, float* o, tf_u32 n) {
  tf_q7x_pf_run<4u, 16u, false>(w, b, o, n);
}

TF_KERNEL k_q7x_pf_k5_mxf8_bm64(const tf_u32* w, const tf_u32* b, float* o, tf_u32 n) {
  tf_q7x_pf_run<5u, 8u, false>(w, b, o, n);
}

TF_KERNEL k_q7x_pf_k4_mxf4_bm64(const tf_u32* w, const tf_u32* b, float* o, tf_u32 n) {
  tf_q7x_pf_run<4u, 8u, true>(w, b, o, n);
}

#endif
