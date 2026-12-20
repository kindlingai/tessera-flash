#pragma once
#include "common.h"

TF_FN float tf_e2m1(tf_u32 q) {
  float s = (q & 8u) ? -1.0f : 1.0f;
  tf_u32 m = q & 7u;
  float v = 0.0f;
  if (m == 1u) v = 0.5f;
  else if (m == 2u) v = 1.0f;
  else if (m == 3u) v = 1.5f;
  else if (m == 4u) v = 2.0f;
  else if (m == 5u) v = 3.0f;
  else if (m == 6u) v = 4.0f;
  else if (m == 7u) v = 6.0f;
  return s * v;
}

TF_FN float tf_e4m3(tf_u32 q) {
  float s = (q & 128u) ? -1.0f : 1.0f;
  tf_u32 e = (q >> 3) & 15u;
  tf_u32 m = q & 7u;
  if (e == 0u) return s * ((float)m * 0.001953125f);
  if (e == 15u && m == 7u) return 0.0f;
  tf_u32 bits = ((e + 120u) << 23) | (m << 20);
  return s * tf_asf(bits);
}

TF_FN float tf_nvfp4_dot(TF_GLOBAL const tf_u8* w, TF_GLOBAL const tf_u8* sc, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0; b < n_blocks; b++) {
    float s = tf_e4m3((tf_u32)sc[b]);
    float blk = 0.0f;
    for (tf_u32 i = 0; i < 8u; i++) {
      tf_u32 byte = (tf_u32)w[b * 8u + i];
      blk = tf_fma(tf_e2m1(byte & 15u), x[b * 16u + i * 2u], blk);
      blk = tf_fma(tf_e2m1(byte >> 4), x[b * 16u + i * 2u + 1u], blk);
    }
    acc = tf_fma(blk, s, acc);
  }
  return acc;
}

#if !defined(__OPENCL_C_VERSION__)
TF_FN float tf_nvfp4_warp_sum(float v) {
#if defined(__METAL_VERSION__)
  return simd_sum(v);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
  return v;
#else
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
#endif
}

TF_FN float tf_nvfp4_grp16(TF_GLOBAL const tf_u8* gp, float v0x, float v0y, float v0z, float v0w,
                           float v1x, float v1y, float v1z, float v1w,
                           float v2x, float v2y, float v2z, float v2w,
                           float v3x, float v3y, float v3z, float v3w) {
  float ga = tf_fma(tf_e2m1((tf_u32)gp[1] & 15u), v0x, tf_fma(tf_e2m1((tf_u32)gp[1] >> 4), v0y, tf_fma(tf_e2m1((tf_u32)gp[2] & 15u), v0z, tf_e2m1((tf_u32)gp[2] >> 4) * v0w)));
  ga += tf_fma(tf_e2m1((tf_u32)gp[3] & 15u), v1x, tf_fma(tf_e2m1((tf_u32)gp[3] >> 4), v1y, tf_fma(tf_e2m1((tf_u32)gp[4] & 15u), v1z, tf_e2m1((tf_u32)gp[4] >> 4) * v1w)));
  ga += tf_fma(tf_e2m1((tf_u32)gp[5] & 15u), v2x, tf_fma(tf_e2m1((tf_u32)gp[5] >> 4), v2y, tf_fma(tf_e2m1((tf_u32)gp[6] & 15u), v2z, tf_e2m1((tf_u32)gp[6] >> 4) * v2w)));
  ga += tf_fma(tf_e2m1((tf_u32)gp[7] & 15u), v3x, tf_fma(tf_e2m1((tf_u32)gp[7] >> 4), v3y, tf_fma(tf_e2m1((tf_u32)gp[8] & 15u), v3z, tf_e2m1((tf_u32)gp[8] >> 4) * v3w)));
  return ga;
}
#endif
