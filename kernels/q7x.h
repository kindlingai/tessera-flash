#pragma once
#include "common.h"

#define TF_Q7X_M1 0x13755EC1u
#define TF_Q7X_M2 0xF8D9B559u

TF_FN tf_u32 tf_q7x_umulhi(tf_u32 a, tf_u32 b) {
#if defined(__CUDA_ARCH__)
  return __umulhi(a, b);
#elif defined(__OPENCL_C_VERSION__)
  return mul_hi(a, b);
#elif defined(__METAL_VERSION__)
  return mulhi(a, b);
#else
  return (tf_u32)(((tf_u64)a * (tf_u64)b) >> 32);
#endif
}

TF_FN tf_u32 tf_q7x_pop6_swar(tf_u32 r) {
  tf_u32 s = (r & 0x09090909u) + ((r >> 1) & 0x09090909u) + ((r >> 2) & 0x09090909u);
  return (s + (s >> 3)) & 0x07070707u;
}

TF_FN tf_u32 tf_q7x_counts(tf_u32 x) {
  tf_u32 w1 = tf_q7x_umulhi(x, TF_Q7X_M1);
  tf_u32 w2 = tf_q7x_umulhi(x, TF_Q7X_M2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  tf_u32 c0 = (tf_u32)__popc(w1 & 0x3Fu);
  tf_u32 c1 = (tf_u32)__popc(w1 & 0x3F00u);
  tf_u32 c2 = (tf_u32)__popc(w2 & 0x3Fu);
  tf_u32 c3 = (tf_u32)__popc(w2 & 0x3F00u);
  return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  tf_u32 c0 = (tf_u32)__popc(w1 & 0x3Fu);
  tf_u32 c1 = (tf_u32)__popc(w1 & 0x3F00u);
  tf_u32 c2 = (tf_u32)__popc(w2 & 0x3Fu);
  tf_u32 c3 = (tf_u32)__popc(w2 & 0x3F00u);
  return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
#else
  tf_u32 r = (w1 & 0x00FFu) | ((w1 & 0xFF00u)) | ((w2 & 0x00FFu) << 16) | ((w2 & 0xFF00u) << 16);
  return tf_q7x_pop6_swar(r);
#endif
}

TF_FN float tf_q7x_dot4(tf_u32 c, float x0, float x1, float x2, float x3) {
  float v0 = (float)((int)(c & 7u) - 3);
  float v1 = (float)((int)((c >> 8) & 7u) - 3);
  float v2 = (float)((int)((c >> 16) & 7u) - 3);
  float v3 = (float)((int)((c >> 24) & 7u) - 3);
  return tf_fma(v0, x0, tf_fma(v1, x1, tf_fma(v2, x2, v3 * x3)));
}

TF_FN float tf_q7x_dot_seg(tf_u32 s0, tf_u32 k4, tf_u32 seg, TF_GLOBAL const float* x) {
  tf_u32 s = s0;
  tf_u32 mask = (k4 >= 32u) ? 0xFFFFFFFFu : ((1u << k4) - 1u);
  float acc = 0.0f;
  tf_u32 steps = seg >> 2;
  for (tf_u32 t = 0u; t < steps; t++) {
    tf_u32 st = s & 0xFFFFF000u;
    tf_u32 c = tf_q7x_counts(st);
    tf_u32 i = t << 2;
    acc += tf_q7x_dot4(c, x[i + 0u], x[i + 1u], x[i + 2u], x[i + 3u]);
    tf_u32 inp = ((t * 0x9E3779B9u) >> 16) & mask;
    s = (s << k4) | inp;
  }
  return acc;
}

TF_FN float tf_q7x_warp_sum(float v) {
#if defined(__METAL_VERSION__)
  return simd_sum(v);
#elif defined(__CUDA_ARCH__)
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  return v;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
  return v;
#else
  return v;
#endif
}
