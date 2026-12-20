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
