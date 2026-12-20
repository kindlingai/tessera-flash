#pragma once
#include "common.h"

TF_FN tf_u32 tf_rd_u16(TF_GLOBAL const tf_u8* p) {
  return (tf_u32)p[0] | ((tf_u32)p[1] << 8);
}

TF_FN float tf_iq4nl_lut(tf_u32 i) {
  if (i == 0u) return -127.0f;
  if (i == 1u) return -104.0f;
  if (i == 2u) return -83.0f;
  if (i == 3u) return -65.0f;
  if (i == 4u) return -49.0f;
  if (i == 5u) return -35.0f;
  if (i == 6u) return -22.0f;
  if (i == 7u) return -10.0f;
  if (i == 8u) return 1.0f;
  if (i == 9u) return 13.0f;
  if (i == 10u) return 25.0f;
  if (i == 11u) return 38.0f;
  if (i == 12u) return 53.0f;
  if (i == 13u) return 69.0f;
  if (i == 14u) return 89.0f;
  return 113.0f;
}

TF_FN float tf_gguf_q4_0_dot(TF_GLOBAL const tf_u8* blk, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0u; b < n_blocks; b++) {
    TF_GLOBAL const tf_u8* p = blk + b * 18u;
    float d = tf_h2f(tf_rd_u16(p));
    float s = 0.0f;
    for (tf_u32 i = 0u; i < 16u; i++) {
      tf_u32 q = (tf_u32)p[2u + i];
      s = tf_fma((float)((int)(q & 15u) - 8), x[b * 32u + i], s);
      s = tf_fma((float)((int)(q >> 4) - 8), x[b * 32u + i + 16u], s);
    }
    acc = tf_fma(s, d, acc);
  }
  return acc;
}

TF_FN float tf_gguf_q8_0_dot(TF_GLOBAL const tf_u8* blk, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0u; b < n_blocks; b++) {
    TF_GLOBAL const tf_u8* p = blk + b * 34u;
    float d = tf_h2f(tf_rd_u16(p));
    float s = 0.0f;
    for (tf_u32 i = 0u; i < 32u; i++) {
      s = tf_fma((float)(tf_i8)p[2u + i], x[b * 32u + i], s);
    }
    acc = tf_fma(s, d, acc);
  }
  return acc;
}

TF_FN float tf_gguf_iq4_nl_dot(TF_GLOBAL const tf_u8* blk, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0u; b < n_blocks; b++) {
    TF_GLOBAL const tf_u8* p = blk + b * 18u;
    float d = tf_h2f(tf_rd_u16(p));
    float s = 0.0f;
    for (tf_u32 i = 0u; i < 16u; i++) {
      tf_u32 q = (tf_u32)p[2u + i];
      s = tf_fma(tf_iq4nl_lut(q & 15u), x[b * 32u + i], s);
      s = tf_fma(tf_iq4nl_lut(q >> 4), x[b * 32u + i + 16u], s);
    }
    acc = tf_fma(s, d, acc);
  }
  return acc;
}

TF_FN void tf_k4_scale_min(tf_u32 j, TF_GLOBAL const tf_u8* q, TF_PRIV tf_u32* sc, TF_PRIV tf_u32* m) {
  if (j < 4u) {
    *sc = (tf_u32)(q[j] & 63u);
    *m = (tf_u32)(q[j + 4u] & 63u);
  } else {
    *sc = (tf_u32)((q[j + 4u] & 15u) | ((q[j - 4u] >> 6) << 4));
    *m = (tf_u32)((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
  }
}

TF_FN float tf_gguf_q4_k_dot(TF_GLOBAL const tf_u8* blk, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0u; b < n_blocks; b++) {
    TF_GLOBAL const tf_u8* p = blk + b * 144u;
    float d = tf_h2f(tf_rd_u16(p));
    float dmin = tf_h2f(tf_rd_u16(p + 2u));
    TF_GLOBAL const tf_u8* scales = p + 4u;
    TF_GLOBAL const tf_u8* qs = p + 16u;
    tf_u32 is = 0u;
    for (tf_u32 j = 0u; j < 256u; j += 64u) {
      tf_u32 sc1, m1, sc2, m2;
      tf_k4_scale_min(is, scales, &sc1, &m1);
      tf_k4_scale_min(is + 1u, scales, &sc2, &m2);
      float d1 = d * (float)sc1, mm1 = dmin * (float)m1;
      float d2 = d * (float)sc2, mm2 = dmin * (float)m2;
      for (tf_u32 l = 0u; l < 32u; l++) {
        tf_u32 q = (tf_u32)qs[j / 2u + l];
        acc = tf_fma(d1 * (float)(q & 15u) - mm1, x[b * 256u + j + l], acc);
        acc = tf_fma(d2 * (float)(q >> 4) - mm2, x[b * 256u + j + 32u + l], acc);
      }
      is += 2u;
    }
  }
  return acc;
}

TF_FN float tf_gguf_q6_k_dot(TF_GLOBAL const tf_u8* blk, TF_GLOBAL const float* x, tf_u32 n_blocks) {
  float acc = 0.0f;
  for (tf_u32 b = 0u; b < n_blocks; b++) {
    TF_GLOBAL const tf_u8* p = blk + b * 210u;
    TF_GLOBAL const tf_u8* ql = p;
    TF_GLOBAL const tf_u8* qh = p + 128u;
    TF_GLOBAL const tf_u8* sc = p + 192u;
    float d = tf_h2f(tf_rd_u16(p + 208u));
    for (tf_u32 n = 0u; n < 2u; n++) {
      TF_GLOBAL const tf_u8* qlp = ql + n * 64u;
      TF_GLOBAL const tf_u8* qhp = qh + n * 32u;
      TF_GLOBAL const tf_u8* scp = sc + n * 8u;
      for (tf_u32 l = 0u; l < 32u; l++) {
        tf_u32 is = l / 16u;
        int q1 = (int)((qlp[l] & 15u) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((qlp[l + 32u] & 15u) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((qlp[l + 32u] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
        tf_u32 xo = b * 256u + n * 128u + l;
        acc = tf_fma(d * (float)(tf_i8)scp[is] * (float)q1, x[xo], acc);
        acc = tf_fma(d * (float)(tf_i8)scp[is + 2u] * (float)q2, x[xo + 32u], acc);
        acc = tf_fma(d * (float)(tf_i8)scp[is + 4u] * (float)q3, x[xo + 64u], acc);
        acc = tf_fma(d * (float)(tf_i8)scp[is + 6u] * (float)q4, x[xo + 96u], acc);
      }
    }
  }
  return acc;
}
