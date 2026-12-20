#pragma once
#include "common.h"

TF_FN tf_u32 tf_bsum_plain(tf_u32 x) {
  return (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
}

TF_FN tf_u32 tf_bsum_swar(tf_u32 x) {
  tf_u32 p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  return (p * 0x00010001u) >> 16;
}

TF_FN float tf_pmul_iv(tf_u32 n) {
  return tf_fma(tf_h2f(0x6400u | n), 0.0074672699f, -10.5703125f);
}

TF_FN tf_u32 tf_pmul_win(tf_u32 s, tf_u32 in, tf_u32 B, tf_u32 mask) {
  return ((s << B) | in) & mask;
}

TF_FN float tf_pmul1_dot_seg(tf_u32 seed, tf_u32 K, tf_u32 seg, TF_GLOBAL const float* x) {
  tf_u32 B = 2u * K;
  tf_u32 s = seed, w = 0u, nb = 0u;
  tf_u64 buf = 0u;
  float acc = 0.0f;
  for (tf_u32 t = 0u; t < seg / 2u; t++) {
    if (nb < B) {
      buf |= (tf_u64)(seed * 0x85EBCA6Bu + w * 0xC2B2AE35u) << nb;
      nb += 32u;
      w++;
    }
    tf_u32 in = (tf_u32)buf & ((1u << B) - 1u);
    buf >>= B;
    nb -= B;
    s = tf_pmul_win(s, in, B, 0xFFFFFu);
    tf_u32 x1 = s * 0x13755EC1u, x2 = s * 0xF8D9B559u;
    float v0 = tf_pmul_iv(tf_dot4u((x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u)));
    float v1 = tf_pmul_iv(tf_dot4u((x1 & 0xFFFF0000u) | (x2 & 0x0000FFFFu)));
    acc = tf_fma(v0, x[t * 2u], acc);
    acc = tf_fma(v1, x[t * 2u + 1u], acc);
  }
  return acc;
}

TF_FN float tf_pmul1_swar_seg(tf_u32 seed, tf_u32 K, tf_u32 seg, TF_GLOBAL const float* x) {
  tf_u32 B = 2u * K;
  tf_u32 s = seed, w = 0u, nb = 0u;
  tf_u64 buf = 0u;
  float acc = 0.0f;
  for (tf_u32 t = 0u; t < seg / 2u; t++) {
    if (nb < B) {
      buf |= (tf_u64)(seed * 0x85EBCA6Bu + w * 0xC2B2AE35u) << nb;
      nb += 32u;
      w++;
    }
    tf_u32 in = (tf_u32)buf & ((1u << B) - 1u);
    buf >>= B;
    nb -= B;
    s = tf_pmul_win(s, in, B, 0xFFFFFu);
    tf_u32 x1 = s * 0x13755EC1u, x2 = s * 0xF8D9B559u;
    float v0 = tf_pmul_iv(tf_bsum_swar((x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u)));
    float v1 = tf_pmul_iv(tf_bsum_swar((x1 & 0xFFFF0000u) | (x2 & 0x0000FFFFu)));
    acc = tf_fma(v0, x[t * 2u], acc);
    acc = tf_fma(v1, x[t * 2u + 1u], acc);
  }
  return acc;
}

TF_FN float tf_pmulf4_dot_seg(tf_u32 seed, tf_u32 seg, TF_GLOBAL const float* x) {
  const tf_u32 A = 302u, m = 3u, base = 0x4B400000u - 4080u - A * m;
  tf_u32 s = seed, w = 0u, nb = 0u;
  tf_u64 buf = 0u;
  float acc = 0.0f;
  for (tf_u32 t = 0u; t < seg / 2u; t++) {
    if (nb < 8u) {
      buf |= (tf_u64)(seed * 0x85EBCA6Bu + w * 0xC2B2AE35u) << nb;
      nb += 32u;
      w++;
    }
    tf_u32 in = (tf_u32)buf & 0xFFu;
    buf >>= 8u;
    nb -= 8u;
    s = tf_pmul_win(s, in >> 4, 4u, 0x3FFFFFu);
    tf_u32 x1 = s * 0x13755EC1u, x2 = s * 0xF8D9B559u;
    float v0 = tf_fma(tf_asf(tf_dot4x8u((x1 & 0x0000FFFFu) | (x2 & 0xFFFF0000u), base + 2u * A * (in & m))), 0.00084590912f, -12582912.0f * 0.00084590912f);
    float v1 = tf_fma(tf_asf(tf_dot4x8u((x1 & 0xFFFF0000u) | (x2 & 0x0000FFFFu), base + 2u * A * ((in >> 2) & m))), 0.00084590912f, -12582912.0f * 0.00084590912f);
    acc = tf_fma(v0, x[t * 2u], acc);
    acc = tf_fma(v1, x[t * 2u + 1u], acc);
  }
  return acc;
}
