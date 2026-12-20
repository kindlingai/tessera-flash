#pragma once
#include "common.h"

TF_FN tf_u32 tf_fitq_k_syav(tf_u32 t) {
  tf_u32 p = t & 3u;
  if (p == 0u) return 0x229C08B7u;
  if (p == 1u) return 0x1721C301u;
  if (p == 2u) return 0x1CBE79B1u;
  return 0xEF93FDEDu;
}

TF_FN tf_u32 tf_fitq_k0(tf_u32 t) {
  tf_u32 p = t & 3u;
  if (p == 0u) return 0xA4B0A0D3u;
  if (p == 1u) return 0x56A38BFBu;
  if (p == 2u) return 0x67BC822Du;
  return 0xED744423u;
}

TF_FN tf_u32 tf_fitq_k1(tf_u32 t) {
  tf_u32 p = t & 3u;
  if (p == 0u) return 0xCA260199u;
  if (p == 1u) return 0xE0A3BAE7u;
  if (p == 2u) return 0x30541CA5u;
  return 0x6764AA37u;
}

TF_FN tf_u32 tf_fitq_nib2(tf_u32 a, tf_u32 v) {
  tf_u32 s = 8u * v;
  return ((a >> s) & 15u) + ((a >> (s + 4u)) & 15u);
}

TF_FN float tf_fitq_syav_seg(tf_u32 seed, tf_u32 kc, tf_u32 seg, float unit, TF_GLOBAL const float* x) {
  tf_u32 s = seed, w = 0u, nb = 0u;
  tf_u64 buf = 0u;
  tf_u32 mask = (1u << kc) - 1u;
  float acc = 0.0f;
  for (tf_u32 t = 0u; t < seg / 4u; t++) {
    if (nb < kc) {
      buf |= (tf_u64)(seed * 0x85EBCA6Bu + w * 0xC2B2AE35u) << nb;
      nb += 32u;
      w++;
    }
    tf_u32 in = (tf_u32)buf & mask;
    buf >>= kc;
    nb -= kc;
    s = (s << kc) | in;
    tf_u32 r1 = s * tf_fitq_k_syav(t);
    tf_u32 r = (r1 & 0x87878787u) * 0x11u + r1;
    acc = tf_fma(((float)(r & 255u) - 126.35546875f) * unit, x[t * 4u], acc);
    acc = tf_fma(((float)((r >> 8) & 255u) - 126.35546875f) * unit, x[t * 4u + 1u], acc);
    acc = tf_fma(((float)((r >> 16) & 255u) - 126.35546875f) * unit, x[t * 4u + 2u], acc);
    acc = tf_fma(((float)(r >> 24) - 126.35546875f) * unit, x[t * 4u + 3u], acc);
  }
  return acc;
}

TF_FN float tf_fitq_split_seg(tf_u32 seed, tf_u32 fbits, tf_u32 cscale, tf_u32 fscale, float centre, tf_u32 seg, float unit, TF_GLOBAL const float* x) {
  tf_u32 s = seed, w = 0u, nb = 0u;
  tf_u64 buf = 0u;
  tf_u32 bstep = 8u + 4u * fbits;
  tf_u32 bmask = (1u << bstep) - 1u;
  tf_u32 fmask = (1u << fbits) - 1u;
  float acc = 0.0f;
  for (tf_u32 t = 0u; t < seg / 4u; t++) {
    if (nb < bstep) {
      buf |= (tf_u64)(seed * 0x85EBCA6Bu + w * 0xC2B2AE35u) << nb;
      nb += 32u;
      w++;
    }
    tf_u32 in = (tf_u32)buf & bmask;
    buf >>= bstep;
    nb -= bstep;
    tf_u32 fine = in & ((1u << (4u * fbits)) - 1u);
    tf_u32 c = in >> (4u * fbits);
    s = (s << 8u) | c;
    tf_u32 a0 = s * tf_fitq_k0(t);
    tf_u32 a1 = s * tf_fitq_k1(t);
    tf_u32 q0 = cscale * (tf_fitq_nib2(a0, 0u) + (a1 & 15u)) + fscale * (fine & fmask);
    tf_u32 q1 = cscale * (tf_fitq_nib2(a0, 1u) + ((a1 >> 8) & 15u)) + fscale * ((fine >> fbits) & fmask);
    tf_u32 q2 = cscale * (tf_fitq_nib2(a0, 2u) + ((a1 >> 16) & 15u)) + fscale * ((fine >> (2u * fbits)) & fmask);
    tf_u32 q3 = cscale * (tf_fitq_nib2(a0, 3u) + (a1 >> 24)) + fscale * ((fine >> (3u * fbits)) & fmask);
    acc = tf_fma(((float)(q0 & 255u) - centre) * unit, x[t * 4u], acc);
    acc = tf_fma(((float)(q1 & 255u) - centre) * unit, x[t * 4u + 1u], acc);
    acc = tf_fma(((float)(q2 & 255u) - centre) * unit, x[t * 4u + 2u], acc);
    acc = tf_fma(((float)(q3 & 255u) - centre) * unit, x[t * 4u + 3u], acc);
  }
  return acc;
}
