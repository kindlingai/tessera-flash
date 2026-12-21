#pragma once
#include "q7x.h"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_SPECIFIC__)

TF_FN tf_u32 tf_q7x_prmt(tf_u32 a, tf_u32 b, tf_u32 sel) {
  tf_u32 r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

TF_FN tf_u32 tf_q7x_shfl(tf_u32 hi, tf_u32 lo, tf_u32 sh) {
  tf_u32 r;
  asm("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lo), "r"(hi), "r"(sh));
  return r;
}

TF_FN tf_u32 tf_q7x_swar3(tf_u32 x) {
  tf_u32 w1 = __umulhi(x, TF_Q7X_M1);
  tf_u32 w2 = __umulhi(x, TF_Q7X_M2);
  tf_u32 r = tf_q7x_prmt(w1, w2, 0x5410u);
  tf_u32 s = (r & 0x09090909u) + ((r >> 1u) & 0x09090909u) + ((r >> 2u) & 0x09090909u);
  return (s + (s >> 3u)) & 0x07070707u;
}

TF_FN tf_u32 tf_q7x_pack_e4m3(tf_u32 c) {
  tf_u32 t = c | (c >> 4u);
  return tf_q7x_prmt(0x00B8C0C4u, 0x00444038u, tf_q7x_prmt(t, 0u, 0x4420u));
}

TF_FN tf_u32 tf_q7x_dec_e4m3_swar(tf_u32 x) {
  return tf_q7x_pack_e4m3(tf_q7x_swar3(x));
}

TF_FN tf_u32 tf_q7x_dec_e4m3_popc(tf_u32 x) {
  tf_u32 w1 = __umulhi(x, TF_Q7X_M1);
  tf_u32 w2 = __umulhi(x, TF_Q7X_M2);
  tf_u32 c = (tf_u32)__popc(w1 & 0x3Fu) | ((tf_u32)__popc(w1 & 0x3F00u) << 8u) |
             ((tf_u32)__popc(w2 & 0x3Fu) << 16u) | ((tf_u32)__popc(w2 & 0x3F00u) << 24u);
  return tf_q7x_pack_e4m3(c);
}

TF_FN tf_u32 tf_q7x_pack_e2m1(tf_u32 c0, tf_u32 c1) {
  const tf_u32 tbl = 0x05420ACDu;
  tf_u32 r = 0u;
  r |= ((tbl >> ((c0 & 7u) << 2)) & 0xFu);
  r |= ((tbl >> (((c0 >> 8) & 7u) << 2)) & 0xFu) << 4;
  r |= ((tbl >> (((c0 >> 16) & 7u) << 2)) & 0xFu) << 8;
  r |= ((tbl >> (((c0 >> 24) & 7u) << 2)) & 0xFu) << 12;
  r |= ((tbl >> ((c1 & 7u) << 2)) & 0xFu) << 16;
  r |= ((tbl >> (((c1 >> 8) & 7u) << 2)) & 0xFu) << 20;
  r |= ((tbl >> (((c1 >> 16) & 7u) << 2)) & 0xFu) << 24;
  r |= ((tbl >> (((c1 >> 24) & 7u) << 2)) & 0xFu) << 28;
  return r;
}

TF_FN void tf_mma_mxf8(float d[4], const tf_u32 a[4], const tf_u32 b[2],
                       tf_u32 sa, tf_u32 sb, tf_u16 bid, tf_u16 tid) {
  tf_u16 z = 0u;
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bid), "h"(tid));
}

TF_FN void tf_mma_mxf4(float d[4], const tf_u32 a[4], const tf_u32 b[2],
                       tf_u32 sa, tf_u32 sb, tf_u16 bid, tf_u16 tid) {
  tf_u16 z = 0u;
  asm("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
        "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(bid), "h"(tid));
}

template <tf_u32 K4, tf_u32 NT>
TF_FN void tf_q7x_blk_mxf8_pw(const tf_u32* wtiles, const tf_u32* btab, tf_u32 j, tf_u32 lane,
                              tf_u32 i0, tf_u32 i1, tf_u32 sh, const tf_u32* sb4, float acc[NT][4]) {
  constexpr tf_u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
  constexpr tf_u32 S_MUL = (NT == 16u) ? 2u : 1u;
  tf_u32 fa[4];
  {
    tf_u32 hi = tf_q7x_shfl(wtiles[j * TW + i1], wtiles[j * TW + i0], sh);
    fa[0] = tf_q7x_dec_e4m3_popc(hi & 0xFFFFF000u);
    fa[1] = tf_q7x_dec_e4m3_swar((hi << K4) & 0xFFFFF000u);
  }
  {
    tf_u32 hi = tf_q7x_shfl(wtiles[(8u + j) * TW + i1], wtiles[(8u + j) * TW + i0], sh);
    fa[2] = tf_q7x_dec_e4m3_popc(hi & 0xFFFFF000u);
    fa[3] = tf_q7x_dec_e4m3_swar((hi << K4) & 0xFFFFF000u);
  }
#pragma unroll
  for (tf_u32 p = 0u; p < 4u; p++) {
    tf_u32 fa_n[4], a0 = 0u, b0w = 0u, hi0 = 0u;
    const tf_u32* tw0 = wtiles + (((p + 1u) * 2u) * 8u + j) * TW;
    const tf_u32* tw1 = tw0 + 8u * TW;
    tf_u32 step = 0u;
#pragma unroll
    for (tf_u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
      for (tf_u32 q = 0u; q < NQ; q++) {
        tf_u32 ti = (q << 2u) + t_i;
        uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * 264u + p * 64u + (lane << 1u));
        tf_u32 fb[2] = {b2.x, b2.y};
        tf_mma_mxf8(acc[ti], fa, fb, 127u, sb4[q], (tf_u16)p, (tf_u16)t_i);
        if (p < 3u) {
          if (step == 0u) { a0 = tw0[i0]; b0w = tw0[i1]; }
          if (step == 1u * S_MUL) hi0 = tf_q7x_shfl(b0w, a0, sh);
          if (step == 2u * S_MUL) fa_n[0] = tf_q7x_dec_e4m3_popc(hi0 & 0xFFFFF000u);
          if (step == 3u * S_MUL) { fa_n[1] = tf_q7x_dec_e4m3_swar((hi0 << K4) & 0xFFFFF000u); a0 = tw1[i0]; b0w = tw1[i1]; }
          if (step == 4u * S_MUL) hi0 = tf_q7x_shfl(b0w, a0, sh);
          if (step == 5u * S_MUL) fa_n[2] = tf_q7x_dec_e4m3_popc(hi0 & 0xFFFFF000u);
          if (step == 6u * S_MUL) fa_n[3] = tf_q7x_dec_e4m3_swar((hi0 << K4) & 0xFFFFF000u);
        }
        step++;
      }
    }
    if (p < 3u) { fa[0] = fa_n[0]; fa[1] = fa_n[1]; fa[2] = fa_n[2]; fa[3] = fa_n[3]; }
  }
}

template <tf_u32 K4, tf_u32 NT>
TF_FN void tf_q7x_blk_mxf4(const tf_u32* wtiles, const tf_u32* btab, tf_u32 j, tf_u32 lane,
                           tf_u32 i0, tf_u32 i1, tf_u32 sh, const tf_u32* sb4, float acc[NT][4]) {
  constexpr tf_u32 TW = 2u * K4, NQ = (NT + 3u) >> 2u;
#pragma unroll
  for (tf_u32 p = 0u; p < 2u; p++) {
    tf_u32 fa[4];
#pragma unroll
    for (tf_u32 r = 0u; r < 4u; r++) {
      const tf_u32* tw = wtiles + ((p * 4u + r) * 8u + j) * TW;
      tf_u32 hi = tf_q7x_shfl(tw[i1], tw[i0], sh);
      tf_u32 c0 = tf_q7x_swar3(hi & 0xFFFFF000u);
      tf_u32 c1 = tf_q7x_swar3((hi << K4) & 0xFFFFF000u);
      fa[r] = tf_q7x_pack_e2m1(c0, c1);
    }
#pragma unroll
    for (tf_u32 t_i = 0u; t_i < 4u; t_i++) {
#pragma unroll
      for (tf_u32 q = 0u; q < NQ; q++) {
        tf_u32 ti = (q << 2u) + t_i;
        uint2 b2 = *reinterpret_cast<const uint2*>(btab + ti * 136u + p * 64u + (lane << 1u));
        tf_u32 fb[2] = {b2.x, b2.y};
        tf_mma_mxf4(acc[ti], fa, fb, 0x7F7Fu, sb4[q], (tf_u16)p, (tf_u16)t_i);
      }
    }
  }
}

#endif
