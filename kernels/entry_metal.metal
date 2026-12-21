#include "nvfp4.h"
#include "fp8.h"
#include "pmul1.h"
#include "fitq.h"
#include "gguf.h"
#include "q7x.h"

TF_KERNEL k_nvfp4(
  TF_GLOBAL const tf_u8* w [[buffer(0)]],
  TF_GLOBAL const tf_u8* sc [[buffer(1)]],
  TF_GLOBAL const float* x [[buffer(2)]],
  TF_GLOBAL const float* bias [[buffer(3)]],
  TF_GLOBAL const float* res [[buffer(4)]],
  TF_GLOBAL float* out [[buffer(5)]],
  TF_CONST tf_u32* n_blocks [[buffer(6)]],
  TF_CONST float* scale [[buffer(7)]],
  TF_CONST int* mode [[buffer(8)]],
  TF_TID
) {
  float y = tf_nvfp4_dot(w, sc, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_nvfp4_gemv_cpw1(
  TF_GLOBAL const float4* x4 [[buffer(0)]],
  TF_GLOBAL const tf_u8* w [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* y [[buffer(4)]],
  TF_CONST tf_u32* n [[buffer(5)]],
  TF_CONST tf_u32* k [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  uint lane [[thread_index_in_simdgroup]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint nsg [[simdgroups_per_threadgroup]],
  uint tg [[threadgroup_position_in_grid]]
) {
  tf_u64 col = (tf_u64)tg * (tf_u64)nsg + (tf_u64)sg;
  if (col >= n[0]) return;
  tf_u32 groups = k[0] >> 4;
  tf_u64 rstride = (tf_u64)groups * 9ull;
  TF_GLOBAL const tf_u8* row = w + 4 + col * rstride;
  float head = *(TF_GLOBAL const float*)w;
  float acc = 0.0f;
  for (tf_u32 g = lane; g < groups; g += 32u) {
    float4 v0 = x4[g * 4u + 0u];
    float4 v1 = x4[g * 4u + 1u];
    float4 v2 = x4[g * 4u + 2u];
    float4 v3 = x4[g * 4u + 3u];
    TF_GLOBAL const tf_u8* gp = row + (tf_u64)g * 9ull;
    acc = tf_fma(tf_nvfp4_grp16(gp, v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w), tf_e4m3((tf_u32)gp[0]), acc);
  }
  acc = tf_nvfp4_warp_sum(acc);
  if (lane == 0u) y[col] = tf_epilogue_apply(acc, head, bias[col], res[col], mode[0]);
}

TF_KERNEL k_fp8(
  TF_GLOBAL const tf_u8* w [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_elems [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_fp8_dot(w, x, n_elems[0], scale[0]);
  out[tid] = tf_epilogue_apply(y, 1.0f, bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_pmul1_dot(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* K [[buffer(4)]],
  TF_CONST tf_u32* seg [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_pmul1_dot_seg(tid * 0x9E3779B9u, K[0], seg[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_pmul1_swar(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* K [[buffer(4)]],
  TF_CONST tf_u32* seg [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_pmul1_swar_seg(tid * 0x9E3779B9u, K[0], seg[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_pmulf4_dot(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* seg [[buffer(4)]],
  TF_CONST float* scale [[buffer(5)]],
  TF_CONST int* mode [[buffer(6)]],
  TF_TID
) {
  float y = tf_pmulf4_dot_seg(tid * 0x9E3779B9u, seg[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_fitq_t2(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* kc [[buffer(4)]],
  TF_CONST tf_u32* seg [[buffer(5)]],
  TF_CONST float* unit [[buffer(6)]],
  TF_CONST float* scale [[buffer(7)]],
  TF_CONST int* mode [[buffer(8)]],
  TF_TID
) {
  float y = tf_fitq_syav_seg(tid * 0x9E3779B9u, kc[0], seg[0], unit[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_fitq_t4(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* seg [[buffer(4)]],
  TF_CONST float* unit [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 2u, 1u, 4u, 28.5f, seg[0], unit[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_fitq_t5(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* seg [[buffer(4)]],
  TF_CONST float* unit [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 3u, 4u, 7u, 114.5f, seg[0], unit[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_fitq_t6(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* seg [[buffer(4)]],
  TF_CONST float* unit [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_fitq_split_seg(tid * 0x9E3779B9u, 4u, 4u, 3u, 112.5f, seg[0], unit[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_gguf_q4_0(
  TF_GLOBAL const tf_u8* blk [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_blocks [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_gguf_q4_0_dot(blk, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_gguf_q8_0(
  TF_GLOBAL const tf_u8* blk [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_blocks [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_gguf_q8_0_dot(blk, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_gguf_iq4_nl(
  TF_GLOBAL const tf_u8* blk [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_blocks [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_gguf_iq4_nl_dot(blk, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_gguf_q4_k(
  TF_GLOBAL const tf_u8* blk [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_blocks [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_gguf_q4_k_dot(blk, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_gguf_q6_k(
  TF_GLOBAL const tf_u8* blk [[buffer(0)]],
  TF_GLOBAL const float* x [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* out [[buffer(4)]],
  TF_CONST tf_u32* n_blocks [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_gguf_q6_k_dot(blk, x, n_blocks[0]);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_q7x(
  TF_GLOBAL const float* x [[buffer(0)]],
  TF_GLOBAL const float* bias [[buffer(1)]],
  TF_GLOBAL const float* res [[buffer(2)]],
  TF_GLOBAL float* out [[buffer(3)]],
  TF_CONST tf_u32* k4 [[buffer(4)]],
  TF_CONST tf_u32* seg [[buffer(5)]],
  TF_CONST float* scale [[buffer(6)]],
  TF_CONST int* mode [[buffer(7)]],
  TF_TID
) {
  float y = tf_q7x_dot_seg(tid * 0x9E3779B9u, k4[0], seg[0], x);
  out[tid] = tf_epilogue_apply(y, scale[0], bias[tid], res[tid], mode[0]);
}

TF_KERNEL k_q7x_gemv_cpw1(
  TF_GLOBAL const float4* x4 [[buffer(0)]],
  TF_GLOBAL const tf_u32* w [[buffer(1)]],
  TF_GLOBAL const float* bias [[buffer(2)]],
  TF_GLOBAL const float* res [[buffer(3)]],
  TF_GLOBAL float* y [[buffer(4)]],
  TF_CONST tf_u32* n [[buffer(5)]],
  TF_CONST tf_u32* k [[buffer(6)]],
  TF_CONST tf_u32* k4 [[buffer(7)]],
  TF_CONST float* scale [[buffer(8)]],
  TF_CONST int* mode [[buffer(9)]],
  uint lane [[thread_index_in_simdgroup]],
  uint sg [[simdgroup_index_in_threadgroup]],
  uint nsg [[simdgroups_per_threadgroup]],
  uint tg [[threadgroup_position_in_grid]]
) {
  tf_u64 col = (tf_u64)tg * (tf_u64)nsg + (tf_u64)sg;
  if (col >= n[0]) return;
  tf_u32 qk4 = k4[0];
  tf_u32 ring = 64u * qk4;
  tf_u32 tw = 2u * qk4;
  tf_u32 nt = k[0] >> 6;
  tf_u64 rstride = (tf_u64)nt * (tf_u64)tw;
  TF_GLOBAL const tf_u32* row = w + col * rstride;
  float acc = 0.0f;
  for (tf_u32 t = lane >> 4; t < nt; t += 2u) {
    tf_u32 s = lane & 15u;
    tf_u32 b0 = (qk4 * (s + 1u) + ring - 20u) % ring;
    tf_u32 i0 = b0 >> 5;
    tf_u32 i1 = (i0 + 1u == tw) ? 0u : (i0 + 1u);
    tf_u32 sh = b0 & 31u;
    TF_GLOBAL const tf_u32* tp = row + (tf_u64)t * (tf_u64)tw;
    tf_u32 a = tp[i0], b = tp[i1];
    tf_u32 win = (sh == 0u) ? a : ((a << sh) | (b >> (32u - sh)));
    float4 xv = x4[(t << 4) + s];
    acc += tf_q7x_dot4(tf_q7x_counts(win & 0xFFFFF000u), xv.x, xv.y, xv.z, xv.w);
  }
  acc = tf_q7x_warp_sum(acc);
  if (lane == 0u) y[col] = tf_epilogue_apply(acc, scale[0], bias[col], res[col], mode[0]);
}
