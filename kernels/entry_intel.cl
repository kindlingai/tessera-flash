#include "nvfp4.h"
#include "fp8.h"
#include "pmul1.h"
#include "fitq.h"
#include "gguf.h"
#include "q7x.h"

TF_KERNEL k_nvfp4(
  TF_GLOBAL const tf_u8* w,
  TF_GLOBAL const tf_u8* sc,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_nvfp4_dot(w, sc, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fp8(
  TF_GLOBAL const tf_u8* w,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_elems,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_fp8_dot(w, x, n_elems, scale);
  out[tid] = tf_epilogue_apply(y, 1.0f, bias[tid], res[tid], mode);
}

TF_KERNEL k_pmul1_dot(
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_pmulf4_dot_seg(tid * 0x9E3779B9u, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_fitq_t2(
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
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
  TF_GLOBAL const tf_u8* blk,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q4_0_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q8_0(
  TF_GLOBAL const tf_u8* blk,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q8_0_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_iq4_nl(
  TF_GLOBAL const tf_u8* blk,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_iq4_nl_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q4_k(
  TF_GLOBAL const tf_u8* blk,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q4_k_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_gguf_q6_k(
  TF_GLOBAL const tf_u8* blk,
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 n_blocks,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_gguf_q6_k_dot(blk, x, n_blocks);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}

TF_KERNEL k_q7x(
  TF_GLOBAL const float* x,
  TF_GLOBAL const float* bias,
  TF_GLOBAL const float* res,
  TF_GLOBAL float* out,
  tf_u32 k4,
  tf_u32 seg,
  float scale,
  int mode
) {
  TF_TID
  float y = tf_q7x_dot_seg(tid * 0x9E3779B9u, k4, seg, x);
  out[tid] = tf_epilogue_apply(y, scale, bias[tid], res[tid], mode);
}
