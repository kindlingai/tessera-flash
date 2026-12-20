#include "nvfp4.h"
#include "fp8.h"
#include "pmul1.h"
#include "fitq.h"
#include "gguf.h"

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
