#include "nvfp4.h"
#include "fp8.h"
#include "pmul1.h"
#include "fitq.h"
#include "gguf.h"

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
