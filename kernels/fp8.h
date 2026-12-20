#pragma once
#include "common.h"
#include "nvfp4.h"

TF_FN float tf_fp8_dot(TF_GLOBAL const tf_u8* w, TF_GLOBAL const float* x, tf_u32 n_elems, float scale) {
  float acc = 0.0f;
  for (tf_u32 i = 0; i < n_elems; i++) {
    acc = tf_fma(tf_e4m3((tf_u32)w[i]), x[i], acc);
  }
  return acc * scale;
}
