#pragma once

#if defined(__METAL_VERSION__)
  #include <metal_stdlib>
  using namespace metal;
  #define TF_FN static inline
  #define TF_GLOBAL device
  #define TF_CONST constant
  #define TF_PRIV thread
  #define TF_KERNEL kernel void
  #define TF_TID uint tid [[thread_position_in_grid]]
  typedef uint tf_u32;
  typedef ulong tf_u64;
  typedef uchar tf_u8;
  typedef char tf_i8;
  typedef ushort tf_u16;
  TF_FN float tf_h2f(tf_u32 x) { return float(as_type<half>(ushort(x))); }
  TF_FN float tf_asf(tf_u32 x) { return as_type<float>(x); }
  TF_FN float tf_fma(float a, float b, float c) { return fma(a, b, c); }
  TF_FN float tf_exp(float x) { return exp(x); }
  TF_FN float tf_tanh(float x) { return tanh(x); }
  TF_FN tf_u32 tf_dot4u(tf_u32 x) { return (x & 255u) + (x >> 8 & 255u) + (x >> 16 & 255u) + (x >> 24); }
  TF_FN tf_u32 tf_dot4x8u(tf_u32 x, tf_u32 acc) { return 8u * tf_dot4u(x) + acc; }
#elif defined(__OPENCL_C_VERSION__)
  #define TF_FN static inline
  #define TF_GLOBAL __global
  #define TF_CONST __constant
  #define TF_PRIV __private
  #define TF_KERNEL __kernel void
  #define TF_TID uint tid = get_global_id(0);
  typedef uint tf_u32;
  typedef ulong tf_u64;
  typedef uchar tf_u8;
  typedef char tf_i8;
  typedef ushort tf_u16;
  TF_FN float tf_h2f(tf_u32 x) { return vload_half(0, (__private half*)&x); }
  TF_FN float tf_asf(tf_u32 x) { return as_float(x); }
  TF_FN float tf_fma(float a, float b, float c) { return fma(a, b, c); }
  TF_FN float tf_exp(float x) { return exp(x); }
  TF_FN float tf_tanh(float x) { return tanh(x); }
  TF_FN tf_u32 tf_dot4u(tf_u32 x) { return (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24); }
  TF_FN tf_u32 tf_dot4x8u(tf_u32 x, tf_u32 acc) { return 8u * tf_dot4u(x) + acc; }
#else
  #if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    #include <hip/hip_runtime.h>
    #include <hip/hip_fp16.h>
  #else
    #include <cuda_fp16.h>
  #endif
  #include <math.h>
  #define TF_FN static __device__ __forceinline__
  #define TF_GLOBAL
  #define TF_CONST
  #define TF_PRIV
  #define TF_KERNEL extern "C" __global__ void
  #define TF_TID unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
  typedef unsigned int tf_u32;
  typedef unsigned long long tf_u64;
  typedef unsigned char tf_u8;
  typedef signed char tf_i8;
  typedef unsigned short tf_u16;
  TF_FN float tf_h2f(tf_u32 x) { return __half2float(__ushort_as_half((unsigned short)x)); }
  TF_FN float tf_asf(tf_u32 x) { return __uint_as_float(x); }
  TF_FN float tf_fma(float a, float b, float c) { return fmaf(a, b, c); }
  TF_FN float tf_exp(float x) { return expf(x); }
  TF_FN float tf_tanh(float x) { return tanhf(x); }
  #if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    TF_FN tf_u32 tf_dot4u(tf_u32 x) { return __builtin_amdgcn_udot4(x, 0x01010101u, 0u, false); }
    TF_FN tf_u32 tf_dot4x8u(tf_u32 x, tf_u32 acc) { return __builtin_amdgcn_udot4(x, 0x08080808u, acc, false); }
  #else
    TF_FN tf_u32 tf_dot4u(tf_u32 x) { return __dp4a(x, 0x01010101u, 0u); }
    TF_FN tf_u32 tf_dot4x8u(tf_u32 x, tf_u32 acc) { return __dp4a(x, 0x08080808u, acc); }
  #endif
#endif

TF_FN float tf_epilogue_apply(float y, float scale, float bias, float res, int mode) {
  float v = tf_fma(y, scale, bias);
  if (mode == 1) return v + res;
  if (mode == 2) return v / (1.0f + tf_exp(-v));
  if (mode == 3) {
    float t = 0.7978845608f * (v + 0.044715f * v * v * v);
    return 0.5f * v * (1.0f + tf_tanh(t));
  }
  return v;
}
