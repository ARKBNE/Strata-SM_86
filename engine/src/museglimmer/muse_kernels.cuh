// src/museglimmer/muse_kernels.cuh - the family's own small kernels. CUDA only (included by muse_engine.cu);
// the CPU metadata test never sees this file.
//
// Ported shapes, each with its source named (nothing here is written from scratch):
//  - k_muse_rms_ld: the q36_engine.cu `k_rms_ld` row-kernel shape (one block per row of n, block_sum in
//    shared memory). `w == nullptr` is the scaleless form the reference's token-embedding norm and QK-norms
//    need (RMSNormNoWeight, et_model.py:200-209).
//  - k_muse_mv: a row-major [out, in] weight times one [in] vector: one block per output row, 256 threads
//    striding over the `in` dimension. Phase 2's matvec (the GEMV shapes come later).
//  - k_muse_qk_norm_rope: the ink_dflash2_kernels.cuh `k_df2_rmsnorm_rope` shape (per-head RMSNorm of x
//    [M][H][128] then rope in place) with the two changes the reference forces: INTERLEAVED pairs
//    (2i, 2i+1), the ggml GGML_ROPE_TYPE_NORMAL order (et_model.py's rotate_interleaved), where Inkling2's
//    is NeoX half-split; and the query scale passed as `scale` - for Q the caller passes q_scale (the file's
//    3.87 gain) and the attention then applies 1/sqrt(head_dim), for K the caller passes 1.0.
//  - k_muse_add: out[i] = a[i] + b[i] (the residual add of the post-norm blocks).
//  - k_muse_gate_mul: the q36_engine.cu `k_gate_mul` shape (att *= sigmoid(gate), elementwise) - kept for
//    the attention output gate, which the merge kernel of muse_attention.cuh applies instead.
//  - k_muse_swiglu: silu(g) * u, one element per thread.
//  - k_muse_softcap_head: the logit head - `logits[i] = cap * tanh(scale * z[i] / cap)`. The order is the
//    reference's (scale first, then cap): et_model.py's `_soft_cap` = `tanh(logits * mult / cap) * cap`.
//    Both constants come from the file.
#pragma once

#include "strata/museglimmer/geometry.hpp"

#include <cuda_runtime.h>

namespace strata::muse_glimmer {

constexpr int kMuseThreads = 256;

__device__ __forceinline__ float muse_block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    const int nw = (int)(blockDim.x + 31) >> 5;
    if (warp == 0) {
        v = lane < nw ? sh[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    }
    if (threadIdx.x == 0) sh[0] = v;
    __syncthreads();
    return sh[0];
}

/// out[r] = rms(x[r]) * w, one block per row (q36's k_rms_ld). `w == nullptr` is scaleless.
__global__ void k_muse_rms_ld(const float* __restrict__ x, int ldx, const float* __restrict__ w,
                              float* __restrict__ out, int ld_out, int n, float eps) {
    __shared__ float sh[kMuseThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = muse_block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        yr[i] = w ? xr[i] * r * w[i] : xr[i] * r;
}

/// out[r] = W[r] . x for every output row r: one block per row, 256 threads over the `in` dimension.
/// W is row-major [out, in]; x is [in].
__global__ void k_muse_mv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ out,
                          int out_dim, int in_dim) {
    __shared__ float sh[kMuseThreads];
    const float* w = W + (size_t) blockIdx.x * in_dim;
    float* y = out + (size_t) blockIdx.x;
    float s = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) s += w[i] * x[i];
    s = muse_block_sum(s, sh);
    if (threadIdx.x == 0) *y = s;
}

/// out[i] = a[i] + b[i], n values.
__global__ void k_muse_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                           int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

/// Per-head RMSNorm (weight [head_dim], null = scaleless) + INTERLEAVED RoPE of x [M][H][head_dim] in
/// place, every element multiplied by `scale` (the query carries the file's q-norm gain; the key carries
/// 1.0). Position of row m = pos[m]. grid (H, M), block 128. The rope order is the reference's: pairs
/// (2d, 2d+1), inv_freq = 1 / theta^(2i/head_dim) (et_model.py's _compute_inv_freq / rotate_interleaved).
__global__ void k_muse_qk_norm_rope(float* __restrict__ x, const float* __restrict__ nw, float scale,
                                    const int32_t* __restrict__ pos, float theta, int M, int H, int head_dim,
                                    float eps) {
    const int m = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    if (m >= M || h >= H || d >= head_dim) return;
    __shared__ float s_x[128];
    __shared__ float sh[8];
    float* xp = x + ((size_t) m * H + h) * head_dim;
    const float v = xp[d];
    const float ss = muse_block_sum(v * v, sh);
    const float inv = rsqrtf(ss * (1.0f / (float) head_dim) + eps);
    s_x[d] = (nw ? v * inv * nw[d] : v * inv) * scale;
    __syncthreads();
    if (d < head_dim / 2) {
        const float freq = 1.0f / powf(theta, (float)(2 * d) * (1.0f / (float) head_dim));
        float sn, cs;
        __sincosf((float) pos[m] * freq, &sn, &cs);
        const float x0 = s_x[2 * d], x1 = s_x[2 * d + 1];
        xp[2 * d] = x0 * cs - x1 * sn;
        xp[2 * d + 1] = x0 * sn + x1 * cs;
    }
}

/// att *= sigmoid(gate), n values (q36's k_gate_mul).
__global__ void k_muse_gate_mul(float* __restrict__ att, const float* __restrict__ gate, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        att[i] *= 1.0f / (1.0f + __expf(-g));
    }
}

/// SwiGLU: out = silu(g) * u, n values.
__global__ void k_muse_swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out,
                              long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = (gv / (1.0f + __expf(-gv))) * u[i];
    }
}

/// The logit head, one pass: logits[i] = cap * tanh(scale * z[i] / cap). Scale FIRST, then cap - the
/// reference's order (et_model.py's `_soft_cap`: `tanh(logits * mult / cap) * cap`). Both from the file.
__global__ void k_muse_softcap_head(const float* __restrict__ z, float* __restrict__ logits, long long n,
                                    float scale, float cap) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(scale * z[i] / cap);
}

}  // namespace strata::muse_glimmer
