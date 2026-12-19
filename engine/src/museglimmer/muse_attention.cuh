// src/museglimmer/muse_attention.cuh - the dense GQA attention of Muse Glimmer 1.5, CUDA only.
//
// A port-and-rewrite of engine/src/inkling2/cuda/ink_attn.cuh (the GQA skeleton and the `is_swa`
// KV-descriptor idea, its lines 36-54 and 383-671), stripped of everything Inkling2-specific:
//   - relative-position bias (`rel_table`)     -> none in this model
//   - per-query sinks                          -> none in this model
//   - FP8 / K8V8 / K8V4 KV formats + host offload -> FP16 KV only (Phase 1's decision)
//   - 24:8 heads, 3 Q heads per KV head        -> 32:2 heads, 16 Q heads per KV head
//   - NeoX rope inside the kernel              -> rope already applied by muse_kernels' prep
// The window is a per-call argument (`causal_window`): 2048 on the 39 pattern-true layers, 0 (full
// causal) on the 13 pattern-false ones, driven by geometry.hpp's `is_swa` schedule - the same
// inclusive-window semantics as hy4flash_gguf/attention.cu's mask (a window of W keeps the query and
// the W-1 keys before it; the reference's mask is `0 <= q_pos - k_pos < window_size`, model.py:685).
//
// The split-K pair mirrors ink_attn.cuh's k_ink_flash_gqa_splitk / k_ink_flash_gqa_merge: one CTA per
// (KV head, split, row) at M = 1, four warps each holding an online-softmax accumulator over their
// slice of the key range, merged by a second launch that also applies the attention output gate.
//
// The softmax scale is the reference's SDPA `scale=` for a QK-normed query, 1/sqrt(head_dim)
// (et_model.py:408-409, 518-526), and is applied in this kernel (kMuseAttnScale). Q arrives with the
// file's own q-norm gain (3.87) applied by muse_kernels' prep; K arrives normed, roped, unscaled.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::muse_glimmer {

constexpr int kMuseHeads = 32;      ///< n_heads
constexpr int kMuseKvHeads = 2;     ///< n_kv_heads
constexpr int kMuseHeadDim = 128;   ///< key_length == value_length
constexpr int kMuseQPerKv = kMuseHeads / kMuseKvHeads;   ///< 16
constexpr int kMuseAttnSplits = 8;  ///< split-K splits at M = 1 (Ink's kInkAttnSplits)
constexpr float kMuseAttnScale = 0.08838834764831845f;   ///< 1 / sqrt(128), the reference's SDPA scale

/// The KV cache of one layer, as ink_attn.cuh's InkKvVisitDesc but FP16-only.
/// SWA layers use a ring of `cap` = sliding_window cells (physical index = pos % cap);
/// global layers use `cap` = the full context (physical index = pos).
struct MuseKvView {
    __half* k = nullptr;   ///< [cap, n_kv_heads, head_dim]
    __half* v = nullptr;   ///< [cap, n_kv_heads, head_dim]
    int cap = 0;           ///< ring cells (SWA) or the context length (global)
    bool is_swa = false;
};

/// Write K / V [n, n_kv, head_dim] (already normed and roped for K) into the cache at positions
/// pos_arr[i]. One block per row, 128 threads over the (head, dim) cells.
__global__ void k_muse_kv_write(const float* __restrict__ k_in, const float* __restrict__ v_in,
                                const int32_t* __restrict__ pos, MuseKvView kv, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int p = pos[i];
    const int cell = kv.is_swa ? (p % kv.cap) : p;
    if (cell < 0 || cell >= kv.cap) return;
    const size_t base = ((size_t) cell * kMuseKvHeads) * kMuseHeadDim;
    for (int d = threadIdx.x; d < kMuseKvHeads * kMuseHeadDim; d += blockDim.x) {
        const int kh = d / kMuseHeadDim, dim = d % kMuseHeadDim;
        kv.k[base + (size_t) kh * kMuseHeadDim + dim] =
            __float2half_rn(k_in[(size_t) i * kMuseKvHeads * kMuseHeadDim + d]);
        kv.v[base + (size_t) kh * kMuseHeadDim + dim] =
            __float2half_rn(v_in[(size_t) i * kMuseKvHeads * kMuseHeadDim + d]);
    }
}

__device__ __forceinline__ float muse_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

/// One CTA per (KV head, split, row): the online-softmax partials of this split's key range.
/// q [n, n_heads, head_dim] already scaled by the attention scale; gate applied later by the merge.
__global__ void k_muse_flash_gqa_splitk(const float* __restrict__ q, const float* __restrict__ gate,
                                        MuseKvView kv, const int32_t* __restrict__ pos,
                                        float* __restrict__ part_m, float* __restrict__ part_l,
                                        float* __restrict__ part_o, int n, int n_splits,
                                        int causal_window) {
    const int kh = blockIdx.x;                 // 0..1
    const int sp = blockIdx.y;                 // 0..n_splits-1
    const int m = blockIdx.z;                  // 0..n-1
    if (kh >= kMuseKvHeads || m >= n) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;                 // 0..3
    const int lane = tid & 31;                 // dims 4*lane .. 4*lane+3
    const int qp = pos[m];
    const float scale = kMuseAttnScale;        // 1/sqrt(head_dim), the reference's SDPA scale

    // 16 Q heads per KV head: four warps, four heads each (w0: kh*16+0..3, w1: +4..7, ...).
    float4 qv[4];
    int head[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int h = kh * kMuseQPerKv + warp * 4 + w;
        head[w] = h;
        qv[w] = *(const float4*)(q + ((size_t) m * kMuseHeads + h) * kMuseHeadDim + lane * 4);
    }

    const int k_start = kv.is_swa && causal_window > 0 ? max(0, qp - causal_window + 1) : 0;
    const int k_end = qp + 1;
    const int k_len = max(0, k_end - k_start);
    const int per_sp = (k_len + n_splits - 1) / n_splits;
    const int s_beg = k_start + sp * per_sp;
    const int s_end = min(k_end, s_beg + per_sp);

    float mw[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a[4][4] = {};

    for (int kp = s_beg + warp; kp < s_end; kp += 4) {
        const int cell = kv.is_swa ? (kp % kv.cap) : kp;
        const size_t base = ((size_t) cell * kMuseKvHeads + kh) * kMuseHeadDim + lane * 4;
        const uint2 k2 = *(const uint2*)(kv.k + base);
        const uint2 v2 = *(const uint2*)(kv.v + base);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&k2.x));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&k2.y));
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&v2.x));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&v2.y));
        const float4 kv4 = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        const float4 vv4 = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float dot = muse_warp_sum(qv[w].x * kv4.x + qv[w].y * kv4.y + qv[w].z * kv4.z +
                                            qv[w].w * kv4.w) *
                              scale;
            const float mn = fmaxf(mw[w], dot);
            const float al = __expf(mw[w] - mn);
            const float p = __expf(dot - mn);
            lw[w] = lw[w] * al + p;
            a[w][0] = a[w][0] * al + p * vv4.x;
            a[w][1] = a[w][1] * al + p * vv4.y;
            a[w][2] = a[w][2] * al + p * vv4.z;
            a[w][3] = a[w][3] * al + p * vv4.w;
            mw[w] = mn;
        }
    }

    // Merge the four warps of this split per head, then write the partial.
    __shared__ float sm_m[4], sm_l[4], sm_a[4][kMuseHeadDim];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (lane == 0) { sm_m[warp] = mw[w]; sm_l[warp] = lw[w]; }
        sm_a[warp][lane * 4 + 0] = a[w][0];
        sm_a[warp][lane * 4 + 1] = a[w][1];
        sm_a[warp][lane * 4 + 2] = a[w][2];
        sm_a[warp][lane * 4 + 3] = a[w][3];
        __syncthreads();
        if (warp == 0) {
            const float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            const float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            const float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            const float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            const float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            const size_t idx = ((size_t) m * kMuseHeads + head[w]) * n_splits + sp;
            if (lane == 0) { part_m[idx] = mg; part_l[idx] = lt; }
            *(float4*)(part_o + idx * kMuseHeadDim + lane * 4) =
                make_float4(sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 +
                                sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                            sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 +
                                sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                            sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 +
                                sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                            sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 +
                                sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
        }
        __syncthreads();
    }
}

/// Merge the splits and apply the output gate: att *= sigmoid(gate). One CTA per (head, row).
__global__ void k_muse_flash_gqa_merge(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                       const float* __restrict__ part_o,
                                       const float* __restrict__ gate, float* __restrict__ out, int n,
                                       int n_splits) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= kMuseHeads || m >= n) return;

    const size_t base = ((size_t) m * kMuseHeads + h) * n_splits;
    float mg = -1e30f;
    for (int s = 0; s < n_splits; ++s)
        if (part_l[base + s] > 0.0f) mg = fmaxf(mg, part_m[base + s]);
    float lt = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = part_l[base + s];
        if (ls > 0.0f) {
            const float w = __expf(part_m[base + s] - mg);
            lt += ls * w;
            acc = fmaf(part_o[(base + s) * kMuseHeadDim + d], w, acc);
        }
    }
    const size_t obase = ((size_t) m * kMuseHeads + h) * kMuseHeadDim + d;
    float val = acc / lt;
    if (gate) val *= 1.0f / (1.0f + __expf(-gate[obase]));
    out[obase] = val;
}

}  // namespace strata::muse_glimmer
