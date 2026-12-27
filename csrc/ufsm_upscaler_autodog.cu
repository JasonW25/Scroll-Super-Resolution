/*
 * Standalone Tensor-Core 3D UNetUpscaler C/CUDA backend.
 *
 * Adapted from SuperOptimizer/ufsm (MIT License, https://github.com/SuperOptimizer/ufsm)
 * forward 3x3x3 Conv3d + GroupNorm + SiLU + trilinear-2x PTX MMA kernels:
 *   - sm_80+ (RTX 30xx / 40xx / L4 / A100 / 50xx): mma.sync.aligned.m16n8k16 (fp16 / bf16 -> fp32)
 *   - sm_120a (RTX 50xx Blackwell, CUDA >= 12.8): mma.sync.aligned.m16n8k32.kind::mxf8f6f4 (MXFP8 -> fp32)
 *   - Universal fp32 SIMT fallback
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __nv_bfloat16 bf16;
typedef __half f16;

enum {
    PREC_AUTO  = 0,
    PREC_FP16  = 1,
    PREC_BF16  = 2,
    PREC_MXFP8 = 3,
    PREC_FP32  = 4,
};

#define GN_G 8
#define GN_EPS 1e-5f
#define KSLAB 32

#define CK_RET(call, errbuf, errlen)                                                      \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess) {                                                          \
            if ((errbuf) && (errlen) > 0)                                                 \
                snprintf((errbuf), (errlen), "CUDA error at %s:%d: %s", __FILE__, __LINE__, \
                         cudaGetErrorString(e_));                                         \
            return -1;                                                                    \
        }                                                                                 \
    } while (0)

#define CK_NULL(call, errbuf, errlen)                                                     \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess) {                                                          \
            if ((errbuf) && (errlen) > 0)                                                 \
                snprintf((errbuf), (errlen), "CUDA error at %s:%d: %s", __FILE__, __LINE__, \
                         cudaGetErrorString(e_));                                         \
            return nullptr;                                                               \
        }                                                                                 \
    } while (0)

static inline unsigned nblk(size_t n, unsigned b) { return (unsigned)((n + b - 1) / b); }
static inline int pad_up(int v, int a) { return ((v + a - 1) / a) * a; }
static inline int gn_groups(int c) {
    for (int g = (GN_G < c ? GN_G : c); g > 1; g--)
        if (c % g == 0) return g;
    return 1;
}

/* ---------------- Device conversion & MMA primitives (ufsm) ---------------- */

template <typename T> __device__ __forceinline__ float ldv(const T *p, size_t i);
template <> __device__ __forceinline__ float ldv<float>(const float *p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ float ldv<f16>(const f16 *p, size_t i) { return __half2float(p[i]); }
template <> __device__ __forceinline__ float ldv<bf16>(const bf16 *p, size_t i) { return __bfloat162float(p[i]); }

template <typename T> __device__ __forceinline__ void stv(T *p, size_t i, float v);
template <> __device__ __forceinline__ void stv<float>(float *p, size_t i, float v) { p[i] = v; }
template <> __device__ __forceinline__ void stv<f16>(f16 *p, size_t i, float v) { p[i] = __float2half_rn(v); }
template <> __device__ __forceinline__ void stv<bf16>(bf16 *p, size_t i, float v) { p[i] = __float2bfloat16_rn(v); }

template <typename T> __device__ __forceinline__ T f2h(float v);
template <> __device__ __forceinline__ float f2h<float>(float v) { return v; }
template <> __device__ __forceinline__ f16 f2h<f16>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ bf16 f2h<bf16>(float v) { return __float2bfloat16_rn(v); }

template <typename T> __device__ __forceinline__ void ld4(const T *p, float *o);
template <> __device__ __forceinline__ void ld4<float>(const float *p, float *o) {
    float4 v = *(const float4 *)p;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
template <> __device__ __forceinline__ void ld4<f16>(const f16 *p, float *o) {
    uint2 v = *(const uint2 *)p;
    float2 a = __half22float2(*(const __half2 *)&v.x);
    float2 b = __half22float2(*(const __half2 *)&v.y);
    o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
template <> __device__ __forceinline__ void ld4<bf16>(const bf16 *p, float *o) {
    uint2 v = *(const uint2 *)p;
    o[0] = __uint_as_float(v.x << 16);
    o[1] = __uint_as_float(v.x & 0xffff0000u);
    o[2] = __uint_as_float(v.y << 16);
    o[3] = __uint_as_float(v.y & 0xffff0000u);
}

template <typename T> __device__ __forceinline__ void stv2(T *p, size_t i, float a, float b);
template <> __device__ __forceinline__ void stv2<float>(float *p, size_t i, float a, float b) {
    *(float2 *)(p + i) = make_float2(a, b);
}
template <> __device__ __forceinline__ void stv2<f16>(f16 *p, size_t i, float a, float b) {
    *(__half2 *)(p + i) = __floats2half2_rn(a, b);
}
template <> __device__ __forceinline__ void stv2<bf16>(bf16 *p, size_t i, float a, float b) {
    *(__nv_bfloat162 *)(p + i) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float silu_f(float v) { return v / (1.f + __expf(-v)); }

__device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldmatrix_x4(unsigned *r, const void *row_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(row_ptr)));
}

template <typename HT> __device__ __forceinline__ void mma16816(float *c, const unsigned *a, const unsigned *b);
template <> __device__ __forceinline__ void mma16816<bf16>(float *c, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <> __device__ __forceinline__ void mma16816<f16>(float *c, const unsigned *a, const unsigned *b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/* ---------------- 5-term Separable 3D DoG Stem ---------------- */

__device__ __forceinline__ int clamp_idx(int i, int n) { return i < 0 ? 0 : (i >= n ? n - 1 : i); }

__global__ void blur_x_k(const float *__restrict__ in, float *__restrict__ out, int D, int H, int W,
                         const float *__restrict__ k, int r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= W || y >= H || z >= D) return;
    const float *row = in + ((size_t)z * H + y) * W;
    float acc = 0.f;
    for (int t = -r; t <= r; t++) acc += k[t + r] * row[clamp_idx(x + t, W)];
    out[((size_t)z * H + y) * W + x] = acc;
}

__global__ void blur_y_k(const float *__restrict__ in, float *__restrict__ out, int D, int H, int W,
                         const float *__restrict__ k, int r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= W || y >= H || z >= D) return;
    const float *pl = in + (size_t)z * H * W;
    float acc = 0.f;
    for (int t = -r; t <= r; t++) acc += k[t + r] * pl[(size_t)clamp_idx(y + t, H) * W + x];
    out[((size_t)z * H + y) * W + x] = acc;
}

__global__ void blur_z_accum_k(const float *__restrict__ in, float *__restrict__ acc_out, int D, int H, int W,
                               const float *__restrict__ k, int r, float coef) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= W || y >= H || z >= D) return;
    const size_t hw = (size_t)H * W;
    const size_t yx = (size_t)y * W + x;
    float acc = 0.f;
    for (int t = -r; t <= r; t++) acc += k[t + r] * in[(size_t)clamp_idx(z + t, D) * hw + yx];
    acc_out[(size_t)z * hw + yx] += coef * acc;
}

template <typename T>
__global__ void pack_dog_input_k(const float *__restrict__ z_in, const float *__restrict__ dog_in,
                                 T *__restrict__ out, size_t plane, int use_dog) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= plane) return;
    out[i] = f2h<T>(z_in[i]);
    if (use_dog) out[plane + i] = f2h<T>(dog_in[i]);
}

__global__ void scale_init_dog_k(const float *__restrict__ z_in, float *__restrict__ dog_out, size_t n, float c0) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) dog_out[i] = c0 * z_in[i];
}

__global__ void blur_z_write_k(const float *__restrict__ in, float *__restrict__ out, int D, int H, int W,
                               const float *__restrict__ k, int r) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= W || y >= H || z >= D) return;
    const size_t hw = (size_t)H * W;
    const size_t yx = (size_t)y * W + x;
    float acc = 0.f;
    for (int t = -r; t <= r; t++) acc += k[t + r] * in[(size_t)clamp_idx(z + t, D) * hw + yx];
    out[(size_t)z * hw + yx] = acc;
}

__global__ void autodog_stats_k(const float *__restrict__ z, const float *__restrict__ g0,
                                const float *__restrict__ g2, size_t n, double *sums) {
    __shared__ double sm[4][256];
    int tid = threadIdx.x;
    double sa = 0.0, sa2 = 0.0, sb = 0.0, sb2 = 0.0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        double a = (double)z[i] - (double)g0[i];
        double b = (double)g0[i] - (double)g2[i];
        sa += a; sa2 += a * a;
        sb += b; sb2 += b * b;
    }
    sm[0][tid] = sa; sm[1][tid] = sa2; sm[2][tid] = sb; sm[3][tid] = sb2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sm[0][tid] += sm[0][tid + off]; sm[1][tid] += sm[1][tid + off];
            sm[2][tid] += sm[2][tid + off]; sm[3][tid] += sm[3][tid + off];
        }
        __syncthreads();
    }
    if (tid < 4) atomicAdd(&sums[tid], sm[tid][0]);
}

__global__ void combine_autodog_k(const float *__restrict__ z, const float *__restrict__ g0,
                                  float *__restrict__ acc_g2, size_t n, float c0, float c1, float c3) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) acc_g2[i] = c0 * z[i] + c1 * g0[i] + c3 * acc_g2[i];
}

__global__ void aniso_stats_k(const float *__restrict__ z, const float *__restrict__ g0xy,
                              const float *__restrict__ g0, const float *__restrict__ g2,
                              size_t n, double *sums) {
    __shared__ double sm[6][256];
    int tid = threadIdx.x;
    double sa = 0.0, sa2 = 0.0, sb = 0.0, sb2 = 0.0, sc = 0.0, sc2 = 0.0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        double zv = (double)z[i], xvy = (double)g0xy[i], g0v = (double)g0[i], g2v = (double)g2[i];
        double a = zv - xvy;      /* b0_xy */
        double b = xvy - g0v;     /* b0_z  */
        double c = g0v - g2v;     /* ref: g0 - g2 */
        sa += a; sa2 += a * a;
        sb += b; sb2 += b * b;
        sc += c; sc2 += c * c;
    }
    sm[0][tid] = sa; sm[1][tid] = sa2;
    sm[2][tid] = sb; sm[3][tid] = sb2;
    sm[4][tid] = sc; sm[5][tid] = sc2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            for (int q = 0; q < 6; q++) sm[q][tid] += sm[q][tid + off];
        }
        __syncthreads();
    }
    if (tid < 6) atomicAdd(&sums[tid], sm[tid][0]);
}

__global__ void combine_aniso_k(const float *__restrict__ z, const float *__restrict__ g0xy,
                                const float *__restrict__ g0, float *__restrict__ acc_g2,
                                size_t n, float cz, float cg0xy, float cg0, float cg2) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) acc_g2[i] = cz * z[i] + cg0xy * g0xy[i] + cg0 * g0[i] + cg2 * acc_g2[i];
}

/* ---------------- GroupNorm + SiLU + Pool + Head ---------------- */

struct gn_desc {
    const float *gamma;
    const float *beta;
    const float *mean;
    const float *rstd;
    int G;
};

__device__ __forceinline__ void gn_coef(const gn_desc &p, int ci, int C, float *a, float *b) {
    int cpg = C / p.G;
    int g = ci / cpg;
    float sc = p.rstd[g] * p.gamma[ci];
    *a = sc;
    *b = p.beta[ci] - p.mean[g] * sc;
}

__global__ void gn_finalize_k(const double *__restrict__ sums, int G, size_t len, float eps,
                              float *__restrict__ mean, float *__restrict__ rstd) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= G) return;
    double m = sums[2 * g] / (double)len;
    double v = sums[2 * g + 1] / (double)len - m * m;
    mean[g] = (float)m;
    rstd[g] = (float)(1.0 / sqrt((v > 0.0 ? v : 0.0) + (double)eps));
}

template <typename T>
__global__ void gn_silu_k(const T *__restrict__ in, T *__restrict__ out, int C, size_t plane, gn_desc gn) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t tot = (size_t)C * plane;
    if (i >= tot) return;
    int c = (int)(i / plane);
    float ga = 1.f, gb = 0.f;
    gn_coef(gn, c, C, &ga, &gb);
    out[i] = f2h<T>(silu_f(ldv(in, i) * ga + gb));
}

template <typename T>
__global__ void avg_pool2_gn_silu_k(const T *__restrict__ in, T *__restrict__ out, int C, int D, int H, int W,
                                    gn_desc gn) {
    int Do = D >> 1, Ho = H >> 1, Wo = W >> 1;
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int bz = blockIdx.z;
    int oz = bz % Do;
    int c = bz / Do;
    if (ox >= Wo || oy >= Ho || c >= C) return;
    float ga = 1.f, gb = 0.f;
    if (gn.G) gn_coef(gn, c, C, &ga, &gb);
    const T *xc = in + (size_t)c * D * H * W;
    float s = 0.f;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                float v = ldv(xc, ((size_t)(2 * oz + dz) * H + (2 * oy + dy)) * W + (2 * ox + dx));
                if (gn.G) v = silu_f(v * ga + gb);
                s += v;
            }
    out[((size_t)c * Do + oz) * (size_t)Ho * Wo + (size_t)oy * Wo + ox] = f2h<T>(0.125f * s);
}

/* Fused trilinear_2x(z_in) + 1x1x1 out_conv(silu(gn(up2_a2))) -> fp32 output */
template <typename T>
__global__ void out_head_k(const float *__restrict__ z_base, const T *__restrict__ feat, const float *__restrict__ out_w,
                           float out_b, gn_desc gn, float *__restrict__ out, int C, int D, int H, int W, int scale) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;
    if (x >= W || y >= H || z >= D) return;
    const size_t plane = (size_t)D * H * W;
    const size_t idx = ((size_t)z * H + y) * W + x;

    float base_v = 0.f;
    if (scale == 1) {
        base_v = z_base[idx];
    } else {
        int Dc = D >> 1, Hc = H >> 1, Wc = W >> 1;
        int mz0 = z >> 1, mz1 = min(max(mz0 + ((z & 1) ? 1 : -1), 0), Dc - 1);
        int my0 = y >> 1, my1 = min(max(my0 + ((y & 1) ? 1 : -1), 0), Hc - 1);
        int mx0 = x >> 1, mx1 = min(max(mx0 + ((x & 1) ? 1 : -1), 0), Wc - 1);
        int mzs[2] = {mz0, mz1}, mys[2] = {my0, my1}, mxs[2] = {mx0, mx1};
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++) {
                    float w3 = (a ? 0.25f : 0.75f) * (b ? 0.25f : 0.75f) * (c ? 0.25f : 0.75f);
                    base_v += w3 * z_base[((size_t)mzs[a] * Hc + mys[b]) * Wc + mxs[c]];
                }
    }

    float acc = out_b;
    for (int ci = 0; ci < C; ci++) {
        float ga = 1.f, gb = 0.f;
        if (gn.G) gn_coef(gn, ci, C, &ga, &gb);
        float v = ldv(feat, (size_t)ci * plane + idx);
        if (gn.G) v = silu_f(v * ga + gb);
        acc = fmaf(out_w[ci], v, acc);
    }
    out[idx] = base_v + acc;
}

/* ---------------- Weight Pre-packing ---------------- */

template <typename HT>
__global__ void prep_w_tc_k(const float *__restrict__ w, HT *__restrict__ wp, int Co, int Ci, int Cop, int Cip) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t tot = (size_t)27 * Cop * Cip;
    if (i >= tot) return;
    int ci = (int)(i % Cip);
    int co = (int)((i / Cip) % Cop);
    int t = (int)(i / ((size_t)Cip * Cop));
    wp[i] = f2h<HT>((co < Co && ci < Ci) ? w[((size_t)co * Ci + ci) * 27 + t] : 0.f);
}

/* ---------------- Tensor-Core m16n8k16 Forward Kernel (ufsm, sm_80+) ---------------- */

template <typename TI>
__device__ __forceinline__ void row18_up2(const TI *xc, int gz, int gyy, int ox0, int D, int H, int W, float *v) {
    const int Dh = D >> 1, Hh = H >> 1, Wh = W >> 1, c0 = (ox0 >> 1) - 1;
    const int mz = gz >> 1, my = gyy >> 1;
    const int mz1 = min(max(mz + ((gz & 1) ? 1 : -1), 0), Dh - 1);
    const int my1 = min(max(my + ((gyy & 1) ? 1 : -1), 0), Hh - 1);
    const TI *r00 = xc + ((size_t)mz * Hh + my) * Wh;
    const TI *r01 = xc + ((size_t)mz * Hh + my1) * Wh;
    const TI *r10 = xc + ((size_t)mz1 * Hh + my) * Wh;
    const TI *r11 = xc + ((size_t)mz1 * Hh + my1) * Wh;
    float t[10];
    const bool vfull = ox0 + 16 <= W && !(Wh & 3);
    const TI *rr[4] = {r00, r01, r10, r11};
    const float wr[4] = {0.5625f, 0.1875f, 0.1875f, 0.0625f};
#pragma unroll
    for (int j = 0; j < 10; j++) t[j] = 0.f;
#pragma unroll
    for (int q = 0; q < 4; q++) {
        float a[10];
        if (vfull) {
            ld4<TI>(rr[q] + c0 + 1, a + 1);
            ld4<TI>(rr[q] + c0 + 5, a + 5);
        } else {
#pragma unroll
            for (int j = 1; j < 9; j++) a[j] = ldv(rr[q], min(max(c0 + j, 0), Wh - 1));
        }
        a[0] = ldv(rr[q], max(c0, 0));
        a[9] = ldv(rr[q], min(c0 + 9, Wh - 1));
#pragma unroll
        for (int j = 0; j < 10; j++) t[j] = fmaf(wr[q], a[j], t[j]);
    }
#pragma unroll
    for (int k = 0; k < 9; k++) {
        v[2 * k] = 0.75f * t[k] + 0.25f * t[k + 1];
        v[2 * k + 1] = 0.75f * t[k + 1] + 0.25f * t[k];
    }
    if (ox0 == 0) v[0] = 0.f;
#pragma unroll
    for (int j = 1; j < 18; j++)
        if (ox0 - 1 + j >= W) v[j] = 0.f;
}

struct conv_split_t {
    const void *x2;
    int c_split;
    int up;
    gn_desc gp2;
};

#define TC_CI 16
#define TC_TY 8
#define FW_TZ 2
#define FW_R 4

template <int MT, typename TI, typename TO, typename HT>
__global__ void __launch_bounds__(128, 2)
conv_fwd_tc_k(const TI *__restrict__ x, const HT *__restrict__ wp, const float *__restrict__ b, TO *__restrict__ y,
              int Ci, int D, int H, int W, int Co, int Cop, int Cip, gn_desc gp, double *__restrict__ osum, int Go,
              conv_split_t sp) {
    constexpr int BM = MT * 16, TG = 9, R = FW_R, NTH = 128;
    constexpr int TT_ = (FW_TZ + 2) * 10 * 18;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    HT *sx = (HT *)smem_raw;
    HT *wa = sx + TC_CI * TT_;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wz = warp / (8 / R), wr = (warp % (8 / R)) * R;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * TC_TY;
    int bz = blockIdx.z;
    const int nzt = (D + FW_TZ - 1) / FW_TZ;
    const int oz0 = (bz % nzt) * FW_TZ;
    const int co0 = (bz / nzt) * BM;
    const size_t plane = (size_t)D * H * W;

    float acc[MT][R][2][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
        for (int r = 0; r < R; r++)
            for (int q = 0; q < 2; q++)
                for (int k = 0; k < 4; k++) acc[m][r][q][k] = 0.f;

    for (int ci0 = 0; ci0 < Cip; ci0 += TC_CI) {
        const int k = threadIdx.x & 15, ci = ci0 + k;
        const bool cok = ci < Ci;
        const bool xfull = ox0 + 16 <= W && !(W & 3);
        const bool upc = sp.up && !(sp.x2 && ci >= sp.c_split);
        const TI *xc = (sp.x2 && ci >= sp.c_split)
                           ? (const TI *)sp.x2 + (size_t)(ci - sp.c_split) * plane
                           : x + (size_t)(cok ? ci : 0) * (upc ? (plane >> 3) : plane);
        float ga = 1.f, gb = 0.f;
        bool gtr = false;
        if (cok) {
            if (sp.x2 && sp.gp2.G) {
                if (ci >= sp.c_split) { gn_coef(sp.gp2, ci - sp.c_split, Ci - sp.c_split, &ga, &gb); gtr = true; }
                else if (gp.G) { gn_coef(gp, ci, sp.c_split, &ga, &gb); gtr = true; }
            } else if (gp.G) {
                gn_coef(gp, ci, Ci, &ga, &gb);
                gtr = true;
            }
        }
        for (int rr = threadIdx.x >> 4; rr < (FW_TZ + 2) * 10; rr += NTH / 16) {
            int iz = rr / 10, iy = rr - iz * 10;
            int gz = oz0 - 1 + iz, gyy = oy0 - 1 + iy;
            float v[18];
            HT *dst = sx + (size_t)rr * 18 * TC_CI + k;
            if (cok && upc && gz >= 0 && gz < D && gyy >= 0 && gyy < H) {
                row18_up2(xc, gz, gyy, ox0, D, H, W, v);
#pragma unroll
                for (int j = 0; j < 18; j++) dst[j * TC_CI] = f2h<HT>(v[j]);
            } else if (cok && gz >= 0 && gz < D && gyy >= 0 && gyy < H) {
                const TI *xr = xc + ((size_t)gz * H + gyy) * W + ox0;
                v[0] = ox0 > 0 ? ldv(xr - 1, 0) : 0.f;
                if (xfull) {
#pragma unroll
                    for (int j = 0; j < 4; j++) ld4<TI>(xr + 4 * j, v + 1 + 4 * j);
                } else {
#pragma unroll
                    for (int j = 0; j < 16; j++) v[1 + j] = ox0 + j < W ? ldv(xr, j) : 0.f;
                }
                v[17] = ox0 + 16 < W ? ldv(xr, 16) : 0.f;
                if (gtr) {
#pragma unroll
                    for (int j = 0; j < 18; j++) v[j] = silu_f(v[j] * ga + gb);
                    if (ox0 == 0) v[0] = 0.f;
                    if (ox0 + 16 >= W) {
                        v[17] = 0.f;
                        if (!xfull)
                            for (int j = 0; j < 16; j++)
                                if (ox0 + j >= W) v[1 + j] = 0.f;
                    }
                }
#pragma unroll
                for (int j = 0; j < 18; j++) dst[j * TC_CI] = f2h<HT>(v[j]);
            } else {
#pragma unroll
                for (int j = 0; j < 18; j++) dst[j * TC_CI] = f2h<HT>(0.f);
            }
        }
        __syncthreads();

        auto load_group = [&](int t0, HT *dst) {
            for (int i = threadIdx.x * 4; i < TG * BM * TC_CI; i += NTH * 4) {
                int tt = i / (BM * TC_CI), r = i % (BM * TC_CI), c = r / TC_CI, kk = r % TC_CI;
                *(uint2 *)(dst + i) = *(const uint2 *)(wp + ((size_t)(t0 + tt) * Cop + co0 + c) * Cip + ci0 + kk);
            }
        };
        load_group(0, wa);
        for (int t0 = 0; t0 < 27; t0 += TG) {
            HT *wg = wa + ((t0 / TG) & 1) * (TG * BM * TC_CI);
            __syncthreads();
            if (t0 + TG < 27) load_group(t0 + TG, wa + (((t0 / TG) + 1) & 1) * (TG * BM * TC_CI));
            const int kz = t0 / 9;
#pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                unsigned bf[R + 2][4];
#pragma unroll
                for (int rr = 0; rr < R + 2; rr++) {
                    int mat = lane >> 3, q = mat >> 1, kh = mat & 1;
                    int pos = ((wz + kz) * 10 + wr + rr) * 18 + kx + q * 8 + (lane & 7);
                    ldmatrix_x4(bf[rr], sx + pos * TC_CI + kh * 8);
                }
#pragma unroll
                for (int ky = 0; ky < 3; ky++) {
                    const int tt = ky * 3 + kx;
#pragma unroll
                    for (int m = 0; m < MT; m++) {
                        unsigned af[4];
                        int mat = lane >> 3;
                        ldmatrix_x4(af, wg + (tt * BM + m * 16 + (mat & 1) * 8 + (lane & 7)) * TC_CI + (mat >> 1) * 8);
#pragma unroll
                        for (int r = 0; r < R; r++) {
                            mma16816<HT>(acc[m][r][0], af, bf[r + ky]);
                            mma16816<HT>(acc[m][r][1], af, bf[r + ky] + 2);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    float *cs = (float *)smem_raw;
    if (osum) {
        __syncthreads();
        for (int i = threadIdx.x; i < 2 * BM; i += NTH) cs[i] = 0.f;
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int co = co0 + m * 16 + g + 8 * h;
            float ps = 0.f, pss = 0.f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                int oz = oz0 + wz, oy = oy0 + wr + r;
                if (oz >= D || oy >= H || co >= Co) continue;
                float bias = b ? b[co] : 0.f;
                TO *yp = y + ((size_t)co * D + oz) * H * W + (size_t)oy * W;
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    int ox = ox0 + q * 8 + 2 * t;
                    float v0 = acc[m][r][q][2 * h] + bias;
                    float v1 = acc[m][r][q][2 * h + 1] + bias;
                    if (!(W & 1) && ox + 1 < W) {
                        stv2(yp, (size_t)ox, v0, v1);
                        ps += v0 + v1;
                        pss += v0 * v0 + v1 * v1;
                    } else {
                        if (ox < W) { stv(yp, (size_t)ox, v0); ps += v0; pss += v0 * v0; }
                        if (ox + 1 < W) { stv(yp, (size_t)(ox + 1), v1); ps += v1; pss += v1 * v1; }
                    }
                }
            }
            if (osum) {
                ps += __shfl_xor_sync(0xffffffff, ps, 1);
                ps += __shfl_xor_sync(0xffffffff, ps, 2);
                pss += __shfl_xor_sync(0xffffffff, pss, 1);
                pss += __shfl_xor_sync(0xffffffff, pss, 2);
                if (t == 0) {
                    atomicAdd(&cs[m * 16 + g + 8 * h], ps);
                    atomicAdd(&cs[BM + m * 16 + g + 8 * h], pss);
                }
            }
        }
    if (osum) {
        __syncthreads();
        if (threadIdx.x < BM && co0 + (int)threadIdx.x < Co) {
            int cpg = Co / Go;
            int ng = (co0 + threadIdx.x) / cpg;
            atomicAdd(&osum[2 * ng], (double)cs[threadIdx.x]);
            atomicAdd(&osum[2 * ng + 1], (double)cs[BM + threadIdx.x]);
        }
    }
}

/* ---------------- Universal FP32 SIMT Forward Kernel ---------------- */

template <typename TI>
__global__ void __launch_bounds__(256)
conv_fwd_fp32_k(const TI *__restrict__ x, const float *__restrict__ w, const float *__restrict__ b,
                float *__restrict__ y, int Ci, int D, int H, int W, int Co, gn_desc gp, double *__restrict__ osum,
                int Go, conv_split_t sp) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int bz = blockIdx.z;
    int oz = bz % D;
    int co = bz / D;
    if (ox >= W || oy >= H || co >= Co) return;

    const size_t plane = (size_t)D * H * W;
    float acc = b ? b[co] : 0.f;
    for (int ci = 0; ci < Ci; ci++) {
        const bool upc = sp.up && !(sp.x2 && ci >= sp.c_split);
        const TI *xc = (sp.x2 && ci >= sp.c_split)
                           ? (const TI *)sp.x2 + (size_t)(ci - sp.c_split) * plane
                           : x + (size_t)ci * (upc ? (plane >> 3) : plane);
        float ga = 1.f, gb = 0.f;
        bool gtr = false;
        if (sp.x2 && sp.gp2.G) {
            if (ci >= sp.c_split) { gn_coef(sp.gp2, ci - sp.c_split, Ci - sp.c_split, &ga, &gb); gtr = true; }
            else if (gp.G) { gn_coef(gp, ci, sp.c_split, &ga, &gb); gtr = true; }
        } else if (gp.G) {
            gn_coef(gp, ci, Ci, &ga, &gb);
            gtr = true;
        }
        const float *wcc = w + ((size_t)co * Ci + ci) * 27;
        for (int kz = 0; kz < 3; kz++) {
            int gz = oz - 1 + kz;
            if (gz < 0 || gz >= D) continue;
            for (int ky = 0; ky < 3; ky++) {
                int gy = oy - 1 + ky;
                if (gy < 0 || gy >= H) continue;
                for (int kx = 0; kx < 3; kx++) {
                    int gx = ox - 1 + kx;
                    if (gx < 0 || gx >= W) continue;
                    float v = 0.f;
                    if (upc) {
                        int Dc = D >> 1, Hc = H >> 1, Wc = W >> 1;
                        int mz0 = gz >> 1, mz1 = min(max(mz0 + ((gz & 1) ? 1 : -1), 0), Dc - 1);
                        int my0 = gy >> 1, my1 = min(max(my0 + ((gy & 1) ? 1 : -1), 0), Hc - 1);
                        int mx0 = gx >> 1, mx1 = min(max(mx0 + ((gx & 1) ? 1 : -1), 0), Wc - 1);
                        int mzs[2] = {mz0, mz1}, mys[2] = {my0, my1}, mxs[2] = {mx0, mx1};
                        for (int a = 0; a < 2; a++)
                            for (int b2 = 0; b2 < 2; b2++)
                                for (int c2 = 0; c2 < 2; c2++) {
                                    float w3 = (a ? 0.25f : 0.75f) * (b2 ? 0.25f : 0.75f) * (c2 ? 0.25f : 0.75f);
                                    v += w3 * ldv(xc, ((size_t)mzs[a] * Hc + mys[b2]) * Wc + mxs[c2]);
                                }
                    } else {
                        v = ldv(xc, ((size_t)gz * H + gy) * W + gx);
                        if (gtr) v = silu_f(v * ga + gb);
                    }
                    acc = fmaf(wcc[(kz * 3 + ky) * 3 + kx], v, acc);
                }
            }
        }
    }
    y[((size_t)co * D + oz) * H * W + (size_t)oy * W + ox] = acc;
    if (osum) {
        int cpg = Co / Go;
        int ng = co / cpg;
        atomicAdd(&osum[2 * ng], (double)acc);
        atomicAdd(&osum[2 * ng + 1], (double)acc * (double)acc);
    }
}

/* ---------------- Blackwell sm_120a MXFP8 (mxf8f6f4) Forward Kernel ---------------- */

#if UFSM_HAS_SM120A
__device__ __forceinline__ int mx_exp_d(float amax) {
    unsigned u = __float_as_uint(amax * (1.f / 448.f));
    if ((u & 0x7fffffffu) > 0x7f800000u) return 128;
    int e = (int)((u >> 23) & 0xff) - 127 + ((u & 0x7fffff) != 0);
    return max(-126, min(126, e));
}
__device__ __forceinline__ float exp2i_d(int e) { return __uint_as_float((unsigned)(127 + e) << 23); }

__global__ void prep_w8_k(const float *__restrict__ w, uint8_t *__restrict__ wq, uint8_t *__restrict__ wsc,
                          int Co, int Ci, int Cop, int Cip) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const int nch = Cip / 32;
    size_t blk = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t tot_blk = (size_t)27 * Cop * nch;
    if (blk >= tot_blk) return;
    int ch = (int)(blk % nch);
    int co = (int)((blk / nch) % Cop);
    int tap = (int)(blk / ((size_t)Cop * nch));
    float v[32], amax = 0.f;
    for (int k = 0; k < 32; k++) {
        int ci = ch * 32 + k;
        v[k] = (co < Co && ci < Ci) ? w[((size_t)co * Ci + ci) * 27 + tap] : 0.f;
        amax = fmaxf(amax, fabsf(v[k]));
    }
    int e = mx_exp_d(amax);
    float m = exp2i_d(-e);
    wsc[blk] = (uint8_t)(e + 127);
    uint4 *dst = (uint4 *)(wq + blk * 32);
    auto cvt4 = [](float a, float b, float c, float d) -> unsigned {
        unsigned short lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b), "f"(a));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
        return (unsigned)lo | ((unsigned)hi << 16);
    };
    dst[0] = make_uint4(cvt4(v[0] * m, v[1] * m, v[2] * m, v[3] * m), cvt4(v[4] * m, v[5] * m, v[6] * m, v[7] * m),
                        cvt4(v[8] * m, v[9] * m, v[10] * m, v[11] * m), cvt4(v[12] * m, v[13] * m, v[14] * m, v[15] * m));
    dst[1] = make_uint4(cvt4(v[16] * m, v[17] * m, v[18] * m, v[19] * m), cvt4(v[20] * m, v[21] * m, v[22] * m, v[23] * m),
                        cvt4(v[24] * m, v[25] * m, v[26] * m, v[27] * m), cvt4(v[28] * m, v[29] * m, v[30] * m, v[31] * m));
#endif
}

template <int MT, typename TI, typename TO>
__global__ void __launch_bounds__(256, 2)
conv_fwd_mxf8_k(const TI *__restrict__ x, const uint8_t *__restrict__ wq, const uint8_t *__restrict__ wsc,
                const float *__restrict__ b, TO *__restrict__ y, int Ci, int D, int H, int W, int Co, int Cop, int Cip,
                gn_desc gp, double *__restrict__ osum, int Go, conv_split_t sp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int BM = MT * 16, TG = 9, TZ = 2, RZ = 1, NR = 2, TT = (TZ + 2) * 180;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint8_t *sx = smem_raw;
    uint8_t *sxs = sx + TT * 32;
    uint8_t *wa = sxs + ((TT + 127) & ~127);
    uint8_t *was = wa + TG * BM * 32;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wz = warp >> 2, wr = (warp & 3) * 2;
    const int ox0 = blockIdx.x * 16, oy0 = blockIdx.y * 8;
    int bz = blockIdx.z;
    const int nzt = (D + TZ - 1) / TZ;
    const int oz0 = (bz % nzt) * TZ;
    const int co0 = (bz / nzt) * BM;
    const int nch = Cip / 32;
    const size_t plane = (size_t)D * H * W;

    auto sw16 = [](int row, int h) -> int { return row * 32 + ((h ^ ((row >> 2) & 1)) << 4); };
    auto cvt4 = [](float a, float b2, float c, float d) -> unsigned {
        unsigned short lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(b2), "f"(a));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(d), "f"(c));
        return (unsigned)lo | ((unsigned)hi << 16);
    };

    float acc[MT][NR][2][4];
#pragma unroll
    for (int m = 0; m < MT; m++)
        for (int r = 0; r < NR; r++)
            for (int q = 0; q < 2; q++)
                for (int k = 0; k < 4; k++) acc[m][r][q][k] = 0.f;

    for (int ci0 = 0; ci0 < Cip; ci0 += 32) {
        __syncthreads();
        for (int pos = threadIdx.x; pos < TT; pos += 256) {
            int ix = pos % 18, iy = (pos / 18) % 10, iz = pos / 180;
            int gz = oz0 - 1 + iz, gy = oy0 - 1 + iy, gx = ox0 - 1 + ix;
            bool inb = gz >= 0 && gz < D && gy >= 0 && gy < H && gx >= 0 && gx < W;
            float v[32], amax = 0.f;
#pragma unroll
            for (int k = 0; k < 32; k++) {
                int ci = ci0 + k;
                float val = 0.f;
                if (inb && ci < Ci) {
                    const bool upc = sp.up && !(sp.x2 && ci >= sp.c_split);
                    const TI *xc = (sp.x2 && ci >= sp.c_split)
                                       ? (const TI *)sp.x2 + (size_t)(ci - sp.c_split) * plane
                                       : x + (size_t)ci * (upc ? (plane >> 3) : plane);
                    if (upc) {
                        int Dc = D >> 1, Hc = H >> 1, Wc = W >> 1;
                        int mz0 = gz >> 1, mz1 = min(max(mz0 + ((gz & 1) ? 1 : -1), 0), Dc - 1);
                        int my0 = gy >> 1, my1 = min(max(my0 + ((gy & 1) ? 1 : -1), 0), Hc - 1);
                        int mx0 = gx >> 1, mx1 = min(max(mx0 + ((gx & 1) ? 1 : -1), 0), Wc - 1);
                        int mzs[2] = {mz0, mz1}, mys[2] = {my0, my1}, mxs[2] = {mx0, mx1};
                        for (int a = 0; a < 2; a++)
                            for (int b2 = 0; b2 < 2; b2++)
                                for (int c2 = 0; c2 < 2; c2++) {
                                    float w3 = (a ? 0.25f : 0.75f) * (b2 ? 0.25f : 0.75f) * (c2 ? 0.25f : 0.75f);
                                    val += w3 * ldv(xc, ((size_t)mzs[a] * Hc + mys[b2]) * Wc + mxs[c2]);
                                }
                    } else {
                        val = ldv(xc, ((size_t)gz * H + gy) * W + gx);
                        float ga = 1.f, gb = 0.f;
                        if (sp.x2 && sp.gp2.G) {
                            if (ci >= sp.c_split) { gn_coef(sp.gp2, ci - sp.c_split, Ci - sp.c_split, &ga, &gb); val = silu_f(val * ga + gb); }
                            else if (gp.G) { gn_coef(gp, ci, sp.c_split, &ga, &gb); val = silu_f(val * ga + gb); }
                        } else if (gp.G) {
                            gn_coef(gp, ci, Ci, &ga, &gb);
                            val = silu_f(val * ga + gb);
                        }
                    }
                }
                v[k] = val;
                amax = fmaxf(amax, fabsf(val));
            }
            int e = mx_exp_d(amax);
            float m = exp2i_d(-e);
            *(uint4 *)(sx + sw16(pos, 0)) = make_uint4(
                cvt4(v[0] * m, v[1] * m, v[2] * m, v[3] * m), cvt4(v[4] * m, v[5] * m, v[6] * m, v[7] * m),
                cvt4(v[8] * m, v[9] * m, v[10] * m, v[11] * m), cvt4(v[12] * m, v[13] * m, v[14] * m, v[15] * m));
            *(uint4 *)(sx + sw16(pos, 1)) = make_uint4(
                cvt4(v[16] * m, v[17] * m, v[18] * m, v[19] * m), cvt4(v[20] * m, v[21] * m, v[22] * m, v[23] * m),
                cvt4(v[24] * m, v[25] * m, v[26] * m, v[27] * m), cvt4(v[28] * m, v[29] * m, v[30] * m, v[31] * m));
            sxs[pos] = (uint8_t)(e + 127);
        }
        for (int t0 = 0; t0 < 27; t0 += TG) {
            if (t0) __syncthreads();
            for (int i = threadIdx.x; i < TG * BM * 2; i += 256) {
                int tt = i / (BM * 2), r = i % (BM * 2), c = r >> 1, h = r & 1;
                *(uint4 *)(wa + tt * BM * 32 + sw16(c, h)) =
                    __ldg((const uint4 *)(wq + ((size_t)(t0 + tt) * Cop + co0 + c) * Cip + ci0 + h * 16));
            }
            for (int i = threadIdx.x; i < TG * BM; i += 256) {
                int tt = i / BM, c = i % BM;
                was[i] = wsc[((size_t)(t0 + tt) * Cop + co0 + c) * nch + ci0 / 32];
            }
            __syncthreads();
#pragma unroll
            for (int tt = 0; tt < TG; tt++) {
                int tap = t0 + tt, kz = tap / 9, ky = (tap / 3) % 3, kx = tap % 3;
                unsigned bfr[NR][4], sb[NR][2];
#pragma unroll
                for (int r = 0; r < NR; r++) {
                    int mat = lane >> 3, q = mat >> 1, kh = mat & 1;
                    int rowp = ((wz * RZ + (r >> 1) + kz) * 10 + wr + (r & 1) + ky) * 18 + kx;
                    int pos = rowp + q * 8 + (lane & 7);
                    ldmatrix_x4(bfr[r], sx + sw16(pos, kh));
                    sb[r][0] = sxs[rowp + g];
                    sb[r][1] = sxs[rowp + 8 + g];
                }
#pragma unroll
                for (int m = 0; m < MT; m++) {
                    unsigned af[4];
                    int mat = lane >> 3, row = m * 16 + (mat & 1) * 8 + (lane & 7);
                    ldmatrix_x4(af, wa + tt * BM * 32 + sw16(row, mat >> 1));
                    unsigned sa = was[tt * BM + m * 16 + g + 8 * (t & 1)];
                    auto mma_f8 = [](float *c, const unsigned *a, const unsigned *b2, unsigned sa_, unsigned sb_) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b2[0]), "r"(b2[1]), "r"(sa_), "r"(sb_));
                    };
#pragma unroll
                    for (int r = 0; r < NR; r++) {
                        mma_f8(acc[m][r][0], af, bfr[r], sa, sb[r][0]);
                        mma_f8(acc[m][r][1], af, bfr[r] + 2, sa, sb[r][1]);
                    }
                }
            }
        }
    }

    float *cs = (float *)smem_raw;
    if (osum) {
        __syncthreads();
        for (int i = threadIdx.x; i < 2 * BM; i += 256) cs[i] = 0.f;
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int co = co0 + m * 16 + g + 8 * h;
            float ps = 0.f, pss = 0.f;
#pragma unroll
            for (int r = 0; r < NR; r++) {
                int oz = oz0 + wz * RZ + (r >> 1), oy = oy0 + wr + (r & 1);
                if (oz >= D || oy >= H || co >= Co) continue;
                float bias = b ? b[co] : 0.f;
                TO *yp = y + ((size_t)co * D + oz) * H * W + (size_t)oy * W;
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    int ox = ox0 + q * 8 + 2 * t;
                    float v0 = acc[m][r][q][2 * h] + bias;
                    float v1 = acc[m][r][q][2 * h + 1] + bias;
                    if (!(W & 1) && ox + 1 < W) {
                        stv2(yp, (size_t)ox, v0, v1);
                        ps += v0 + v1;
                        pss += v0 * v0 + v1 * v1;
                    } else {
                        if (ox < W) { stv(yp, (size_t)ox, v0); ps += v0; pss += v0 * v0; }
                        if (ox + 1 < W) { stv(yp, (size_t)(ox + 1), v1); ps += v1; pss += v1 * v1; }
                    }
                }
            }
            if (osum) {
                ps += __shfl_xor_sync(0xffffffff, ps, 1);
                ps += __shfl_xor_sync(0xffffffff, ps, 2);
                pss += __shfl_xor_sync(0xffffffff, pss, 1);
                pss += __shfl_xor_sync(0xffffffff, pss, 2);
                if (t == 0) {
                    atomicAdd(&cs[m * 16 + g + 8 * h], ps);
                    atomicAdd(&cs[BM + m * 16 + g + 8 * h], pss);
                }
            }
        }
    if (osum) {
        __syncthreads();
        if (threadIdx.x < BM && co0 + (int)threadIdx.x < Co) {
            int cpg = Co / Go;
            int ng = (co0 + threadIdx.x) / cpg;
            atomicAdd(&osum[2 * ng], (double)cs[threadIdx.x]);
            atomicAdd(&osum[2 * ng + 1], (double)cs[BM + threadIdx.x]);
        }
    }
#endif
}
#endif

/* ---------------- Handle & Lifecycle ---------------- */

struct conv_weights_d {
    int ci, co, cip, cop, cip32, cop32;
    float *w_fp32;
    void *w_tc;
    uint8_t *w_f8q;
    uint8_t *w_f8sc;
    float *b;
};

struct gn_weights_d {
    int c, G;
    float *gamma;
    float *beta;
};

struct block_weights_d {
    conv_weights_d c1, c2;
    gn_weights_d n1, n2;
};

struct ufsm_up_handle {
    int device;
    int major, minor;
    int prec;     /* resolved: PREC_FP16, PREC_BF16, PREC_MXFP8, PREC_FP32 */
    int use_dog;
    int base_ch;
    int scale;
    char info[256];

    block_weights_d e1, e2, e3, d2, d1, up2;
    float *out_w;
    float out_b;
    float *dog_k[4];
    int dog_r[4];

    /* Lazily-grown workspace for current (D, H, W) */
    int wD, wH, wW;
    double *d_sums;
    float *d_mean[12];
    float *d_rstd[12];
    float *d_z;
    float *d_dog_tmp1;
    float *d_dog_tmp2;
    float *d_dog_acc;
    float *d_dog_g0;
    float *d_dog_g0xy;
    float *d_out;
    void *d_x0;      /* [in_ch, D, H, W] */
    void *d_s1;      /* [C, D, H, W] */
    void *d_s2;      /* [2C, D/2, H/2, W/2] */
    void *d_pool;    /* [2C, D/4, H/4, W/4] (shared for pool1 and pool2) */
    void *d_a1_sm;   /* [4C, D/4, H/4, W/4] */
    void *d_a2_sm;   /* [4C, D/4, H/4, W/4] */
    void *d_u2;      /* [2C, D/2, H/2, W/2] */
    void *d_u1;      /* [C, D, H, W] */
    void *d_up2_a1;  /* [C, sD, sH, sW] */
    void *d_up2_a2;  /* [C, sD, sH, sW] */
};

static int alloc_conv(conv_weights_d &cw, const float *&ptr, int co, int ci, int prec, int major, char *err, int elen) {
    cw.ci = ci;
    cw.co = co;
    cw.cip = pad_up(ci, 16);
    cw.cop = pad_up(co, 16);
    cw.cip32 = pad_up(ci, 32);
    cw.cop32 = pad_up(co, 32);
    size_t wn = (size_t)co * ci * 27;
    CK_RET(cudaMalloc(&cw.w_fp32, wn * sizeof(float)), err, elen);
    CK_RET(cudaMemcpy(cw.w_fp32, ptr, wn * sizeof(float), cudaMemcpyHostToDevice), err, elen);
    ptr += wn;
    CK_RET(cudaMalloc(&cw.b, co * sizeof(float)), err, elen);
    CK_RET(cudaMemcpy(cw.b, ptr, co * sizeof(float), cudaMemcpyHostToDevice), err, elen);
    ptr += co;

    if (prec == PREC_FP16 || prec == PREC_BF16 || prec == PREC_MXFP8) {
        size_t tcn = (size_t)27 * cw.cop * cw.cip;
        CK_RET(cudaMalloc(&cw.w_tc, tcn * 2), err, elen);
        if (prec == PREC_BF16)
            prep_w_tc_k<bf16><<<nblk(tcn, 256), 256>>>(cw.w_fp32, (bf16 *)cw.w_tc, co, ci, cw.cop, cw.cip);
        else
            prep_w_tc_k<f16><<<nblk(tcn, 256), 256>>>(cw.w_fp32, (f16 *)cw.w_tc, co, ci, cw.cop, cw.cip);
    }
#if UFSM_HAS_SM120A
    if (prec == PREC_MXFP8 && major >= 12) {
        size_t nblk32 = (size_t)27 * cw.cop32 * (cw.cip32 / 32);
        CK_RET(cudaMalloc(&cw.w_f8q, nblk32 * 32), err, elen);
        CK_RET(cudaMalloc(&cw.w_f8sc, nblk32), err, elen);
        prep_w8_k<<<nblk(nblk32, 256), 256>>>(cw.w_fp32, cw.w_f8q, cw.w_f8sc, co, ci, cw.cop32, cw.cip32);
    }
#endif
    CK_RET(cudaGetLastError(), err, elen);
    return 0;
}

static int alloc_gn(gn_weights_d &gw, const float *&ptr, int c, char *err, int elen) {
    gw.c = c;
    gw.G = gn_groups(c);
    CK_RET(cudaMalloc(&gw.gamma, c * sizeof(float)), err, elen);
    CK_RET(cudaMemcpy(gw.gamma, ptr, c * sizeof(float), cudaMemcpyHostToDevice), err, elen);
    ptr += c;
    CK_RET(cudaMalloc(&gw.beta, c * sizeof(float)), err, elen);
    CK_RET(cudaMemcpy(gw.beta, ptr, c * sizeof(float), cudaMemcpyHostToDevice), err, elen);
    ptr += c;
    return 0;
}

static int alloc_block(block_weights_d &bw, const float *&ptr, int ci, int co, int prec, int major, char *err, int elen) {
    if (alloc_conv(bw.c1, ptr, co, ci, prec, major, err, elen)) return -1;
    if (alloc_gn(bw.n1, ptr, co, err, elen)) return -1;
    if (alloc_conv(bw.c2, ptr, co, co, prec, major, err, elen)) return -1;
    if (alloc_gn(bw.n2, ptr, co, err, elen)) return -1;
    return 0;
}

static void free_conv(conv_weights_d &cw) {
    if (cw.w_fp32) cudaFree(cw.w_fp32);
    if (cw.w_tc) cudaFree(cw.w_tc);
    if (cw.w_f8q) cudaFree(cw.w_f8q);
    if (cw.w_f8sc) cudaFree(cw.w_f8sc);
    if (cw.b) cudaFree(cw.b);
}
static void free_gn(gn_weights_d &gw) {
    if (gw.gamma) cudaFree(gw.gamma);
    if (gw.beta) cudaFree(gw.beta);
}
static void free_block(block_weights_d &bw) {
    free_conv(bw.c1); free_gn(bw.n1);
    free_conv(bw.c2); free_gn(bw.n2);
}

static void free_workspace(ufsm_up_handle *h) {
    for (int i = 0; i < 12; i++) {
        if (h->d_mean[i]) cudaFree(h->d_mean[i]);
        if (h->d_rstd[i]) cudaFree(h->d_rstd[i]);
        h->d_mean[i] = h->d_rstd[i] = nullptr;
    }
    auto fr = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
    fr(h->d_sums); fr(h->d_z); fr(h->d_dog_tmp1); fr(h->d_dog_tmp2); fr(h->d_dog_acc); fr(h->d_dog_g0); fr(h->d_dog_g0xy); fr(h->d_out);
    fr(h->d_x0); fr(h->d_s1); fr(h->d_s2); fr(h->d_pool); fr(h->d_a1_sm); fr(h->d_a2_sm);
    fr(h->d_u2); fr(h->d_u1); fr(h->d_up2_a1); fr(h->d_up2_a2);
    h->wD = h->wH = h->wW = 0;
}

static int ensure_workspace(ufsm_up_handle *h, int D, int H, int W, char *err, int elen) {
    if (h->wD == D && h->wH == H && h->wW == W) return 0;
    free_workspace(h);
    size_t esz = (h->prec == PREC_FP32) ? 4 : 2;
    size_t c = (size_t)h->base_ch;
    size_t p1 = (size_t)D * H * W;
    size_t p2 = (size_t)(D / 2) * (H / 2) * (W / 2);
    size_t p4 = (size_t)(D / 4) * (H / 4) * (W / 4);
    size_t ps = (size_t)(D * h->scale) * (H * h->scale) * (W * h->scale);
    int in_ch = h->use_dog ? 2 : 1;

    CK_RET(cudaMalloc(&h->d_sums, 2 * GN_G * sizeof(double)), err, elen);
    for (int i = 0; i < 12; i++) {
        CK_RET(cudaMalloc(&h->d_mean[i], GN_G * sizeof(float)), err, elen);
        CK_RET(cudaMalloc(&h->d_rstd[i], GN_G * sizeof(float)), err, elen);
    }
    CK_RET(cudaMalloc(&h->d_z, p1 * sizeof(float)), err, elen);
    if (h->use_dog) {
        CK_RET(cudaMalloc(&h->d_dog_tmp1, p1 * sizeof(float)), err, elen);
        CK_RET(cudaMalloc(&h->d_dog_tmp2, p1 * sizeof(float)), err, elen);
        CK_RET(cudaMalloc(&h->d_dog_acc, p1 * sizeof(float)), err, elen);
        if (h->use_dog == 3 || h->use_dog == 4) CK_RET(cudaMalloc(&h->d_dog_g0, p1 * sizeof(float)), err, elen);
        if (h->use_dog == 4) CK_RET(cudaMalloc(&h->d_dog_g0xy, p1 * sizeof(float)), err, elen);
    }
    CK_RET(cudaMalloc(&h->d_out, ps * sizeof(float)), err, elen);
    CK_RET(cudaMalloc(&h->d_x0, (size_t)in_ch * p1 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_s1, c * p1 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_s2, 2 * c * p2 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_pool, 2 * c * p4 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_a1_sm, 4 * c * p4 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_a2_sm, 4 * c * p4 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_u2, 2 * c * p2 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_u1, c * p1 * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_up2_a1, c * ps * esz), err, elen);
    CK_RET(cudaMalloc(&h->d_up2_a2, c * ps * esz), err, elen);

    h->wD = D; h->wH = H; h->wW = W;
    return 0;
}

/* ---------------- Dispatch Helpers ---------------- */

static void launch_conv(ufsm_up_handle *h, const void *x, const conv_weights_d &cw, void *y, int D, int H, int W,
                        gn_desc gp, int gn_slot, conv_split_t sp) {
    int Go = (gn_slot >= 0) ? gn_groups(cw.co) : 0;
    double *osum = (gn_slot >= 0) ? h->d_sums : nullptr;
    if (osum) cudaMemsetAsync(osum, 0, (size_t)2 * Go * sizeof(double));

    bool use_f8 = false;
#if UFSM_HAS_SM120A
    use_f8 = (h->prec == PREC_MXFP8 && h->major >= 12 && cw.w_f8q != nullptr && cw.ci >= 16);
#endif
    if (use_f8) {
#if UFSM_HAS_SM120A
        int mt = (cw.cop32 % 32 == 0) ? 2 : 1;
        int bm = mt * 16;
        dim3 grid((W + 15) / 16, (H + 7) / 8, (cw.cop32 / bm) * ((D + 1) / 2));
        size_t smem = (size_t)4 * 180 * 32 + ((4 * 180 + 127) & ~127) + 9 * bm * 32 + 9 * bm + 256;
        if (mt == 2)
            conv_fwd_mxf8_k<2, f16, f16><<<grid, 256, smem>>>((const f16 *)x, cw.w_f8q, cw.w_f8sc, cw.b, (f16 *)y,
                                                               cw.ci, D, H, W, cw.co, cw.cop32, cw.cip32, gp, osum, Go, sp);
        else
            conv_fwd_mxf8_k<1, f16, f16><<<grid, 256, smem>>>((const f16 *)x, cw.w_f8q, cw.w_f8sc, cw.b, (f16 *)y,
                                                               cw.ci, D, H, W, cw.co, cw.cop32, cw.cip32, gp, osum, Go, sp);
#endif
    } else if (h->prec == PREC_FP16 || h->prec == PREC_MXFP8) {
        int mt = (cw.cop % 64 == 0) ? 4 : (cw.cop % 32 == 0 ? 2 : 1);
        int bm = mt * 16;
        dim3 grid((W + 15) / 16, (H + TC_TY - 1) / TC_TY, (cw.cop / bm) * ((D + FW_TZ - 1) / FW_TZ));
        size_t smem = (size_t)(FW_TZ + 2) * 10 * 18 * TC_CI * 2 + (size_t)2 * 9 * bm * TC_CI * 2;
        if (mt == 4) {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<4, f16, f16, f16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<4, f16, f16, f16><<<grid, 128, smem>>>((const f16 *)x, (const f16 *)cw.w_tc, cw.b, (f16 *)y,
                                                                 cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        } else if (mt == 2) {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<2, f16, f16, f16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<2, f16, f16, f16><<<grid, 128, smem>>>((const f16 *)x, (const f16 *)cw.w_tc, cw.b, (f16 *)y,
                                                                 cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        } else {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<1, f16, f16, f16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<1, f16, f16, f16><<<grid, 128, smem>>>((const f16 *)x, (const f16 *)cw.w_tc, cw.b, (f16 *)y,
                                                                 cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        }
    } else if (h->prec == PREC_BF16) {
        int mt = (cw.cop % 64 == 0) ? 4 : (cw.cop % 32 == 0 ? 2 : 1);
        int bm = mt * 16;
        dim3 grid((W + 15) / 16, (H + TC_TY - 1) / TC_TY, (cw.cop / bm) * ((D + FW_TZ - 1) / FW_TZ));
        size_t smem = (size_t)(FW_TZ + 2) * 10 * 18 * TC_CI * 2 + (size_t)2 * 9 * bm * TC_CI * 2;
        if (mt == 4) {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<4, bf16, bf16, bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<4, bf16, bf16, bf16><<<grid, 128, smem>>>((const bf16 *)x, (const bf16 *)cw.w_tc, cw.b, (bf16 *)y,
                                                                    cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        } else if (mt == 2) {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<2, bf16, bf16, bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<2, bf16, bf16, bf16><<<grid, 128, smem>>>((const bf16 *)x, (const bf16 *)cw.w_tc, cw.b, (bf16 *)y,
                                                                    cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        } else {
            if (smem > 49152) cudaFuncSetAttribute(conv_fwd_tc_k<1, bf16, bf16, bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            conv_fwd_tc_k<1, bf16, bf16, bf16><<<grid, 128, smem>>>((const bf16 *)x, (const bf16 *)cw.w_tc, cw.b, (bf16 *)y,
                                                                    cw.ci, D, H, W, cw.co, cw.cop, cw.cip, gp, osum, Go, sp);
        }
    } else {
        dim3 block(8, 8, 1);
        dim3 grid((W + 7) / 8, (H + 7) / 8, D * cw.co);
        conv_fwd_fp32_k<float><<<grid, block>>>((const float *)x, cw.w_fp32, cw.b, (float *)y,
                                                cw.ci, D, H, W, cw.co, gp, osum, Go, sp);
    }

    if (gn_slot >= 0) {
        size_t len = (size_t)(cw.co / Go) * D * H * W;
        gn_finalize_k<<<1, 32>>>(h->d_sums, Go, len, GN_EPS, h->d_mean[gn_slot], h->d_rstd[gn_slot]);
    }
}

static gn_desc make_gn(const ufsm_up_handle *h, const gn_weights_d &gw, int slot) {
    return gn_desc{gw.gamma, gw.beta, h->d_mean[slot], h->d_rstd[slot], gw.G};
}

/* ---------------- Public C ABI ---------------- */

extern "C" {

ufsm_up_handle *ufsm_up_create(int device, int prec, int use_dog, int base_ch, int scale,
                               const float *flat_weights, int n_floats, char *err_buf, int err_len) {
    CK_NULL(cudaSetDevice(device), err_buf, err_len);
    cudaDeviceProp prop{};
    CK_NULL(cudaGetDeviceProperties(&prop, device), err_buf, err_len);

    int maj = prop.major, min = prop.minor;
    int rprec = prec;
    if (rprec == PREC_AUTO) {
        rprec = (maj >= 8) ? PREC_FP16 : PREC_FP32;
    } else if (rprec == PREC_MXFP8) {
        if (maj < 12 || !UFSM_HAS_SM120A) {
            if (err_buf && err_len > 0)
                snprintf(err_buf, err_len,
                         "mxfp8 requires Blackwell sm_120a (RTX 50-series) + CUDA >= 12.8; got %s (sm_%d%d)",
                         prop.name, maj, min);
            return nullptr;
        }
    } else if ((rprec == PREC_FP16 || rprec == PREC_BF16) && maj < 8) {
        rprec = PREC_FP32;
    }

    auto *h = (ufsm_up_handle *)calloc(1, sizeof(ufsm_up_handle));
    if (!h) return nullptr;
    h->device = device;
    h->major = maj;
    h->minor = min;
    h->prec = rprec;
    h->use_dog = use_dog;
    h->base_ch = base_ch;
    h->scale = scale;

    const char *pnames[] = {"auto", "fp16", "bf16", "mxfp8", "fp32"};
    snprintf(h->info, sizeof(h->info), "%.128s (sm_%d%d) | %s", prop.name, maj, min, pnames[rprec]);

    int in_ch = h->use_dog ? 2 : 1;
    int c = base_ch;
    const float *ptr = flat_weights;

    if (alloc_block(h->e1, ptr, in_ch, c, rprec, maj, err_buf, err_len) ||
        alloc_block(h->e2, ptr, c, 2 * c, rprec, maj, err_buf, err_len) ||
        alloc_block(h->e3, ptr, 2 * c, 4 * c, rprec, maj, err_buf, err_len) ||
        alloc_block(h->d2, ptr, 6 * c, 2 * c, rprec, maj, err_buf, err_len) ||
        alloc_block(h->d1, ptr, 3 * c, c, rprec, maj, err_buf, err_len) ||
        (scale == 2 && alloc_block(h->up2, ptr, c, c, rprec, maj, err_buf, err_len))) {
        return nullptr;
    }
    CK_NULL(cudaMalloc(&h->out_w, c * sizeof(float)), err_buf, err_len);
    CK_NULL(cudaMemcpy(h->out_w, ptr, c * sizeof(float), cudaMemcpyHostToDevice), err_buf, err_len);
    ptr += c;
    h->out_b = *ptr++;

    if ((int)(ptr - flat_weights) != n_floats) {
        if (err_buf && err_len > 0)
            snprintf(err_buf, err_len, "Weight count mismatch: consumed %ld vs expected %d",
                     (long)(ptr - flat_weights), n_floats);
        return nullptr;
    }

    const double sigmas[4] = {0.6, 1.2, 2.5, 5.0};
    for (int i = 0; i < 4; i++) {
        int r = (int)ceil(3.5 * sigmas[i]);
        h->dog_r[i] = r;
        int len = 2 * r + 1;
        float k_host[64];
        double s = 0.0;
        for (int t = -r; t <= r; t++) {
            double v = exp(-0.5 * (t / sigmas[i]) * (t / sigmas[i]));
            k_host[t + r] = (float)v;
            s += v;
        }
        for (int t = 0; t < len; t++) k_host[t] = (float)(k_host[t] / s);
        CK_NULL(cudaMalloc(&h->dog_k[i], len * sizeof(float)), err_buf, err_len);
        CK_NULL(cudaMemcpy(h->dog_k[i], k_host, len * sizeof(float), cudaMemcpyHostToDevice), err_buf, err_len);
    }
    return h;
}

int ufsm_up_run(ufsm_up_handle *h, const float *h_in, int D, int H, int W, float *h_out, char *err_buf, int err_len) {
    if (!h) return -1;
    if ((D & 3) || (H & 3) || (W & 3)) {
        if (err_buf && err_len > 0)
            snprintf(err_buf, err_len, "Input dims (%d, %d, %d) must be multiples of 4", D, H, W);
        return -1;
    }
    CK_RET(cudaSetDevice(h->device), err_buf, err_len);
    if (ensure_workspace(h, D, H, W, err_buf, err_len)) return -1;

    size_t p1 = (size_t)D * H * W;
    size_t ps = (size_t)(D * h->scale) * (H * h->scale) * (W * h->scale);
    CK_RET(cudaMemcpy(h->d_z, h_in, p1 * sizeof(float), cudaMemcpyHostToDevice), err_buf, err_len);

    if (h->use_dog == 4) {
        /* 2-axis Anisotropic Auto-DoG (ANISO6): ZERO extra blurs! Separates XY vs Z high-freq sharpness per cube. */
        dim3 b3(16, 16, 1);
        dim3 g3((W + 15) / 16, (H + 15) / 16, D);
        blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[0], h->dog_r[0]);
        blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_g0xy, D, H, W, h->dog_k[0], h->dog_r[0]);
        blur_z_write_k<<<g3, b3>>>(h->d_dog_g0xy, h->d_dog_g0, D, H, W, h->dog_k[0], h->dog_r[0]);

        blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[2], h->dog_r[2]);
        blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[2], h->dog_r[2]);
        blur_z_write_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_acc, D, H, W, h->dog_k[2], h->dog_r[2]);

        CK_RET(cudaMemset(h->d_sums, 0, 6 * sizeof(double)), err_buf, err_len);
        int nblocks = (int)((p1 + 255) / 256);
        if (nblocks > 1024) nblocks = 1024;
        aniso_stats_k<<<nblocks, 256>>>(h->d_z, h->d_dog_g0xy, h->d_dog_g0, h->d_dog_acc, p1, h->d_sums);
        double h_sums[6];
        CK_RET(cudaMemcpy(h_sums, h->d_sums, 6 * sizeof(double), cudaMemcpyDeviceToHost), err_buf, err_len);
        double dn = (double)p1;
        double denom = (dn > 1.0) ? (dn - 1.0) : 1.0;
        double va = (h_sums[1] - h_sums[0] * h_sums[0] / dn) / denom;
        double vb = (h_sums[3] - h_sums[2] * h_sums[2] / dn) / denom;
        double vc = (h_sums[5] - h_sums[4] * h_sums[4] / dn) / denom;
        double sd_xy = sqrt(va > 0.0 ? va : 0.0);
        double sd_z  = sqrt(vb > 0.0 ? vb : 0.0);
        double sd_r  = sqrt(vc > 0.0 ? vc : 0.0);
        double axy = (sd_xy / (sd_r + 1e-8) - 0.200) / 0.141;
        double az  = (sd_z  / (sd_r + 1e-8) - 0.068) / 0.043;
        if (axy < 0.0) axy = 0.0; else if (axy > 1.0) axy = 1.0;
        if (az  < 0.0) az  = 0.0; else if (az  > 1.0) az  = 1.0;
        const double wo[6] = {1.7787, 0.4032, 1.1250, 0.4112, 1.0970, 1.0755};
        const double wv[6] = {0.5588, 0.3639, 0.9662, 0.7539, 1.2745, 1.3299};
        double w[6];
        w[0] = (1.0 - axy) * wo[0] + axy * wv[0];
        w[1] = (1.0 - az ) * wo[1] + az  * wv[1];
        for (int i = 2; i < 6; i++) w[i] = (1.0 - axy) * wo[i] + axy * wv[i];
        float cz    = (float)w[0];
        float cg0xy = (float)(w[1] - w[0]);
        float cg0   = (float)(w[2] - w[1]);
        float cg1   = (float)(w[3] - w[2]);
        float cg2   = (float)(w[4] - w[3]);
        float cg3   = (float)(w[5] - w[4]);
        combine_aniso_k<<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_g0xy, h->d_dog_g0, h->d_dog_acc, p1, cz, cg0xy, cg0, cg2);
        const int rem[2] = {1, 3};
        const float rc[2] = {cg1, cg3};
        for (int j = 0; j < 2; j++) {
            int i = rem[j];
            int r = h->dog_r[i];
            blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[i], r);
            blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[i], r);
            blur_z_accum_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_acc, D, H, W, h->dog_k[i], r, rc[j]);
        }
    } else if (h->use_dog == 3) {
        /* Auto-DoG: compute g0 (sigma=0.6) & g2 (sigma=2.5), measure s=std(z-g0)/std(g0-g2), blend DOG_OLD <-> DOG_VCT */
        dim3 b3(16, 16, 1);
        dim3 g3((W + 15) / 16, (H + 15) / 16, D);
        blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[0], h->dog_r[0]);
        blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[0], h->dog_r[0]);
        blur_z_write_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_g0, D, H, W, h->dog_k[0], h->dog_r[0]);

        blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[2], h->dog_r[2]);
        blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[2], h->dog_r[2]);
        blur_z_write_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_acc, D, H, W, h->dog_k[2], h->dog_r[2]);

        CK_RET(cudaMemset(h->d_sums, 0, 4 * sizeof(double)), err_buf, err_len);
        int nblocks = (int)((p1 + 255) / 256);
        if (nblocks > 1024) nblocks = 1024;
        autodog_stats_k<<<nblocks, 256>>>(h->d_z, h->d_dog_g0, h->d_dog_acc, p1, h->d_sums);
        double h_sums[4];
        CK_RET(cudaMemcpy(h_sums, h->d_sums, 4 * sizeof(double), cudaMemcpyDeviceToHost), err_buf, err_len);
        double dn = (double)p1;
        double denom = (dn > 1.0) ? (dn - 1.0) : 1.0;
        double va = (h_sums[1] - h_sums[0] * h_sums[0] / dn) / denom;
        double vb = (h_sums[3] - h_sums[2] * h_sums[2] / dn) / denom;
        double sd_a = sqrt(va > 0.0 ? va : 0.0);
        double sd_b = sqrt(vb > 0.0 ? vb : 0.0);
        double sv = sd_a / (sd_b + 1e-8);
        double alpha = (sv - 0.27) / 0.13;
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;
        const double co[5] = {2.981, -3.092, 0.928, 0.153, 0.174};
        const double cv[5] = {0.474,  0.500, -0.217, 0.553, 0.056};
        float cc[5];
        for (int i = 0; i < 5; i++) cc[i] = (float)((1.0 - alpha) * co[i] + alpha * cv[i]);
        combine_autodog_k<<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_g0, h->d_dog_acc, p1, cc[0], cc[1], cc[3]);
        /* Accumulate remaining two scales: i=1 (sigma=1.2) and i=3 (sigma=5.0) */
        const int rem[2] = {1, 3};
        const float rc[2] = {cc[2], cc[4]};
        for (int j = 0; j < 2; j++) {
            int i = rem[j];
            int r = h->dog_r[i];
            blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[i], r);
            blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[i], r);
            blur_z_accum_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_acc, D, H, W, h->dog_k[i], r, rc[j]);
        }
    } else if (h->use_dog) {
        const float c_old[5] = {2.981f, -3.092f, 0.928f, 0.153f, 0.174f};
        const float c_vct[5] = {0.474f,  0.500f, -0.217f, 0.553f, 0.056f};
        const float *cc = (h->use_dog == 2) ? c_vct : c_old;
        scale_init_dog_k<<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_acc, p1, cc[0]);
        dim3 b3(16, 16, 1);
        dim3 g3((W + 15) / 16, (H + 15) / 16, D);
        for (int i = 0; i < 4; i++) {
            int r = h->dog_r[i];
            blur_x_k<<<g3, b3>>>(h->d_z, h->d_dog_tmp1, D, H, W, h->dog_k[i], r);
            blur_y_k<<<g3, b3>>>(h->d_dog_tmp1, h->d_dog_tmp2, D, H, W, h->dog_k[i], r);
            blur_z_accum_k<<<g3, b3>>>(h->d_dog_tmp2, h->d_dog_acc, D, H, W, h->dog_k[i], r, cc[i + 1]);
        }
    }

    if (h->prec == PREC_FP32)
        pack_dog_input_k<float><<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_acc, (float *)h->d_x0, p1, h->use_dog);
    else if (h->prec == PREC_BF16)
        pack_dog_input_k<bf16><<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_acc, (bf16 *)h->d_x0, p1, h->use_dog);
    else
        pack_dog_input_k<f16><<<nblk(p1, 256), 256>>>(h->d_z, h->d_dog_acc, (f16 *)h->d_x0, p1, h->use_dog);

    int c = h->base_ch;
    gn_desc gn_none{};
    conv_split_t sp_none{};

    /* e1: x0 -> d_u1 (c1) -> d_s1 (c2, skip kept in d_s1) */
    launch_conv(h, h->d_x0, h->e1.c1, h->d_u1, D, H, W, gn_none, 0, sp_none);
    launch_conv(h, h->d_u1, h->e1.c2, h->d_s1, D, H, W, make_gn(h, h->e1.n1, 0), 1, sp_none);

    /* pool1 -> e2: d_u2 (pool) -> d_s2 (c1) -> d_u2 (c2, skip kept in d_u2) */
    int D2 = D / 2, H2 = H / 2, W2 = W / 2;
    {
        dim3 bp(8, 8, 1);
        dim3 gp((W2 + 7) / 8, (H2 + 7) / 8, c * D2);
        gn_desc g_s1 = make_gn(h, h->e1.n2, 1);
        if (h->prec == PREC_FP32)
            avg_pool2_gn_silu_k<float><<<gp, bp>>>((const float *)h->d_s1, (float *)h->d_u2, c, D, H, W, g_s1);
        else if (h->prec == PREC_BF16)
            avg_pool2_gn_silu_k<bf16><<<gp, bp>>>((const bf16 *)h->d_s1, (bf16 *)h->d_u2, c, D, H, W, g_s1);
        else
            avg_pool2_gn_silu_k<f16><<<gp, bp>>>((const f16 *)h->d_s1, (f16 *)h->d_u2, c, D, H, W, g_s1);
    }
    launch_conv(h, h->d_u2, h->e2.c1, h->d_s2, D2, H2, W2, gn_none, 2, sp_none);
    launch_conv(h, h->d_s2, h->e2.c2, h->d_u2, D2, H2, W2, make_gn(h, h->e2.n1, 2), 3, sp_none);

    /* pool2 -> e3: d_pool (pool) -> d_a1_sm (c1) -> d_a2_sm (c2) */
    int D4 = D / 4, H4 = H / 4, W4 = W / 4;
    {
        dim3 bp(8, 8, 1);
        dim3 gp((W4 + 7) / 8, (H4 + 7) / 8, 2 * c * D4);
        gn_desc g_s2 = make_gn(h, h->e2.n2, 3);
        if (h->prec == PREC_FP32)
            avg_pool2_gn_silu_k<float><<<gp, bp>>>((const float *)h->d_u2, (float *)h->d_pool, 2 * c, D2, H2, W2, g_s2);
        else if (h->prec == PREC_BF16)
            avg_pool2_gn_silu_k<bf16><<<gp, bp>>>((const bf16 *)h->d_u2, (bf16 *)h->d_pool, 2 * c, D2, H2, W2, g_s2);
        else
            avg_pool2_gn_silu_k<f16><<<gp, bp>>>((const f16 *)h->d_u2, (f16 *)h->d_pool, 2 * c, D2, H2, W2, g_s2);
    }
    launch_conv(h, h->d_pool, h->e3.c1, h->d_a1_sm, D4, H4, W4, gn_none, 4, sp_none);
    launch_conv(h, h->d_a1_sm, h->e3.c2, h->d_a2_sm, D4, H4, W4, make_gn(h, h->e3.n1, 4), 5, sp_none);

    /* d2: silu(gn(d_a2_sm)) -> d_a1_sm; [up2(d_a1_sm), d_u2 (skip)] -> d_s2 (c1) -> d_u2 (c2) */
    {
        size_t n_e3 = (size_t)4 * c * D4 * H4 * W4;
        gn_desc g_e3 = make_gn(h, h->e3.n2, 5);
        if (h->prec == PREC_FP32)
            gn_silu_k<float><<<nblk(n_e3, 256), 256>>>((const float *)h->d_a2_sm, (float *)h->d_a1_sm, 4 * c, (size_t)D4 * H4 * W4, g_e3);
        else if (h->prec == PREC_BF16)
            gn_silu_k<bf16><<<nblk(n_e3, 256), 256>>>((const bf16 *)h->d_a2_sm, (bf16 *)h->d_a1_sm, 4 * c, (size_t)D4 * H4 * W4, g_e3);
        else
            gn_silu_k<f16><<<nblk(n_e3, 256), 256>>>((const f16 *)h->d_a2_sm, (f16 *)h->d_a1_sm, 4 * c, (size_t)D4 * H4 * W4, g_e3);
    }
    {
        conv_split_t sp_d2{h->d_u2, 4 * c, 1, make_gn(h, h->e2.n2, 3)};
        launch_conv(h, h->d_a1_sm, h->d2.c1, h->d_s2, D2, H2, W2, gn_none, 6, sp_d2);
        launch_conv(h, h->d_s2, h->d2.c2, h->d_u2, D2, H2, W2, make_gn(h, h->d2.n1, 6), 7, sp_none);
    }

    /* d1: silu(gn(d_u2)) -> d_s2; [up2(d_s2), d_s1 (skip)] -> d_u1 (c1) -> d_s1 (c2) */
    {
        size_t n_d2 = (size_t)2 * c * D2 * H2 * W2;
        gn_desc g_d2 = make_gn(h, h->d2.n2, 7);
        if (h->prec == PREC_FP32)
            gn_silu_k<float><<<nblk(n_d2, 256), 256>>>((const float *)h->d_u2, (float *)h->d_s2, 2 * c, (size_t)D2 * H2 * W2, g_d2);
        else if (h->prec == PREC_BF16)
            gn_silu_k<bf16><<<nblk(n_d2, 256), 256>>>((const bf16 *)h->d_u2, (bf16 *)h->d_s2, 2 * c, (size_t)D2 * H2 * W2, g_d2);
        else
            gn_silu_k<f16><<<nblk(n_d2, 256), 256>>>((const f16 *)h->d_u2, (f16 *)h->d_s2, 2 * c, (size_t)D2 * H2 * W2, g_d2);
    }
    {
        conv_split_t sp_d1{h->d_s1, 2 * c, 1, make_gn(h, h->e1.n2, 1)};
        launch_conv(h, h->d_s2, h->d1.c1, h->d_u1, D, H, W, gn_none, 8, sp_d1);
        launch_conv(h, h->d_u1, h->d1.c2, h->d_s1, D, H, W, make_gn(h, h->d1.n1, 8), 9, sp_none);
    }

    const void *final_feat = h->d_s1;
    gn_desc final_gn = make_gn(h, h->d1.n2, 9);
    int Ds = D * h->scale, Hs = H * h->scale, Ws = W * h->scale;

    if (h->scale == 2) {
        /* up2: silu(gn(d_s1)) -> d_u1; up2(d_u1) -> d_up2_a1 (c1) -> d_up2_a2 (c2) */
        size_t n_d1 = (size_t)c * D * H * W;
        gn_desc g_d1 = make_gn(h, h->d1.n2, 9);
        if (h->prec == PREC_FP32)
            gn_silu_k<float><<<nblk(n_d1, 256), 256>>>((const float *)h->d_s1, (float *)h->d_u1, c, p1, g_d1);
        else if (h->prec == PREC_BF16)
            gn_silu_k<bf16><<<nblk(n_d1, 256), 256>>>((const bf16 *)h->d_s1, (bf16 *)h->d_u1, c, p1, g_d1);
        else
            gn_silu_k<f16><<<nblk(n_d1, 256), 256>>>((const f16 *)h->d_s1, (f16 *)h->d_u1, c, p1, g_d1);

        conv_split_t sp_up2{nullptr, 0, 1, gn_none};
        launch_conv(h, h->d_u1, h->up2.c1, h->d_up2_a1, Ds, Hs, Ws, gn_none, 10, sp_up2);
        launch_conv(h, h->d_up2_a1, h->up2.c2, h->d_up2_a2, Ds, Hs, Ws, make_gn(h, h->up2.n1, 10), 11, sp_none);
        final_feat = h->d_up2_a2;
        final_gn = make_gn(h, h->up2.n2, 11);
    }

    {
        dim3 bh(16, 16, 1);
        dim3 gh((Ws + 15) / 16, (Hs + 15) / 16, Ds);
        if (h->prec == PREC_FP32)
            out_head_k<float><<<gh, bh>>>(h->d_z, (const float *)final_feat, h->out_w, h->out_b, final_gn,
                                          h->d_out, c, Ds, Hs, Ws, h->scale);
        else if (h->prec == PREC_BF16)
            out_head_k<bf16><<<gh, bh>>>(h->d_z, (const bf16 *)final_feat, h->out_w, h->out_b, final_gn,
                                         h->d_out, c, Ds, Hs, Ws, h->scale);
        else
            out_head_k<f16><<<gh, bh>>>(h->d_z, (const f16 *)final_feat, h->out_w, h->out_b, final_gn,
                                        h->d_out, c, Ds, Hs, Ws, h->scale);
    }

    CK_RET(cudaMemcpy(h_out, h->d_out, ps * sizeof(float), cudaMemcpyDeviceToHost), err_buf, err_len);
    CK_RET(cudaGetLastError(), err_buf, err_len);
    return 0;
}

const char *ufsm_up_info(ufsm_up_handle *h) { return h ? h->info : ""; }

void ufsm_up_destroy(ufsm_up_handle *h) {
    if (!h) return;
    cudaSetDevice(h->device);
    free_workspace(h);
    free_block(h->e1); free_block(h->e2); free_block(h->e3);
    free_block(h->d2); free_block(h->d1);
    if (h->scale == 2) free_block(h->up2);
    if (h->out_w) cudaFree(h->out_w);
    for (int i = 0; i < 4; i++)
        if (h->dog_k[i]) cudaFree(h->dog_k[i]);
    free(h);
}

} /* extern "C" */
