#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

// Single-file native Apple M5 Metal 4 RRDBNet (23 blocks) upscaler for Upscayl's 32MB .bin models:
// high-fidelity-4x, upscayl-standard-4x, ultrasharp-4x, remacri-4x, ultramix-balanced-4x.
// Zero-concat trick: 1 contiguous 192-channel NHWC half buffer per pixel; c1..c4 write at +64,+96,+128,+160;
// c5 reads all 192 channels in place and fuses (* 0.2 + r) directly into c0!

struct ConvArgs {
    int32_t H;
    int32_t W;
    int32_t src_stride; // channels in input buffer (e.g. 192 for zero-concat RDB, or IC)
    int32_t dst_stride; // channels in output buffer
    int32_t dst_off;    // channel offset written in output buffer
    int32_t IC;         // active input channels (multiple of 32 for tensor kernel)
    int32_t OC;         // active output channels (32 or 64)
    int32_t has_lrelu;  // 1 -> LeakyReLU(0.2)
    float   add_scale;  // 0.0f = normal overwrite, 0.2f = out = 0.2*conv + out (for RDB residual)
};

static const char* kMetalSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct ConvArgs {
    int32_t H;
    int32_t W;
    int32_t src_stride;
    int32_t dst_stride;
    int32_t dst_off;
    int32_t IC;
    int32_t OC;
    int32_t has_lrelu;
    float   add_scale;
};

// First layer: RGB (3ch) -> 64ch (NHWC half, written at dst_off=0 in dst_stride)
kernel void conv3x3_first(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]],
        device const half * w    [[buffer(2)]], // [64, 9*3=27] (kh,kw,ic)
        device const float * b   [[buffer(3)]],
        device half * y          [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int xp = gid.x, yp = gid.y;
    if (xp >= args.W || yp >= args.H) return;
    device half * out = y + (yp * args.W + xp) * args.dst_stride + args.dst_off;
    for (int oc = 0; oc < 64; ++oc) {
        device const half * wo = w + oc * 27;
        float acc = b[oc];
        for (int kh = -1; kh <= 1; ++kh) {
            const int iy = yp + kh;
            if ((uint)iy >= (uint)args.H) continue;
            for (int kw = -1; kw <= 1; ++kw) {
                const int ix = xp + kw;
                if ((uint)ix >= (uint)args.W) continue;
                device const half * px = x + (iy * args.W + ix) * 3;
                const int kb = ((kh + 1) * 3 + (kw + 1)) * 3;
                acc += float(px[0]) * float(wo[kb + 0])
                     + float(px[1]) * float(wo[kb + 1])
                     + float(px[2]) * float(wo[kb + 2]);
            }
        }
        out[oc] = half(acc);
    }
}

// Last layer: 64ch -> RGB (3ch), clamp [0,1] -> RGBA8
kernel void conv3x3_last_rgba(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]],
        device const half * w    [[buffer(2)]], // [3, 9*64=576] (kh,kw,ic)
        device const float * b   [[buffer(3)]],
        device uchar4 * rgba     [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int xp = gid.x, yp = gid.y;
    if (xp >= args.W || yp >= args.H) return;
    float rgb[3];
    for (int oc = 0; oc < 3; ++oc) {
        device const half * wo = w + oc * 576;
        float acc = b[oc];
        for (int kh = -1; kh <= 1; ++kh) {
            const int iy = yp + kh;
            if ((uint)iy >= (uint)args.H) continue;
            for (int kw = -1; kw <= 1; ++kw) {
                const int ix = xp + kw;
                if ((uint)ix >= (uint)args.W) continue;
                device const half4 * px = (device const half4 *)(x + (iy * args.W + ix) * 64);
                device const half4 * pw = (device const half4 *)(wo + ((kh + 1) * 3 + (kw + 1)) * 64);
                float4 s = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16; ++i) {
                    s += float4(px[i]) * float4(pw[i]);
                }
                acc += (s.x + s.y) + (s.z + s.w);
            }
        }
        rgb[oc] = clamp(acc, 0.0f, 1.0f);
    }
    rgba[yp * args.W + xp] = uchar4(
        (uchar)(rgb[0] * 255.0f + 0.5f),
        (uchar)(rgb[1] * 255.0f + 0.5f),
        (uchar)(rgb[2] * 255.0f + 0.5f),
        255
    );
}

template <bool INTERIOR>
inline void rrdb_copy_patch_row(
        constant ConvArgs & args,
        device const half * x,
        threadgroup half * dst,
        int base_y,
        int base_x,
        int kh,
        int ic0,
        int row,
        int c_off) {
    constexpr int STRIDE = 72;
    const int iy = base_y + kh - 1;
    const int ix = base_x + row - 1;

    threadgroup uint4 * d =
        (threadgroup uint4 *)(dst + row * STRIDE + c_off);

    if (INTERIOR ||
        (uint(iy) < uint(args.H) && uint(ix) < uint(args.W))) {
        device const uint4 * s = (device const uint4 *)(
            x + (iy * args.W + ix) * args.src_stride + ic0 + c_off);
        d[0] = s[0];
        d[1] = s[1];
    } else {
        d[0] = uint4(0);
        d[1] = uint4(0);
    }
}

template <int IC, bool INTERIOR>
inline void rrdb_load_patch_core(
        constant ConvArgs & args,
        device const half * x,
        threadgroup half * dst,
        int base_y,
        int base_x,
        int kh,
        int ic0,
        ushort tiitg) {
    const int chunk = min(64, IC - ic0);
    const int shift = (chunk == 64) ? 2 : 1;
    const int lanes = 1 << shift;
    const int row = int(tiitg) >> shift;
    const int c_off = (int(tiitg) & (lanes - 1)) * 16;

    rrdb_copy_patch_row<INTERIOR>(
        args, x, dst, base_y, base_x, kh, ic0, row, c_off);

    if (chunk == 64) {
        rrdb_copy_patch_row<INTERIOR>(
            args, x, dst, base_y, base_x, kh, ic0, row + 32, c_off);
    }

    if (int(tiitg) < 2 * lanes) {
        const int extra_row = 64 + (int(tiitg) >> shift);
        rrdb_copy_patch_row<INTERIOR>(
            args, x, dst, base_y, base_x, kh, ic0, extra_row, c_off);
    }
}

template <int IC>
inline void rrdb_load_patch(
        constant ConvArgs & args,
        device const half * x,
        threadgroup half * dst,
        int base_y,
        int base_x,
        int kh,
        int ic0,
        bool interior,
        ushort tiitg) {
    if (interior) {
        rrdb_load_patch_core<IC, true>(
            args, x, dst, base_y, base_x, kh, ic0, tiitg);
    } else {
        rrdb_load_patch_core<IC, false>(
            args, x, dst, base_y, base_x, kh, ic0, tiitg);
    }
}

// Winning i1_g3_high (10.89 TF/s) with arbitrary W (tiles_w = args.W >> 6).
template <int IC>
inline void conv3x3_tensor_rrdb_oc32_impl(
        constant ConvArgs & args,
        device const half * x,
        device half * w,
        device const float * b,
        device half * y,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiitg) {
    constexpr int NRA = 64;
    constexpr int NRB = 32;
    constexpr int K = 9 * IC;
    constexpr int NCH = (IC + 63) / 64;
    constexpr int STRIDE = 72;
    constexpr int TILE_SIZE = 66 * STRIDE;
    constexpr int OUT_STRIDE = 65;

    threadgroup half * sa = (threadgroup half *)shmem;
    const int tiles_w = args.W >> 6;
    const int base_y = int(tgpig.x) / tiles_w;
    const int base_x = (int(tgpig.x) % tiles_w) * 64;
    const bool interior =
        base_y > 0 && base_y + 1 < args.H &&
        base_x > 0 && base_x + 64 < args.W;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_first;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto tB0 = tensor(w, dextents<int32_t, 2>(K, NRB),
                      array<int, 2>({1, K}));
    auto tA0 = tensor(sa, dextents<int32_t, 2>(64, NRA),
                      array<int, 2>({1, STRIDE}));
    auto cT = mm.get_destination_cooperative_tensor<
        decltype(tB0), decltype(tA0), float>();

    rrdb_load_patch<IC>(
        args, x, sa, base_y, base_x, 0, 0, interior, tiitg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int kh = 0; kh < 3; ++kh) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < NCH; ++j) {
            const int ic0 = j * 64;
            const int chunk = min(64, IC - ic0);
            const int tile = kh * NCH + j;
            const int current_buf = tile & 1;
            const bool has_next = (kh != 2) || (j + 1 != NCH);

            {
                auto tAv = tensor(
                    sa + current_buf * TILE_SIZE,
                    dextents<int32_t, 2>(chunk, NRA),
                    array<int, 2>({1, STRIDE}));
                auto tBv = tensor(
                    w + kh * 3 * IC + ic0,
                    dextents<int32_t, 2>(chunk, NRB),
                    array<int, 2>({1, K}));
                if (kh == 0 && j == 0)
                    mm_first.run(tBv, tAv, cT);
                else
                    mm.run(tBv, tAv, cT);
            }

            if (has_next) {
                const int next_kh = (j + 1 == NCH) ? kh + 1 : kh;
                const int next_ic0 = (j + 1 == NCH) ? 0 : ic0 + 64;
                rrdb_load_patch<IC>(
                    args, x, sa + (current_buf ^ 1) * TILE_SIZE,
                    base_y, base_x, next_kh, next_ic0, interior, tiitg);
            }

            #pragma clang loop unroll(full)
            for (int kw = 1; kw < 3; ++kw) {
                auto tAv = tensor(
                    sa + current_buf * TILE_SIZE + kw * STRIDE,
                    dextents<int32_t, 2>(chunk, NRA),
                    array<int, 2>({1, STRIDE}));
                auto tBv = tensor(
                    w + (kh * 3 + kw) * IC + ic0,
                    dextents<int32_t, 2>(chunk, NRB),
                    array<int, 2>({1, K}));
                mm.run(tBv, tAv, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * sy = (threadgroup float *)shmem;
    auto tD = tensor(sy, dextents<int32_t, 2>(NRA, NRB),
                     array<int, 2>({1, OUT_STRIDE}));
    cT.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = int(tiitg) >> 1;
    const int oc0 = (int(tiitg) & 1) * 16;
    const int p = int(tgpig.x) * NRA + row;

    if (p < args.H * args.W) {
        device half * out = y + p * args.dst_stride + args.dst_off + oc0;
        const bool lr = args.has_lrelu != 0;
        half4 h[4];

        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const int oc = oc0 + 4 * i;
            float4 v = float4(
                sy[(oc + 0) * OUT_STRIDE + row],
                sy[(oc + 1) * OUT_STRIDE + row],
                sy[(oc + 2) * OUT_STRIDE + row],
                sy[(oc + 3) * OUT_STRIDE + row]);
            v += *((device const float4 *)(b + oc));
            if (lr)
                v = select(v, v * 0.2f, v < float4(0.0f));
            h[i] = half4(v);
        }

        if ((args.dst_off & 7) == 0) {
            device uint4 * out16 = (device uint4 *)out;
            out16[0] = uint4(as_type<uint2>(h[0]), as_type<uint2>(h[1]));
            out16[1] = uint4(as_type<uint2>(h[2]), as_type<uint2>(h[3]));
        } else if ((args.dst_off & 3) == 0) {
            device half4 * out4 = (device half4 *)out;
            out4[0] = h[0];
            out4[1] = h[1];
            out4[2] = h[2];
            out4[3] = h[3];
        } else {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                out[4 * i + 0] = h[i].x;
                out[4 * i + 1] = h[i].y;
                out[4 * i + 2] = h[i].z;
                out[4 * i + 3] = h[i].w;
            }
        }
    }
}

kernel void conv3x3_tensor_rrdb_oc32(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]],
        device       half * w    [[buffer(2)]],
        device const float * b   [[buffer(3)]],
        device       half * y    [[buffer(4)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    if (args.IC == 64)
        conv3x3_tensor_rrdb_oc32_impl<64>(
            args, x, w, b, y, shmem, tgpig, tiitg);
    else if (args.IC == 96)
        conv3x3_tensor_rrdb_oc32_impl<96>(
            args, x, w, b, y, shmem, tgpig, tiitg);
    else if (args.IC == 128)
        conv3x3_tensor_rrdb_oc32_impl<128>(
            args, x, w, b, y, shmem, tgpig, tiitg);
    else if (args.IC == 160)
        conv3x3_tensor_rrdb_oc32_impl<160>(
            args, x, w, b, y, shmem, tgpig, tiitg);
}

// Same winning i1_g3_high pattern generalized to OC=64 (c5: IC=192, up/hr: IC=64).
template <int IC>
inline void conv3x3_tensor_rrdb_oc64_impl(
        constant ConvArgs & args,
        device const half * x,
        device half * w,
        device const float * b,
        device half * y,
        threadgroup char * shmem,
        uint3 tgpig,
        ushort tiitg) {
    constexpr int NRA = 64;
    constexpr int NRB = 64;
    constexpr int K = 9 * IC;
    constexpr int NCH = (IC + 63) / 64;
    constexpr int STRIDE = 72;
    constexpr int TILE_SIZE = 66 * STRIDE;
    constexpr int OUT_STRIDE = 65;

    threadgroup half * sa = (threadgroup half *)shmem;
    const int tiles_w = args.W >> 6;
    const int base_y = int(tgpig.x) / tiles_w;
    const int base_x = (int(tgpig.x) % tiles_w) * 64;
    const bool interior =
        base_y > 0 && base_y + 1 < args.H &&
        base_x > 0 && base_x + 64 < args.W;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm_first;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto tB0 = tensor(w, dextents<int32_t, 2>(K, NRB), array<int, 2>({1, K}));
    auto tA0 = tensor(sa, dextents<int32_t, 2>(64, NRA), array<int, 2>({1, STRIDE}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();

    rrdb_load_patch<IC>(args, x, sa, base_y, base_x, 0, 0, interior, tiitg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int kh = 0; kh < 3; ++kh) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < NCH; ++j) {
            const int ic0 = j * 64;
            const int chunk = min(64, IC - ic0);
            const int tile = kh * NCH + j;
            const int current_buf = tile & 1;
            const bool has_next = (kh != 2) || (j + 1 != NCH);

            {
                auto tAv = tensor(sa + current_buf * TILE_SIZE,
                                  dextents<int32_t, 2>(chunk, NRA), array<int, 2>({1, STRIDE}));
                auto tBv = tensor(w + kh * 3 * IC + ic0,
                                  dextents<int32_t, 2>(chunk, NRB), array<int, 2>({1, K}));
                if (kh == 0 && j == 0)
                    mm_first.run(tBv, tAv, cT);
                else
                    mm.run(tBv, tAv, cT);
            }

            if (has_next) {
                const int next_kh = (j + 1 == NCH) ? kh + 1 : kh;
                const int next_ic0 = (j + 1 == NCH) ? 0 : ic0 + 64;
                rrdb_load_patch<IC>(
                    args, x, sa + (current_buf ^ 1) * TILE_SIZE,
                    base_y, base_x, next_kh, next_ic0, interior, tiitg);
            }

            #pragma clang loop unroll(full)
            for (int kw = 1; kw < 3; ++kw) {
                auto tAv = tensor(sa + current_buf * TILE_SIZE + kw * STRIDE,
                                  dextents<int32_t, 2>(chunk, NRA), array<int, 2>({1, STRIDE}));
                auto tBv = tensor(w + (kh * 3 + kw) * IC + ic0,
                                  dextents<int32_t, 2>(chunk, NRB), array<int, 2>({1, K}));
                mm.run(tBv, tAv, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float * sy = (threadgroup float *)shmem;
    auto tD = tensor(sy, dextents<int32_t, 2>(NRA, NRB), array<int, 2>({1, OUT_STRIDE}));
    cT.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row = int(tiitg) >> 1;
    const int oc0 = (int(tiitg) & 1) * 32;
    const int p = int(tgpig.x) * NRA + row;

    if (p < args.H * args.W) {
        device half * out = y + p * args.dst_stride + args.dst_off + oc0;
        const bool lr = args.has_lrelu != 0;
        device uint4 * out16 = (device uint4 *)out;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const int oc = oc0 + 8 * i;
            float4 v0 = float4(
                sy[(oc + 0) * OUT_STRIDE + row],
                sy[(oc + 1) * OUT_STRIDE + row],
                sy[(oc + 2) * OUT_STRIDE + row],
                sy[(oc + 3) * OUT_STRIDE + row]);
            float4 v1 = float4(
                sy[(oc + 4) * OUT_STRIDE + row],
                sy[(oc + 5) * OUT_STRIDE + row],
                sy[(oc + 6) * OUT_STRIDE + row],
                sy[(oc + 7) * OUT_STRIDE + row]);
            v0 += *((device const float4 *)(b + oc));
            v1 += *((device const float4 *)(b + oc + 4));
            if (lr) {
                v0 = select(v0, v0 * 0.2f, v0 < float4(0.0f));
                v1 = select(v1, v1 * 0.2f, v1 < float4(0.0f));
            }
            out16[i] = uint4(as_type<uint2>(half4(v0)), as_type<uint2>(half4(v1)));
        }
    }
}

kernel void conv3x3_tensor_rrdb(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]],
        device       half * w    [[buffer(2)]],
        device const float * b   [[buffer(3)]],
        device       half * y    [[buffer(4)]],
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    if (args.IC == 192)
        conv3x3_tensor_rrdb_oc64_impl<192>(args, x, w, b, y, shmem, tgpig, tiitg);
    else
        conv3x3_tensor_rrdb_oc64_impl<64>(args, x, w, b, y, shmem, tgpig, tiitg);
}

// Strided residual scaled add for 64ch into buf_cat[0..63]: dst[p*dst_s + c] = a * x[p*64 + c] + b * dst[p*dst_s + c]
kernel void add_scaled_strided_64ch(
        constant int32_t & HW    [[buffer(0)]],
        constant int32_t & dst_s [[buffer(1)]],
        constant float & a       [[buffer(2)]],
        constant float & b       [[buffer(3)]],
        device const half * x    [[buffer(4)]],
        device half * dst        [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int c = gid.x, p = gid.y;
    if (p >= HW || c >= 64) return;
    const int di = p * dst_s + c;
    dst[di] = half(a * float(x[p * 64 + c]) + b * float(dst[di]));
}

// Residual scaled add: dst = a * x + b * dst (NHWC half, 64ch)
kernel void elem_add_scaled(
        constant int32_t & count [[buffer(0)]],
        constant float & a       [[buffer(1)]],
        constant float & b       [[buffer(2)]],
        device const half * x    [[buffer(3)]],
        device half * dst        [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= count) return;
    dst[gid] = half(a * float(x[gid]) + b * float(dst[gid]));
}

// Copy src(64ch, stride src_s) -> dst(64ch, stride dst_s)
kernel void copy_64ch(
        constant int32_t & HW    [[buffer(0)]],
        constant int32_t & src_s [[buffer(1)]],
        constant int32_t & dst_s [[buffer(2)]],
        device const half4 * src [[buffer(3)]],
        device half4 * dst       [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int p = gid.y, c4 = gid.x;
    if (p >= HW || c4 >= 16) return;
    dst[p * (dst_s / 4) + c4] = src[p * (src_s / 4) + c4];
}

// Nearest 2x upsample (NHWC half, 64ch)
kernel void upsample_2x_64ch(
        constant int32_t & H     [[buffer(0)]],
        constant int32_t & W     [[buffer(1)]],
        device const half4 * src [[buffer(2)]],
        device half4 * dst       [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int OW = W * 2, OH = H * 2;
    const int ox = gid.x, oy = gid.y;
    if (ox >= OW || oy >= OH) return;
    const int ix = ox >> 1, iy = oy >> 1;
    device const half4 * s = src + (iy * W + ix) * 16;
    device half4 * d = dst + (oy * OW + ox) * 16;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; ++i) d[i] = s[i];
}
)METAL";

struct LoadedImage {
    int origW = 0, origH = 0;
    bool hasAlpha = false;
    std::vector<uint8_t> rgb;   // straight (unpremultiplied) RGB8 [origH, origW, 3]
    std::vector<uint8_t> alpha; // A8 [origH, origW] (populated if hasAlpha)
    CGColorSpaceRef colorSpace = NULL; // retained; release with CGColorSpaceRelease
};

static bool load_image_exif_straight_rgba(const char* path, LoadedImage& out) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, NULL);
    if (!src) return false;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
    int rawW = 0, rawH = 0;
    if (props) {
        CFNumberRef nw = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
        CFNumberRef nh = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
        if (nw) CFNumberGetValue(nw, kCFNumberIntType, &rawW);
        if (nh) CFNumberGetValue(nh, kCFNumberIntType, &rawH);
        CFRelease(props);
    }
    CGImageRef img = NULL;
    if (rawW > 0 && rawH > 0) {
        NSDictionary* opts = @{
            (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
            (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform: @YES,
            (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize: @(std::max(rawW, rawH)),
        };
        img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
    }
    if (!img) img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    CFRelease(src);
    if (!img) return false;

    out.origW = (int)CGImageGetWidth(img);
    out.origH = (int)CGImageGetHeight(img);
    CGColorSpaceRef srcCS = CGImageGetColorSpace(img);
    if (srcCS && CGColorSpaceGetModel(srcCS) == kCGColorSpaceModelRGB) {
        out.colorSpace = CGColorSpaceRetain(srcCS);
    } else {
        out.colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    }

    size_t n = (size_t)out.origW * out.origH;
    std::vector<uint8_t> rgba(n * 4);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), out.origW, out.origH, 8, out.origW * 4, out.colorSpace,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    if (!ctx) {
        CGColorSpaceRelease(out.colorSpace);
        out.colorSpace = NULL;
        CGImageRelease(img);
        return false;
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, out.origW, out.origH), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    out.rgb.resize(n * 3);
    out.alpha.resize(n);
    out.hasAlpha = false;
    for (size_t i = 0; i < n; ++i) {
        uint8_t a = rgba[i * 4 + 3];
        out.alpha[i] = a;
        if (a < 255) out.hasAlpha = true;
        if (a == 0) {
            out.rgb[i * 3 + 0] = 0;
            out.rgb[i * 3 + 1] = 0;
            out.rgb[i * 3 + 2] = 0;
        } else if (a == 255) {
            out.rgb[i * 3 + 0] = rgba[i * 4 + 0];
            out.rgb[i * 3 + 1] = rgba[i * 4 + 1];
            out.rgb[i * 3 + 2] = rgba[i * 4 + 2];
        } else {
            float inv = 255.0f / (float)a;
            out.rgb[i * 3 + 0] = (uint8_t)std::min(255.0f, rgba[i * 4 + 0] * inv + 0.5f);
            out.rgb[i * 3 + 1] = (uint8_t)std::min(255.0f, rgba[i * 4 + 1] * inv + 0.5f);
            out.rgb[i * 3 + 2] = (uint8_t)std::min(255.0f, rgba[i * 4 + 2] * inv + 0.5f);
        }
    }
    if (!out.hasAlpha) out.alpha.clear();
    return true;
}

static void upscale_alpha_and_apply(const LoadedImage& src, int outW, int outH, std::vector<uint8_t>& out_rgba) {
    if (!src.hasAlpha) return;
    std::vector<uint8_t> up_a((size_t)outW * outH);
    CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
    CGContextRef ctx = CGBitmapContextCreate(up_a.data(), outW, outH, 8, outW, gray, kCGImageAlphaNone);
    CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, src.alpha.data(), (size_t)src.origW * src.origH, NULL);
    CGImageRef aimg = CGImageCreate(src.origW, src.origH, 8, 8, src.origW, gray, kCGImageAlphaNone, prov, NULL, false, kCGRenderingIntentDefault);
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, outW, outH), aimg);
    CGImageRelease(aimg);
    CGDataProviderRelease(prov);
    CGContextRelease(ctx);
    CGColorSpaceRelease(gray);
    size_t n = (size_t)outW * outH;
    for (size_t i = 0; i < n; ++i) out_rgba[i * 4 + 3] = up_a[i];
}

static bool save_png_straight(const char* path, int W, int H, const uint8_t* rgba, bool hasAlpha, CGColorSpaceRef cs) {
    CGColorSpaceRef outCS = cs ? CGColorSpaceRetain(cs) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, rgba, (size_t)W * H * 4, NULL);
    CGBitmapInfo bi = (hasAlpha ? kCGImageAlphaLast : kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big;
    CGImageRef img = CGImageCreate(W, H, 8, 32, W * 4, outCS, bi, prov, NULL, false, kCGRenderingIntentDefault);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                (__bridge CFStringRef)UTTypePNG.identifier, 1, NULL);
    if (!dst) { CGImageRelease(img); CGDataProviderRelease(prov); CGColorSpaceRelease(outCS); return false; }
    CGImageDestinationAddImage(dst, img, NULL);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    CGDataProviderRelease(prov);
    CGColorSpaceRelease(outCS);
    return ok;
}

static std::vector<_Float16> reorder_conv3x3(const std::vector<uint16_t>& src, int IC, int OC, int OC_pad) {
    std::vector<_Float16> dst((size_t)OC_pad * 9 * IC, (_Float16)0.0f);
    const _Float16* s = reinterpret_cast<const _Float16*>(src.data());
    for (int oc = 0; oc < OC; ++oc) {
        for (int ic = 0; ic < IC; ++ic) {
            for (int t = 0; t < 9; ++t) {
                dst[((size_t)oc * 9 + t) * IC + ic] = s[((size_t)oc * IC + ic) * 9 + t];
            }
        }
    }
    return dst;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s <rrdb_model.bin> <input> <output.png> [--runs N] [--tile T] [--pad P]\n", argv[0]);
            return 1;
        }
        const char* model_path = argv[1];
        const char* inp_path = argv[2];
        const char* out_path = argv[3];
        int n_runs = 1;
        int tile_size = 512;
        int tile_pad = 64;
        for (int i = 4; i + 1 < argc; ++i) {
            std::string a = argv[i];
            if (a == "--runs") n_runs = std::max(1, atoi(argv[++i]));
            else if (a == "--tile") tile_size = std::max(64, (atoi(argv[++i]) / 64) * 64);
            else if (a == "--pad") tile_pad = std::max(0, atoi(argv[++i]));
        }

        LoadedImage src_img;
        if (!load_image_exif_straight_rgba(inp_path, src_img)) { fprintf(stderr, "Load failed: %s\n", inp_path); return 1; }
        const int origW = src_img.origW, origH = src_img.origH;
        const bool use_tiling = (origW > tile_size || origH > tile_size);
        const int maxTW = use_tiling ? ((tile_size + 2 * tile_pad + 63) / 64) * 64 : ((origW + 63) / 64) * 64;
        const int maxTH = use_tiling ? ((tile_size + 2 * tile_pad + 63) / 64) * 64 : ((origH + 63) / 64) * 64;
        printf("Loaded %s (%dx%d, alpha=%d, tile=%dx%d)\n", inp_path, origW, origH, src_img.hasAlpha ? 1 : 0, maxTW, maxTH);

        std::ifstream f(model_path, std::ios::binary);
        if (!f) { fprintf(stderr, "Model open failed: %s\n", model_path); return 1; }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Metal compile failed: %s\n", [[err localizedDescription] UTF8String]); return 1; }

        auto make_pso = [&](const char* name) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            NSError* e = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
            if (!p) { fprintf(stderr, "PSO %s failed: %s\n", name, [[e localizedDescription] UTF8String]); exit(1); }
            return p;
        };
        auto pso_first = make_pso("conv3x3_first");
        auto pso_last  = make_pso("conv3x3_last_rgba");
        auto pso_conv  = make_pso("conv3x3_tensor_rrdb");
        auto pso_conv32 = make_pso("conv3x3_tensor_rrdb_oc32");
        auto pso_add   = make_pso("elem_add_scaled");
        auto pso_adds  = make_pso("add_scaled_strided_64ch");
        auto pso_copy  = make_pso("copy_64ch");
        auto pso_up2   = make_pso("upsample_2x_64ch");

        struct Layer { id<MTLBuffer> w, b; int IC, OC; };
        auto load_layer = [&](int IC, int OC, int OC_pad) -> Layer {
            uint32_t flag = 0;
            f.read(reinterpret_cast<char*>(&flag), 4);
            if (flag != 0x01306b47) { fprintf(stderr, "Unexpected flag 0x%08x (IC=%d OC=%d)\n", flag, IC, OC); exit(1); }
            std::vector<uint16_t> w_raw((size_t)OC * IC * 9);
            f.read(reinterpret_cast<char*>(w_raw.data()), w_raw.size() * 2);
            std::vector<float> b(OC_pad, 0.0f);
            f.read(reinterpret_cast<char*>(b.data()), OC * 4);
            auto w_re = reorder_conv3x3(w_raw, IC, OC, OC_pad);
            Layer L;
            L.w = [dev newBufferWithBytes:w_re.data() length:w_re.size()*2 options:MTLResourceStorageModeShared];
            L.b = [dev newBufferWithBytes:b.data()    length:b.size()*4    options:MTLResourceStorageModeShared];
            L.IC = IC; L.OC = OC;
            return L;
        };

        Layer L_first = load_layer(3, 64, 64);
        std::vector<Layer> rrdb; // 23 * 3 * 5 = 345 layers
        for (int b = 0; b < 23; ++b) {
            for (int d = 0; d < 3; ++d) {
                rrdb.push_back(load_layer(64,  32, 32));
                rrdb.push_back(load_layer(96,  32, 32));
                rrdb.push_back(load_layer(128, 32, 32));
                rrdb.push_back(load_layer(160, 32, 32));
                rrdb.push_back(load_layer(192, 64, 64));
            }
        }
        Layer L_body = load_layer(64, 64, 64);
        Layer L_up1  = load_layer(64, 64, 64);
        Layer L_up2  = load_layer(64, 64, 64);
        Layer L_hr   = load_layer(64, 64, 64);
        Layer L_last = load_layer(64, 3,  3);
        printf("Loaded RRDBNet (351 convs) from %s\n", model_path);

        size_t max_hw  = (size_t)maxTW * maxTH;
        size_t max_hw2 = max_hw * 4;
        size_t max_hw4 = max_hw * 16;

        id<MTLBuffer> buf_in   = [dev newBufferWithLength:max_hw*3*2   options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x0   = [dev newBufferWithLength:max_hw*64*2  options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_feat = [dev newBufferWithLength:max_hw*64*2  options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_cat  = [dev newBufferWithLength:max_hw*192*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_tmp  = [dev newBufferWithLength:max_hw*64*2  options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_u1a  = [dev newBufferWithLength:max_hw2*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_u1b  = [dev newBufferWithLength:max_hw2*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_u2a  = [dev newBufferWithLength:max_hw4*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_u2b  = [dev newBufferWithLength:max_hw4*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out  = [dev newBufferWithLength:max_hw4*4    options:MTLResourceStorageModeShared];

        auto enc_copy = [&](id<MTLComputeCommandEncoder> enc, int32_t h_w, int32_t ss, int32_t ds, id<MTLBuffer> s, id<MTLBuffer> d) {
            [enc setComputePipelineState:pso_copy];
            [enc setBytes:&h_w length:4 atIndex:0];
            [enc setBytes:&ss  length:4 atIndex:1];
            [enc setBytes:&ds  length:4 atIndex:2];
            [enc setBuffer:s offset:0 atIndex:3];
            [enc setBuffer:d offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(16, h_w, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        };
        auto enc_adds = [&](id<MTLComputeCommandEncoder> enc, int32_t h_w, int32_t ds, float a, float b, id<MTLBuffer> x, id<MTLBuffer> dst) {
            [enc setComputePipelineState:pso_adds];
            [enc setBytes:&h_w length:4 atIndex:0];
            [enc setBytes:&ds  length:4 atIndex:1];
            [enc setBytes:&a   length:4 atIndex:2];
            [enc setBytes:&b   length:4 atIndex:3];
            [enc setBuffer:x   offset:0 atIndex:4];
            [enc setBuffer:dst offset:0 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(64, h_w, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        };
        auto enc_add = [&](id<MTLComputeCommandEncoder> enc, int32_t cnt, float a, float b, id<MTLBuffer> x, id<MTLBuffer> dst) {
            [enc setComputePipelineState:pso_add];
            [enc setBytes:&cnt length:4 atIndex:0];
            [enc setBytes:&a   length:4 atIndex:1];
            [enc setBytes:&b   length:4 atIndex:2];
            [enc setBuffer:x   offset:0 atIndex:3];
            [enc setBuffer:dst offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };
        auto enc_conv = [&](id<MTLComputeCommandEncoder> enc, const Layer& L, int32_t h, int32_t w,
                            int32_t ss, int32_t ds, int32_t doff, int32_t lr, float asc,
                            id<MTLBuffer> x, id<MTLBuffer> y) {
            ConvArgs a = {h, w, ss, ds, doff, L.IC, L.OC, lr, asc};
            const bool use32 = (L.OC == 32 && asc == 0.0f);
            [enc setComputePipelineState:(use32 ? pso_conv32 : pso_conv)];
            [enc setBytes:&a length:sizeof(a) atIndex:0];
            [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:L.w offset:0 atIndex:2];
            [enc setBuffer:L.b offset:0 atIndex:3];
            [enc setBuffer:y offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:19008 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(((size_t)h * w + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto enc_up2 = [&](id<MTLComputeCommandEncoder> enc, int32_t h, int32_t w, id<MTLBuffer> s, id<MTLBuffer> d) {
            [enc setComputePipelineState:pso_up2];
            [enc setBytes:&h length:4 atIndex:0];
            [enc setBytes:&w length:4 atIndex:1];
            [enc setBuffer:s offset:0 atIndex:2];
            [enc setBuffer:d offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(w * 2, h * 2, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        };

        auto run_tile = [&](int H, int W, bool emit_progress, int pct_lo, int pct_hi) -> double {
            size_t hw = (size_t)W * H;
            auto t0 = std::chrono::steady_clock::now();

            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                ConvArgs a = {H, W, 3, 64, 0, 3, 64, 0, 0.0f};
                [enc setComputePipelineState:pso_first];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:buf_in offset:0 atIndex:1];
                [enc setBuffer:L_first.w offset:0 atIndex:2];
                [enc setBuffer:L_first.b offset:0 atIndex:3];
                [enc setBuffer:buf_x0 offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                enc_copy(enc, (int32_t)hw, 64, 64, buf_x0, buf_feat);
                [enc endEncoding];
                [cb commit];
            }

            int li = 0;
            for (int b = 0; b < 23; ++b) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                enc_copy(enc, (int32_t)hw, 64, 192, buf_feat, buf_cat);
                for (int d = 0; d < 3; ++d) {
                    enc_conv(enc, rrdb[li++], H, W, 192, 192, 64,  1, 0.0f, buf_cat, buf_cat);
                    enc_conv(enc, rrdb[li++], H, W, 192, 192, 96,  1, 0.0f, buf_cat, buf_cat);
                    enc_conv(enc, rrdb[li++], H, W, 192, 192, 128, 1, 0.0f, buf_cat, buf_cat);
                    enc_conv(enc, rrdb[li++], H, W, 192, 192, 160, 1, 0.0f, buf_cat, buf_cat);
                    enc_conv(enc, rrdb[li++], H, W, 192, 64,  0,   0, 0.0f, buf_cat, buf_tmp);
                    enc_adds(enc, (int32_t)hw, 192, 0.2f, 1.0f, buf_tmp, buf_cat);
                }
                enc_copy(enc, (int32_t)hw, 192, 64, buf_cat, buf_tmp);
                enc_add(enc, (int32_t)(hw * 64), 0.2f, 1.0f, buf_tmp, buf_feat);
                [enc endEncoding];
                if (emit_progress) {
                    int pct = pct_lo + (int)((b + 1) * (pct_hi - pct_lo) / 23.0);
                    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
                        printf("PROGRESS %d\n", pct); fflush(stdout);
                    }];
                }
                [cb commit];
            }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            enc_conv(enc, L_body, H, W, 64, 64, 0, 0, 0.0f, buf_feat, buf_tmp);
            enc_add(enc, (int32_t)(hw * 64), 1.0f, 1.0f, buf_x0, buf_tmp);
            enc_up2(enc, H, W, buf_tmp, buf_u1a);
            enc_conv(enc, L_up1, H*2, W*2, 64, 64, 0, 1, 0.0f, buf_u1a, buf_u1b);
            enc_up2(enc, H*2, W*2, buf_u1b, buf_u2a);
            enc_conv(enc, L_up2, H*4, W*4, 64, 64, 0, 1, 0.0f, buf_u2a, buf_u2b);
            enc_conv(enc, L_hr, H*4, W*4, 64, 64, 0, 1, 0.0f, buf_u2b, buf_u2a);
            {
                ConvArgs a = {H*4, W*4, 64, 3, 0, 64, 3, 0, 0.0f};
                [enc setComputePipelineState:pso_last];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:buf_u2a offset:0 atIndex:1];
                [enc setBuffer:L_last.w offset:0 atIndex:2];
                [enc setBuffer:L_last.b offset:0 atIndex:3];
                [enc setBuffer:buf_out offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(W*4, H*4, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        const int outW = origW * 4, outH = origH * 4;
        std::vector<uint8_t> out_rgba((size_t)outW * outH * 4);

        auto run_full = [&](bool emit_progress) -> double {
            int nx = use_tiling ? (origW + tile_size - 1) / tile_size : 1;
            int ny = use_tiling ? (origH + tile_size - 1) / tile_size : 1;
            int total_tiles = nx * ny;
            double total_ms = 0.0;
            int ti = 0;
            for (int ty = 0; ty < ny; ++ty) {
                for (int tx = 0; tx < nx; ++tx) {
                    int x0 = tx * tile_size;
                    int y0 = ty * tile_size;
                    int tw = use_tiling ? std::min(tile_size, origW - x0) : origW;
                    int th = use_tiling ? std::min(tile_size, origH - y0) : origH;
                    int p = use_tiling ? tile_pad : 0;
                    int px0 = x0 - p;
                    int py0 = y0 - p;
                    int tW = ((tw + 2 * p + 63) / 64) * 64;
                    int tH = ((th + 2 * p + 63) / 64) * 64;

                    _Float16* in_ptr = (_Float16*)[buf_in contents];
                    for (int y = 0; y < tH; ++y) {
                        int sy = std::max(0, std::min(origH - 1, py0 + y));
                        for (int x = 0; x < tW; ++x) {
                            int sx = std::max(0, std::min(origW - 1, px0 + x));
                            size_t si = ((size_t)sy * origW + sx) * 3;
                            size_t di = ((size_t)y * tW + x) * 3;
                            in_ptr[di + 0] = (_Float16)(src_img.rgb[si + 0] / 255.0f);
                            in_ptr[di + 1] = (_Float16)(src_img.rgb[si + 1] / 255.0f);
                            in_ptr[di + 2] = (_Float16)(src_img.rgb[si + 2] / 255.0f);
                        }
                    }

                    int pct_lo = 5 + (int)(ti * 85.0 / total_tiles);
                    int pct_hi = 5 + (int)((ti + 1) * 85.0 / total_tiles);
                    total_ms += run_tile(tH, tW, emit_progress, pct_lo, pct_hi);

                    const uint8_t* o_ptr = (const uint8_t*)[buf_out contents];
                    int offX = p * 4, offY = p * 4;
                    for (int y = 0; y < th * 4; ++y) {
                        const uint8_t* row_src = o_ptr + (((size_t)(offY + y) * (tW * 4)) + offX) * 4;
                        uint8_t* row_dst = out_rgba.data() + (((size_t)(y0 * 4 + y) * outW) + x0 * 4) * 4;
                        memcpy(row_dst, row_src, (size_t)tw * 4 * 4);
                    }
                    ++ti;
                }
            }
            if (emit_progress) { printf("PROGRESS 92\n"); fflush(stdout); }
            return total_ms;
        };

        if (n_runs <= 1) {
            double ms = run_full(true);
            printf("time=%.2f ms (%dx%d -> %dx%d)\n", ms, origW, origH, outW, outH);
        } else {
            double w_ms = run_full(false);
            std::vector<double> ts;
            for (int i = 0; i < n_runs; ++i) ts.push_back(run_full(false));
            std::sort(ts.begin(), ts.end());
            printf("warmup=%.2f ms  median=%.2f ms [%.2f-%.2f] (%dx%d -> %dx%d)\n",
                   w_ms, ts[ts.size()/2], ts.front(), ts.back(), origW, origH, outW, outH);
        }

        upscale_alpha_and_apply(src_img, outW, outH, out_rgba);
        bool ok = save_png_straight(out_path, outW, outH, out_rgba.data(), src_img.hasAlpha, src_img.colorSpace);
        if (src_img.colorSpace) CGColorSpaceRelease(src_img.colorSpace);
        if (!ok) {
            fprintf(stderr, "Save failed: %s\n", out_path);
            return 1;
        }
        printf("Saved %s\n", out_path);
    }
    return 0;
}
