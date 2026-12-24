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

// Single-file native Apple M5 Metal 4 SRVGGNetCompact upscaler for Upscayl's upscayl-lite-4x.bin.
// Zero external dependencies, zero Xcode, zero CMake. Uses CoreGraphics/ImageIO + Metal 4 mpp::tensor_ops.

struct ConvArgs {
    int32_t H;
    int32_t W;
    int32_t IC;
    int32_t OC;
    int32_t has_prelu;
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
    int32_t IC;
    int32_t OC;
    int32_t has_prelu;
};

// First layer: RGB (3ch, NHWC half) -> 64ch (NHWC half), fused bias + PReLU
kernel void conv3x3_first_prelu(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]],
        device const half * w    [[buffer(2)]], // [OC=64, 3*9=27] row-major (kh,kw,ic)
        device const float * b   [[buffer(3)]],
        device const float * pr  [[buffer(4)]],
        device half * y          [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]) {
    const int x_pos = gid.x;
    const int y_pos = gid.y;
    if (x_pos >= args.W || y_pos >= args.H) return;

    const int OC = args.OC;
    device half * out = y + ((y_pos * args.W + x_pos) * OC);
    for (int oc = 0; oc < OC; ++oc) {
        device const half * wo = w + oc * 27;
        float acc = b[oc];
        for (int kh = -1; kh <= 1; ++kh) {
            const int iy = y_pos + kh;
            if ((uint)iy >= (uint)args.H) continue;
            for (int kw = -1; kw <= 1; ++kw) {
                const int ix = x_pos + kw;
                if ((uint)ix >= (uint)args.W) continue;
                device const half * px = x + ((iy * args.W + ix) * 3);
                const int kbase = ((kh + 1) * 3 + (kw + 1)) * 3;
                acc += float(px[0]) * float(wo[kbase + 0]);
                acc += float(px[1]) * float(wo[kbase + 1]);
                acc += float(px[2]) * float(wo[kbase + 2]);
            }
        }
        if (args.has_prelu && acc < 0.0f) acc *= pr[oc];
        out[oc] = half(acc);
    }
}

// Fast Metal 4 tensor core Conv3x3 (NHWC half, IC=64, K=576, OC=64 or 48 padded to 64) + fused bias + PReLU.
// Grid: (ceil(H*W / 64), 1, 1), Threadgroup: (128, 1, 1) = 4 simdgroups.
// Tile: NRA=64 output pixels x NRB=64 output channels, NK=64 reduction chunk (64*64*2 = 8192 B shmem).
kernel void conv3x3_ic64_tensor_prelu(
        constant ConvArgs & args [[buffer(0)]],
        device const half * x    [[buffer(1)]], // [H, W, 64] half
        device       half * w    [[buffer(2)]], // [64, 576] half (OC_pad=64, K=9*64, row-major [kh,kw,ic])
        device const float * b   [[buffer(3)]], // [OC]
        device const float * pr  [[buffer(4)]], // [OC]
        device       half * y    [[buffer(5)]], // [H, W, OC] half
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    constexpr int NRA = 64; // output pixels
    constexpr int NRB = 64; // output channels
    constexpr int NK  = 64; // one full 64-channel tap per step!
    constexpr int HW_STRIDE = NK;

    const int HW = args.H * args.W;
    const int p0 = tgpig.x * NRA;

    threadgroup half * sa = (threadgroup half *) shmem;

    // 128 threads load 64x64 half = 4096 halfs = 32 halfs/thread = 4 half4 pairs? Actually 8x half4 (32 bytes = 16 halfs * 2)!
    // Better: each thread handles 1 pixel (row = tiitg & 63) and 32 contiguous channels (half = (tiitg >> 6) * 32)
    const int row = tiitg & 63;
    const int c_off = (tiitg >> 6) * 32;
    const int p = p0 + row;
    const bool pok = p < HW;
    const int py = pok ? (p / args.W) : 0;
    const int px = pok ? (p % args.W) : 0;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto tB0 = tensor(w,  dextents<int32_t, 2>(576, 64), array<int, 2>({1, 576}));
    auto tA0 = tensor(sa, dextents<int32_t, 2>(NK, NRA), array<int, 2>({1, HW_STRIDE}));
    auto cT  = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tA0), float>();

    // Zero accumulator explicitly? matmul2d get_destination_cooperative_tensor may hold garbage on first run.
    for (int i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.0f;
    }

    // 9 taps (kh, kw) in [-1, 1] x [-1, 1], each tap is EXACTLY 64 contiguous channels!
    for (int t = 0; t < 9; ++t) {
        const int kh = (t / 3) - 1;
        const int kw = (t % 3) - 1;
        const int iy = py + kh;
        const int ix = px + kw;
        const bool ok = pok && ((uint)iy < (uint)args.H) && ((uint)ix < (uint)args.W);

        threadgroup half4 * dst4 = (threadgroup half4 *)(sa + row * HW_STRIDE + c_off);
        if (ok) {
            device const half4 * src4 = (device const half4 *)(x + ((iy * args.W + ix) * 64) + c_off);
            #pragma clang loop unroll(full)
            for (int v = 0; v < 8; ++v) {
                dst4[v] = src4[v];
            }
        } else {
            #pragma clang loop unroll(full)
            for (int v = 0; v < 8; ++v) {
                dst4[v] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tAv = tensor(sa, dextents<int32_t, 2>(64, NRA), array<int, 2>({1, HW_STRIDE}));
        auto tBv = tensor(w + t * 64, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 576}));
        mm.run(tBv, tAv, cT);

        if (t < 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Store cT to shared memory (reuse shmem as 64x64 float? No, 8192 B holds 64x64 half!)
    // Store cT directly to half tile in shmem, wait barrier, then apply fused bias+PReLU and write coalesced NHWC!
    threadgroup float * sy = (threadgroup float *) shmem;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tD = tensor(sy, dextents<int32_t, 2>(NRA, NRB), array<int, 2>({1, NRA}));
    cT.store(tD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pok) {
        device half * out = y + p * args.OC;
        const int lim = min(32, args.OC - c_off);
        for (int i = 0; i < lim; ++i) {
            const int oc = c_off + i;
            float v = sy[oc * 64 + row] + b[oc];
            if (args.has_prelu && v < 0.0f) v *= pr[oc];
            out[oc] = half(v);
        }
    }
}

// Final step: PixelShuffle(4) on 48-ch NHWC + NearestUpsample(4) residual from input RGB -> RGBA8 output
kernel void pixel_shuffle_4x_add(
        constant int32_t & H     [[buffer(0)]],
        constant int32_t & W     [[buffer(1)]],
        device const half * feat [[buffer(2)]], // [H, W, 48] = [H, W, 3, 4, 4] in PyTorch order (c*16 + ry*4 + rx)
        device const half * inp  [[buffer(3)]], // [H, W, 3]
        device uchar4 * rgba     [[buffer(4)]], // [4H, 4W]
        uint2 gid [[thread_position_in_grid]]) {
    const int OW = W * 4;
    const int OH = H * 4;
    if ((int)gid.x >= OW || (int)gid.y >= OH) return;

    const int ox = gid.x;
    const int oy = gid.y;
    const int ix = ox >> 2;
    const int iy = oy >> 2;
    const int rx = ox & 3;
    const int ry = oy & 3;
    const int sub = ry * 4 + rx;

    device const half * f = feat + ((iy * W + ix) * 48);
    device const half * p = inp  + ((iy * W + ix) * 3);

    float r = clamp(float(f[0 * 16 + sub]) + float(p[0]), 0.0f, 1.0f);
    float g = clamp(float(f[1 * 16 + sub]) + float(p[1]), 0.0f, 1.0f);
    float b = clamp(float(f[2 * 16 + sub]) + float(p[2]), 0.0f, 1.0f);

    rgba[oy * OW + ox] = uchar4(
        (uchar)(r * 255.0f + 0.5f),
        (uchar)(g * 255.0f + 0.5f),
        (uchar)(b * 255.0f + 0.5f),
        255
    );
}
)METAL";

struct LoadedImage {
    int W = 0, H = 0;
    bool hasAlpha = false;
    std::vector<_Float16> nhwc;
    std::vector<uint8_t> alpha;
    CGColorSpaceRef colorSpace = NULL;
};

static bool load_image_exif_straight(const char* path, LoadedImage& out) {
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

    out.W = (int)CGImageGetWidth(img);
    out.H = (int)CGImageGetHeight(img);
    CGColorSpaceRef srcCS = CGImageGetColorSpace(img);
    if (srcCS && CGColorSpaceGetModel(srcCS) == kCGColorSpaceModelRGB) {
        out.colorSpace = CGColorSpaceRetain(srcCS);
    } else {
        out.colorSpace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    }

    size_t n = (size_t)out.W * out.H;
    std::vector<uint8_t> rgba(n * 4);
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), out.W, out.H, 8, out.W * 4, out.colorSpace,
                                             kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    if (!ctx) { CGColorSpaceRelease(out.colorSpace); out.colorSpace = NULL; CGImageRelease(img); return false; }
    CGContextDrawImage(ctx, CGRectMake(0, 0, out.W, out.H), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    out.nhwc.resize(n * 3);
    out.alpha.resize(n);
    out.hasAlpha = false;
    for (size_t i = 0; i < n; ++i) {
        uint8_t a = rgba[i * 4 + 3];
        out.alpha[i] = a;
        if (a < 255) out.hasAlpha = true;
        if (a == 0) {
            out.nhwc[i*3+0] = (_Float16)0.0f;
            out.nhwc[i*3+1] = (_Float16)0.0f;
            out.nhwc[i*3+2] = (_Float16)0.0f;
        } else {
            float inv = (a == 255) ? (1.0f / 255.0f) : (1.0f / (float)a);
            out.nhwc[i*3+0] = (_Float16)std::min(1.0f, rgba[i*4+0] * inv);
            out.nhwc[i*3+1] = (_Float16)std::min(1.0f, rgba[i*4+1] * inv);
            out.nhwc[i*3+2] = (_Float16)std::min(1.0f, rgba[i*4+2] * inv);
        }
    }
    if (!out.hasAlpha) out.alpha.clear();
    return true;
}

static bool save_png_straight(const char* path, const LoadedImage& src, int outW, int outH, uint8_t* rgba) {
    if (src.hasAlpha) {
        std::vector<uint8_t> up_a((size_t)outW * outH);
        CGColorSpaceRef gray = CGColorSpaceCreateDeviceGray();
        CGContextRef ctx = CGBitmapContextCreate(up_a.data(), outW, outH, 8, outW, gray, kCGImageAlphaNone);
        CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, src.alpha.data(), (size_t)src.W * src.H, NULL);
        CGImageRef aimg = CGImageCreate(src.W, src.H, 8, 8, src.W, gray, kCGImageAlphaNone, prov, NULL, false, kCGRenderingIntentDefault);
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, outW, outH), aimg);
        CGImageRelease(aimg); CGDataProviderRelease(prov); CGContextRelease(ctx); CGColorSpaceRelease(gray);
        for (size_t i = 0; i < (size_t)outW * outH; ++i) rgba[i * 4 + 3] = up_a[i];
    }
    CGColorSpaceRef outCS = src.colorSpace ? CGColorSpaceRetain(src.colorSpace) : CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGDataProviderRef prov = CGDataProviderCreateWithData(NULL, rgba, (size_t)outW * outH * 4, NULL);
    CGBitmapInfo bi = (src.hasAlpha ? kCGImageAlphaLast : kCGImageAlphaNoneSkipLast) | kCGBitmapByteOrder32Big;
    CGImageRef img = CGImageCreate(outW, outH, 8, 32, outW * 4, outCS, bi, prov, NULL, false, kCGRenderingIntentDefault);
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

// Reorder ncnn [OC, IC, 3, 3] -> [OC_pad, 9, IC] half (so each tap is contiguous IC channels)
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
            fprintf(stderr, "Usage: %s <model.bin> <input.png> <output.png> [--runs N]\n", argv[0]);
            return 1;
        }
        const char* model_path = argv[1];
        const char* inp_path = argv[2];
        const char* out_path = argv[3];
        int n_runs = 1;
        for (int i = 4; i + 1 < argc; ++i) {
            if (std::string(argv[i]) == "--runs") n_runs = std::max(1, atoi(argv[i + 1]));
        }

        LoadedImage src_img;
        if (!load_image_exif_straight(inp_path, src_img)) {
            fprintf(stderr, "Failed to load input image: %s\n", inp_path);
            return 1;
        }
        const int W = src_img.W, H = src_img.H;
        printf("Loaded %s (%dx%d, alpha=%d)\n", inp_path, W, H, src_img.hasAlpha ? 1 : 0);

        // Load upscayl-lite-4x.bin (34 conv layers: 3->64, 32x 64->64, 64->48)
        std::ifstream f(model_path, std::ios::binary);
        if (!f) { fprintf(stderr, "Failed to open model: %s\n", model_path); return 1; }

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
        id<MTLComputePipelineState> pso_first = make_pso("conv3x3_first_prelu");
        id<MTLComputePipelineState> pso_mid   = make_pso("conv3x3_ic64_tensor_prelu");
        id<MTLComputePipelineState> pso_ps    = make_pso("pixel_shuffle_4x_add");

        struct Layer { id<MTLBuffer> w, b, pr; int IC, OC, has_prelu; };
        std::vector<Layer> layers;
        for (int i = 0; i < 34; ++i) {
            int IC = (i == 0) ? 3 : 64;
            int OC = (i == 33) ? 48 : 64;
            int OC_pad = (i == 0) ? OC : 64;
            int has_pr = (i < 33) ? 1 : 0;

            uint32_t flag = 0;
            f.read(reinterpret_cast<char*>(&flag), 4);
            if (flag != 0x01306b47) { fprintf(stderr, "Layer %d unexpected flag 0x%08x\n", i, flag); return 1; }
            std::vector<uint16_t> w_raw((size_t)OC * IC * 9);
            f.read(reinterpret_cast<char*>(w_raw.data()), w_raw.size() * 2);
            std::vector<float> b(OC_pad, 0.0f), pr(OC_pad, 0.0f);
            f.read(reinterpret_cast<char*>(b.data()), OC * 4);
            if (has_pr) f.read(reinterpret_cast<char*>(pr.data()), OC * 4);

            auto w_re = reorder_conv3x3(w_raw, IC, OC, OC_pad);
            Layer L;
            L.w  = [dev newBufferWithBytes:w_re.data() length:w_re.size()*2 options:MTLResourceStorageModeShared];
            L.b  = [dev newBufferWithBytes:b.data()    length:b.size()*4    options:MTLResourceStorageModeShared];
            L.pr = [dev newBufferWithBytes:pr.data()   length:pr.size()*4   options:MTLResourceStorageModeShared];
            L.IC = IC; L.OC = OC; L.has_prelu = has_pr;
            layers.push_back(L);
        }
        printf("Loaded %zu layers from %s\n", layers.size(), model_path);

        size_t hw = (size_t)W * H;
        id<MTLBuffer> buf_in = [dev newBufferWithBytes:src_img.nhwc.data() length:hw*3*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_a  = [dev newBufferWithLength:hw*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b  = [dev newBufferWithLength:hw*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [dev newBufferWithLength:hw*16*4 options:MTLResourceStorageModeShared];

        auto run_once = [&]() -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Layer 0: 3 -> 64
            {
                ConvArgs a = {H, W, 3, 64, 1};
                [enc setComputePipelineState:pso_first];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:buf_in offset:0 atIndex:1];
                [enc setBuffer:layers[0].w offset:0 atIndex:2];
                [enc setBuffer:layers[0].b offset:0 atIndex:3];
                [enc setBuffer:layers[0].pr offset:0 atIndex:4];
                [enc setBuffer:buf_a offset:0 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }

            id<MTLBuffer> src = buf_a, dst = buf_b;
            for (int i = 1; i < 34; ++i) {
                ConvArgs a = {H, W, 64, layers[i].OC, layers[i].has_prelu};
                [enc setComputePipelineState:pso_mid];
                [enc setBytes:&a length:sizeof(a) atIndex:0];
                [enc setBuffer:src offset:0 atIndex:1];
                [enc setBuffer:layers[i].w offset:0 atIndex:2];
                [enc setBuffer:layers[i].b offset:0 atIndex:3];
                [enc setBuffer:layers[i].pr offset:0 atIndex:4];
                [enc setBuffer:dst offset:0 atIndex:5];
                [enc setThreadgroupMemoryLength:16384 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake((hw + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                std::swap(src, dst);
            }

            // PixelShuffle(4) + NearestUpsample(4) residual
            {
                int32_t h32 = H, w32 = W;
                [enc setComputePipelineState:pso_ps];
                [enc setBytes:&h32 length:4 atIndex:0];
                [enc setBytes:&w32 length:4 atIndex:1];
                [enc setBuffer:src offset:0 atIndex:2];
                [enc setBuffer:buf_in offset:0 atIndex:3];
                [enc setBuffer:buf_out offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(W*4, H*4, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }

            [enc endEncoding];
            auto t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        double gflops = (32.0 * 2.0 * hw * 64.0 * 64.0 * 9.0 + 2.0 * hw * 64.0 * 48.0 * 9.0) / 1e9;
        if (n_runs <= 1) {
            double ms = run_once();
            printf("time=%.2f ms (%.2f TF/s effective, %dx%d -> %dx%d)\n", ms, gflops / ms, W, H, W*4, H*4);
        } else {
            double w_ms = run_once();
            std::vector<double> ts;
            for (int i = 0; i < n_runs; ++i) ts.push_back(run_once());
            std::sort(ts.begin(), ts.end());
            double med = ts[ts.size() / 2];
            printf("warmup=%.2f ms  median=%.2f ms [%.2f-%.2f]  (%.2f TF/s effective, %dx%d -> %dx%d)\n",
                   w_ms, med, ts.front(), ts.back(), gflops / med, W, H, W*4, H*4);
        }

        std::vector<uint8_t> out_rgba((size_t)W * H * 16 * 4);
        memcpy(out_rgba.data(), [buf_out contents], out_rgba.size());
        bool ok = save_png_straight(out_path, src_img, W * 4, H * 4, out_rgba.data());
        if (src_img.colorSpace) CGColorSpaceRelease(src_img.colorSpace);
        if (!ok) {
            fprintf(stderr, "Failed to save %s\n", out_path);
            return 1;
        }
        printf("Saved %s (%dx%d)\n", out_path, W*4, H*4);
    }
    return 0;
}
