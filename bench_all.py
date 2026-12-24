#!/usr/bin/env python3
"""Reproducible whole-process benchmark & verification suite for MetalUpscaler (Apple M5).

Generates free-to-share test fixtures in a temp folder and logs every timing, accuracy,
tiling-seam, EXIF-pixel, alpha, and Display P3 check to logs/bench_and_accuracy.log.
"""
from __future__ import annotations
import math, os, subprocess, tempfile, time
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", "/Applications/Upscayl.app/Contents/Resources/models")
STOCK_BIN = os.environ.get("STOCK_BIN", "/Applications/Upscayl.app/Contents/Resources/bin/upscayl-bin")
RRDB_BIN = os.path.join(HERE, "build", "metalupscaler_rrdb")
LITE_BIN = os.path.join(HERE, "build", "metalupscaler_lite")
LOG_PATH = os.path.join(HERE, "logs", "bench_and_accuracy.log")
OPT_PHOTO = os.environ.get("BENCH_PHOTO", "")

def wall(cmd: list[str]) -> float:
    t0 = time.monotonic()
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.monotonic() - t0
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-400:]}")
    return dt

def compare_rgb(a_path: str, b_path: str) -> tuple[float, float, float, float]:
    A = np.asarray(Image.open(a_path).convert("RGB"), dtype=np.float32)
    B = np.asarray(Image.open(b_path).convert("RGB"), dtype=np.float32)
    d = np.abs(A - B)
    mse = float((d ** 2).mean())
    psnr = 99.99 if mse == 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))
    return psnr, float(d.mean()), float(d.max()), 100.0 * float((d == 0).mean())

def make_synthetic(path: str, size: int = 512) -> None:
    yy, xx = np.mgrid[0:size, 0:size]
    px = np.zeros((size, size, 3), dtype=np.uint8)
    px[..., 0] = (xx * 255 // (size - 1)).astype(np.uint8)
    px[..., 1] = (yy * 255 // (size - 1)).astype(np.uint8)
    px[..., 2] = (((xx ^ yy) * 2) & 255).astype(np.uint8)
    im = Image.fromarray(px)
    dr = ImageDraw.Draw(im)
    s = size / 512.0
    dr.rectangle([int(60*s), int(60*s), int(240*s), int(240*s)], fill=(240, 80, 40), outline=(255, 255, 255), width=max(2, int(4*s)))
    dr.ellipse([int(260*s), int(100*s), int(460*s), int(300*s)], fill=(30, 180, 220), outline=(10, 10, 10), width=max(2, int(5*s)))
    dr.line([0, int(480*s), size - 1, int(220*s)], fill=(255, 230, 0), width=max(2, int(6*s)))
    im.save(path, "PNG")

def make_transparent_logo(path: str) -> None:
    im = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.ellipse([16, 16, 112, 112], fill=(255, 200, 40, 255))
    dr.rectangle([42, 42, 86, 86], fill=(20, 120, 255, 180))
    im.save(path, "PNG")

def make_exif_rot90_jpeg(path: str) -> None:
    # Stored 200x100 with yellow band on LEFT (x in [0, 50]).
    # With EXIF orientation 6 (Rotate 90 CW), yellow band MUST end up at the TOP.
    im = Image.new("RGB", (200, 100), (40, 60, 180))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 50, 99], fill=(255, 220, 0))
    exif = im.getexif()
    exif[274] = 6
    im.save(path, "JPEG", exif=exif, quality=95)

def make_display_p3_png(path: str) -> None:
    swift = f'''
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
let p3 = CGColorSpace(name: CGColorSpace.displayP3)!
let ctx = CGContext(data: nil, width: 256, height: 256, bitsPerComponent: 8, bytesPerRow: 256 * 4,
                    space: p3, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)!
ctx.setFillColor(CGColor(colorSpace: p3, components: [0.98, 0.05, 0.05, 1.0])!)
ctx.fill(CGRect(x: 0, y: 0, width: 128, height: 256))
ctx.setFillColor(CGColor(colorSpace: p3, components: [0.05, 0.98, 0.15, 1.0])!)
ctx.fill(CGRect(x: 128, y: 0, width: 128, height: 128))
ctx.setFillColor(CGColor(colorSpace: p3, components: [0.08, 0.35, 0.98, 1.0])!)
ctx.fill(CGRect(x: 128, y: 128, width: 128, height: 128))
let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: "{path}") as CFURL, UTType.png.identifier as CFString, 1, nil)!
CGImageDestinationAddImage(dst, ctx.makeImage()!, nil)
assert(CGImageDestinationFinalize(dst))
'''
    subprocess.run(["swift", "-e", swift], check=True)

def get_profile(path: str) -> str:
    r = subprocess.run(["sips", "-g", "profile", path], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if "profile:" in line:
            return line.split("profile:", 1)[1].strip()
    return "unknown"

def log(fh, line: str) -> None:
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()

def main() -> int:
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, open(LOG_PATH, "w", encoding="utf-8") as fh:
        if OPT_PHOTO and os.path.exists(OPT_PHOTO):
            src_im = Image.open(OPT_PHOTO).convert("RGB")
            inp_512 = os.path.join(tmp, "photo_512.png")
            src_im.resize((512, 512), Image.Resampling.LANCZOS).save(inp_512, "PNG")
            inp_1024 = os.path.join(tmp, "photo_1024.png")
            src_im.resize((1024, 1024), Image.Resampling.LANCZOS).save(inp_1024, "PNG")
            inp_label = f"{os.path.basename(OPT_PHOTO)} (resized to 512/1024)"
        else:
            inp_512 = os.path.join(tmp, "synth_512.png")
            make_synthetic(inp_512, 512)
            inp_1024 = os.path.join(tmp, "synth_1024.png")
            make_synthetic(inp_1024, 1024)
            inp_label = "synthetic (512/1024)"

        inp_256 = os.path.join(tmp, "bench_256.png")
        Image.open(inp_512).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS).save(inp_256, "PNG")
        inp_odd = os.path.join(tmp, "bench_500x333.png")
        Image.open(inp_512).convert("RGB").resize((500, 333), Image.Resampling.LANCZOS).save(inp_odd, "PNG")
        inp_alpha = os.path.join(tmp, "logo_alpha.png")
        make_transparent_logo(inp_alpha)
        inp_exif = os.path.join(tmp, "exif_rot90.jpg")
        make_exif_rot90_jpeg(inp_exif)
        inp_p3 = os.path.join(tmp, "display_p3.png")
        make_display_p3_png(inp_p3)

        log(fh, f"=== MetalUpscaler Whole-Process Alternating Benchmark ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")
        log(fh, f"Input: {inp_label}  |  Models: {MODELS_DIR}")

        # 1. All 6 Metal 4 models, 3x alternating A,B,A,B,A,B at 512x512 -> 2048x2048
        log(fh, "\n--- Single-pass 4x (512x512 -> 2048x2048, 3x alternating, --runs 1) ---")
        models = [
            ("upscayl-lite-4x", LITE_BIN),
            ("high-fidelity-4x", RRDB_BIN),
            ("upscayl-standard-4x", RRDB_BIN),
            ("ultrasharp-4x", RRDB_BIN),
            ("remacri-4x", RRDB_BIN),
            ("ultramix-balanced-4x", RRDB_BIN),
        ]
        for model, ebin in models:
            m5_out = os.path.join(tmp, f"{model}_m5.png")
            st_out = os.path.join(tmp, f"{model}_st.png")
            c_m5 = [ebin, os.path.join(MODELS_DIR, f"{model}.bin"), inp_512, m5_out, "--runs", "1"]
            c_st = [STOCK_BIN, "-i", inp_512, "-o", st_out, "-m", MODELS_DIR, "-n", model, "-s", "4", "-f", "png"]
            tm5, tst = [], []
            for _ in range(3):
                tm5.append(wall(c_m5))
                tst.append(wall(c_st))
            psnr, mae, mx, ex = compare_rgb(m5_out, st_out)
            med_m5, med_st = sorted(tm5)[1], sorted(tst)[1]
            log(fh, f"{model:22s}  m5={med_m5:.3f}s {[round(x,3) for x in tm5]}  stock={med_st:.3f}s {[round(x,3) for x in tst]}  speedup={med_st/med_m5:.2f}x  PSNR={psnr:.2f}dB MAE={mae:.4f} max={mx:.0f} exact={ex:.1f}%")

        # 2. Larger input (tiled): 1024x1024 -> 4096x4096, default --tile 512 --pad 64
        log(fh, "\n--- Single-pass 4x tiled (1024x1024 -> 4096x4096, high-fidelity-4x, --tile 512 --pad 64) ---")
        o1k_m5 = os.path.join(tmp, "hf_1k_tiled.png")
        o1k_unt = os.path.join(tmp, "hf_1k_untiled.png")
        o1k_st = os.path.join(tmp, "hf_1k_st.png")
        t_m5_1k = wall([RRDB_BIN, os.path.join(MODELS_DIR, "high-fidelity-4x.bin"), inp_1024, o1k_m5, "--runs", "1"])
        t_st_1k = wall([STOCK_BIN, "-i", inp_1024, "-o", o1k_st, "-m", MODELS_DIR, "-n", "high-fidelity-4x", "-s", "4", "-f", "png"])
        psnr_1k, mae_1k, mx_1k, ex_1k = compare_rgb(o1k_m5, o1k_st)
        log(fh, f"1024-tiled-vs-stock     m5={t_m5_1k:.3f}s  stock={t_st_1k:.3f}s  speedup={t_st_1k/t_m5_1k:.2f}x  PSNR={psnr_1k:.2f}dB MAE={mae_1k:.4f} max={mx_1k:.0f} exact={ex_1k:.1f}%")

        # Tiling seam test: tiled (--tile 512 --pad 64) vs untiled (--tile 2048)
        t_unt_1k = wall([RRDB_BIN, os.path.join(MODELS_DIR, "high-fidelity-4x.bin"), inp_1024, o1k_unt, "--runs", "1", "--tile", "2048"])
        A = np.asarray(Image.open(o1k_m5).convert("RGB"), dtype=np.float32)
        B = np.asarray(Image.open(o1k_unt).convert("RGB"), dtype=np.float32)
        diff = np.abs(A - B)
        seam_v = diff[:, 2044:2052, :]
        seam_h = diff[2044:2052, :, :]
        log(fh, f"seam (tiled vs untiled): untiled={t_unt_1k:.3f}s  overall_MAE={diff.mean():.4f} max={diff.max():.0f}  x=2048_MAE={seam_v.mean():.4f} max={seam_v.max():.0f}  y=2048_MAE={seam_h.mean():.4f} max={seam_h.max():.0f}")

        # 3. Double 16x (256 -> 1024 -> 4096), 3x alternating + max-error localization
        log(fh, "\n--- Double Upscayl 16x (256->1024->4096, high-fidelity-4x, 3x alternating) ---")
        tm5, tst = [], []
        m5_p1, m5_p2 = os.path.join(tmp, "d_m5_p1.png"), os.path.join(tmp, "d_m5_p2.png")
        st_p1, st_p2 = os.path.join(tmp, "d_st_p1.png"), os.path.join(tmp, "d_st_p2.png")
        for _ in range(3):
            t1 = wall([RRDB_BIN, os.path.join(MODELS_DIR, "high-fidelity-4x.bin"), inp_256, m5_p1, "--runs", "1"])
            t2 = wall([RRDB_BIN, os.path.join(MODELS_DIR, "high-fidelity-4x.bin"), m5_p1, m5_p2, "--runs", "1"])
            tm5.append(t1 + t2)
            s1 = wall([STOCK_BIN, "-i", inp_256, "-o", st_p1, "-m", MODELS_DIR, "-n", "high-fidelity-4x", "-s", "4", "-f", "png"])
            s2 = wall([STOCK_BIN, "-i", st_p1, "-o", st_p2, "-m", MODELS_DIR, "-n", "high-fidelity-4x", "-s", "4", "-f", "png"])
            tst.append(s1 + s2)
        psnr, mae, mx, ex = compare_rgb(m5_p2, st_p2)
        med_m5, med_st = sorted(tm5)[1], sorted(tst)[1]
        D = np.abs(np.asarray(Image.open(m5_p2).convert("RGB"), dtype=np.float32) - np.asarray(Image.open(st_p2).convert("RGB"), dtype=np.float32))
        dmax = D.max(axis=2)
        iy, ix = np.unravel_index(int(np.argmax(dmax)), dmax.shape)
        near_seam = (abs(int(ix) - 2048) <= 16) or (abs(int(iy) - 2048) <= 16)
        log(fh, f"{'double-16x-hf':22s}  m5={med_m5:.3f}s {[round(x,3) for x in tm5]}  stock={med_st:.3f}s {[round(x,3) for x in tst]}  speedup={med_st/med_m5:.2f}x  PSNR={psnr:.2f}dB MAE={mae:.4f} max={mx:.0f} exact={ex:.1f}%")
        log(fh, f"double-16x max_err loc: (y={iy}, x={ix}) val={dmax[iy, ix]:.0f} near_tile_seam={near_seam} p99={np.percentile(dmax, 99):.1f} p99.9={np.percentile(dmax, 99.9):.1f}")

        # 4. Verification checks (alpha, odd-size pixels, EXIF pixel orientation, Display P3)
        log(fh, "\n--- Verification checks ---")
        for name, ebin, model in [("rrdb", RRDB_BIN, "high-fidelity-4x"), ("lite", LITE_BIN, "upscayl-lite-4x")]:
            a_m5 = os.path.join(tmp, f"alpha_{name}_m5.png")
            a_st = os.path.join(tmp, f"alpha_{name}_st.png")
            wall([ebin, os.path.join(MODELS_DIR, f"{model}.bin"), inp_alpha, a_m5, "--runs", "1"])
            wall([STOCK_BIN, "-i", inp_alpha, "-o", a_st, "-m", MODELS_DIR, "-n", model, "-s", "4", "-f", "png"])
            im_a = np.asarray(Image.open(a_m5).convert("RGBA"))
            psnr_a, mae_a, _, _ = compare_rgb(a_m5, a_st)
            log(fh, f"alpha ({name:4s}): size={im_a.shape[1]}x{im_a.shape[0]} corner_alpha={int(im_a[0,0,3])} center_alpha={int(im_a[im_a.shape[0]//2, im_a.shape[1]//2, 3])} rgb_PSNR_vs_stock={psnr_a:.2f}dB MAE={mae_a:.4f}")

            o_m5 = os.path.join(tmp, f"odd_{name}_m5.png")
            o_st = os.path.join(tmp, f"odd_{name}_st.png")
            wall([ebin, os.path.join(MODELS_DIR, f"{model}.bin"), inp_odd, o_m5, "--runs", "1"])
            wall([STOCK_BIN, "-i", inp_odd, "-o", o_st, "-m", MODELS_DIR, "-n", model, "-s", "4", "-f", "png"])
            psnr_o, mae_o, _, ex_o = compare_rgb(o_m5, o_st)
            OA = np.asarray(Image.open(o_m5).convert("RGB"), dtype=np.float32)
            OB = np.asarray(Image.open(o_st).convert("RGB"), dtype=np.float32)
            edge_mae = float(np.abs(OA[:, -8:, :] - OB[:, -8:, :]).mean())
            log(fh, f"odd   ({name:4s}): size={OA.shape[1]}x{OA.shape[0]} PSNR={psnr_o:.2f}dB MAE={mae_o:.4f} edge_MAE={edge_mae:.4f} exact={ex_o:.1f}%")

            e_m5 = os.path.join(tmp, f"exif_{name}_m5.png")
            wall([ebin, os.path.join(MODELS_DIR, f"{model}.bin"), inp_exif, e_m5, "--runs", "1"])
            EA = np.asarray(Image.open(e_m5).convert("RGB"))
            top_rgb = EA[40, EA.shape[1] // 2]
            bot_rgb = EA[-40, EA.shape[1] // 2]
            yellow_top = bool(top_rgb[0] > 200 and top_rgb[1] > 170 and top_rgb[2] < 80)
            log(fh, f"exif  ({name:4s}): size={EA.shape[1]}x{EA.shape[0]} top_rgb={top_rgb.tolist()} bot_rgb={bot_rgb.tolist()} yellow_at_top={yellow_top}")

            p_m5 = os.path.join(tmp, f"p3_{name}_m5.png")
            wall([ebin, os.path.join(MODELS_DIR, f"{model}.bin"), inp_p3, p_m5, "--runs", "1"])
            prof = get_profile(p_m5)
            PA = np.asarray(Image.open(p_m5).convert("RGB"))
            log(fh, f"p3    ({name:4s}): profile='{prof}' red={PA[32,32].tolist()} blue={PA[32,-32].tolist()} green={PA[-32,-32].tolist()}")

        log(fh, "\nDONE")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
