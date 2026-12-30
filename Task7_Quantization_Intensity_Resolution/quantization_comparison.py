"""
quantization_comparison.py
--------------------------
Task 7 (PDF Task 4 - Digital Image Fundamentals II):
Quantization - Compare Intensity Resolutions [4 Marks]

Scenario: SafeCure Pharma Tablet Blister-Pack Inspection Line
  - Selected resolution from Task 6 : 1600 x 1200 (2 MP, 0.075 mm/px)
  - Smallest crack contrast         : 8-12 grey levels (8-bit equiv.) below healthy tablet
  - Throughput                      : 4 strips/s (345,600 strips/day continuous)
  - Retention policy                : 30 days on 2 TB edge PC storage
  - Hardware                        : 4 CPU cores, 16 GB RAM, no GPU

Compares intensity resolutions:
  - Technique B : 12-bit raw (4096 levels, uint16, scaled with cv2.normalize / convertScaleAbs)
  - Technique A : 8-bit standard (256 levels, uint8)
  - Technique C : Reduced 6-bit (64 levels, step=4), 5-bit (32 levels, step=8),
                  4-bit (16 levels, step=16) via integer division AND cv2.LUT

Measures across 30 cracked tablets (8-12 GL cracks) + 30 healthy tablets:
  - Crack contrast survival (8-bit equivalent grey levels)
  - Crack detection rate (%) & missed-crack rate (%)
  - False contouring (unique grey levels on smooth coating & PSNR dB)
  - CIE L*a*b* delta-E colour difference on white / yellow / pink tablets
  - Actual compressed PNG file size, JPEG-92 size, daily storage & 30-day storage
  - Spatial sampling vs intensity quantization trade-off under fixed storage
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# SafeCure Pharma constants (2 MP selected in Task 6)
IMG_W = 1600
IMG_H = 1200
STRIPS_PER_SEC = 4
SECONDS_PER_DAY = 24 * 3600
STRIPS_PER_DAY = STRIPS_PER_SEC * SECONDS_PER_DAY   # 345,600 strips/day
DAYS_RETAINED = 30
STRIPS_30_DAYS = STRIPS_PER_DAY * DAYS_RETAINED      # 10,368,000 strips
STORAGE_BUDGET_TB = 2.0

# Bit depths to evaluate: (label, bits, step_in_8bit, levels)
BIT_DEPTHS: list[tuple[str, int, int, int]] = [
    ("12-bit raw", 12, 0,  4096),
    ("8-bit",       8, 1,   256),
    ("6-bit",       6, 4,    64),
    ("5-bit",       5, 8,    32),
    ("4-bit",       4, 16,   16),
]

TABLET_COLOURS_8BIT = {
    "white":  np.array([224.0, 224.0, 222.0]),
    "yellow": np.array([86.0,  204.0, 226.0]),
    "pink":   np.array([154.0, 128.0, 214.0]),
}


# ---------------------------------------------------------------------------
# 12-bit Raw Blister-Strip Master Generator (Smooth Domed Coating!)
# ---------------------------------------------------------------------------

def _draw_smooth_domed_tablet_12bit(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    base_bgr_8bit: np.ndarray,
    crack_depth_8bit: float | None = None,
    crack_angle_deg: float = 90.0,
    noise_std_12bit: float = 8.0,
    rng: np.random.Generator | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """
    Render a smooth 3D-domed pharmaceutical tablet into a uint16 12-bit canvas
    (range 0..4095). Smooth gradual shading makes false contouring clearly
    visible under 4-6 bit re-quantization!
    """
    h, w = canvas.shape[:2]
    x0, x1 = max(0, cx - radius - 4), min(w, cx + radius + 5)
    y0, y1 = max(0, cy - radius - 4), min(h, cy + radius + 5)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dist_c = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    mask = dist_c <= radius

    # Smooth spherical shading profile (100% center-highlight -> 68% edge)
    lx, ly = cx - radius * 0.28, cy - radius * 0.28
    dist_l = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)
    norm_r = np.clip(dist_l / (radius * 1.38), 0.0, 1.0)
    shade = 1.02 - 0.34 * (norm_r ** 1.35)

    # Convert 8-bit base reflectance to 12-bit raw counts (multiply by 16)
    base_12 = base_bgr_8bit.astype(np.float32) * 16.0
    patch = canvas[y0:y1, x0:x1].astype(np.float32)

    for ch in range(3):
        val = base_12[ch] * shade
        if rng is not None and noise_std_12bit > 0:
            val += rng.normal(0.0, noise_std_12bit, size=val.shape).astype(np.float32)
        patch[:, :, ch] = np.where(mask, val, patch[:, :, ch])

    # Optional subtle crack: ONLY 8-12 grey levels (8-bit) = 128-192 counts (12-bit) darker!
    crack_mask_local = np.zeros(mask.shape, dtype=bool)
    if crack_depth_8bit is not None:
        rad = np.deg2rad(crack_angle_deg)
        nx, ny = np.cos(rad), np.sin(rad)
        px, py = -ny, nx
        # Line segment running near tablet center (~55% of radius)
        d_perp = np.abs((xx - cx) * nx + (yy - cy) * ny)
        d_para = np.abs((xx - cx) * px + (yy - cy) * py)
        # 2 px wide hairline crack
        crack_mask_local = mask & (d_perp <= 1.2) & (d_para <= radius * 0.52)
        crack_drop_12 = crack_depth_8bit * 16.0
        for ch in range(3):
            patch[:, :, ch] = np.where(crack_mask_local, patch[:, :, ch] - crack_drop_12, patch[:, :, ch])

    canvas[y0:y1, x0:x1] = np.clip(patch, 0, 4095).astype(np.uint16)
    crack_mask_full = np.zeros((h, w), dtype=bool)
    crack_mask_full[y0:y1, x0:x1] = crack_mask_local
    return (x0, y0, x1, y1), crack_mask_full


def build_12bit_master_strip() -> tuple[np.ndarray, dict[str, tuple[int, int, int]]]:
    """
    Create a realistic 1600x1200 (2 MP) 12-bit raw SafeCure Pharma blister
    strip containing 10 smooth domed tablets (white, yellow, pink).
    Tablet #2 (top row white) has a subtle 10-GL crack.
    Tablet #3 (top row yellow) is smooth for false-contouring inspection.
    """
    rng = np.random.default_rng(707)
    # Dark conveyor belt background
    bg_12 = np.full((IMG_H, IMG_W, 3), 42.0 * 16.0, dtype=np.float32)
    bg_12 += rng.normal(0, 12.0, size=(IMG_H, IMG_W, 1)).astype(np.float32)
    canvas = np.clip(bg_12, 0, 4095).astype(np.uint16)

    # Metallic silver blister foil (90 x 60 mm = 1200 x 800 px at 0.075 mm/px)
    sw, sh = 1200, 800
    sx0, sy0 = (IMG_W - sw) // 2, (IMG_H - sh) // 2
    sx1, sy1 = sx0 + sw, sy0 + sh

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    # Gentle smooth lighting ramp across the foil too
    foil_val = (178.0 + 18.0 * np.sin(xx / sw * np.pi) * np.cos((yy - sh / 2) / sh * 1.1)) * 16.0
    foil_val += rng.normal(0, 14.0, size=(sh, sw)).astype(np.float32)
    foil_bgr = np.repeat(foil_val[:, :, None], 3, axis=2)
    foil_bgr[:, :, 0] += 48.0  # slight cool aluminium tint
    canvas[sy0:sy1, sx0:sx1] = np.clip(foil_bgr, 0, 4095).astype(np.uint16)

    # Heat-seal crimp border (drawn in 12-bit scale)
    cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), (1120, 1150, 1200), 6)
    cv2.rectangle(canvas, (sx0 + 16, sy0 + 16), (sx1 - 16, sy1 - 16), (2200, 2240, 2280), 3)

    # 2 x 5 smooth domed tablets (radius = 84 px -> large smooth surface to show contouring!)
    col_offsets = [-460, -230, 0, 230, 460]
    row_offsets = [-175, 175]
    radius = 84
    layout = [
        ("pink",   None),
        ("white",  10.0),  # 10 GL crack on healthy white tablet!
        ("yellow", None),
        ("white",  None),  # smooth healthy white tablet for false contouring comparison
        ("pink",   None),
        ("yellow", None),
        ("white",  None),
        ("pink",   None),
        ("white",  10.0),
        ("yellow", None),
    ]

    sample_positions: dict[str, tuple[int, int, int]] = {}
    idx = 0
    for dy in row_offsets:
        for dx in col_offsets:
            cx, cy = IMG_W // 2 + dx, IMG_H // 2 + dy
            cname, crack_gl = layout[idx]
            # Pocket rim
            cv2.circle(canvas, (cx, cy), radius + 16, (1760, 1800, 1860), 6, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), radius + 5, (1280, 1310, 1360), 4, cv2.LINE_AA)
            _draw_smooth_domed_tablet_12bit(
                canvas, cx, cy, radius,
                TABLET_COLOURS_8BIT[cname],
                crack_depth_8bit=crack_gl,
                crack_angle_deg=90.0,
                noise_std_12bit=6.0,
                rng=rng,
            )
            if idx == 1:
                sample_positions["cracked_white"] = (cx, cy, radius)
            elif idx == 3:
                sample_positions["smooth_white"] = (cx, cy, radius)
            elif idx == 2:
                sample_positions["smooth_yellow"] = (cx, cy, radius)
            elif idx == 0:
                sample_positions["smooth_pink"] = (cx, cy, radius)
            idx += 1

    # Stamp header text via a uint8 mask (OpenCV 5 putText requires CV_8U)
    txt_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    cv2.putText(
        txt_mask,
        "SafeCure Pharma  |  2 MP 12-bit Raw Master  |  10-GL Crack Inspection",
        (sx0 + 185, sy0 + 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        255,
        3,
        cv2.LINE_AA,
    )
    alpha = (txt_mask.astype(np.float32) / 255.0)[..., None]
    text_col = np.array([850.0, 880.0, 920.0], dtype=np.float32)
    blended = canvas.astype(np.float32) * (1.0 - alpha) + text_col * alpha
    canvas = np.clip(blended, 0, 4095).astype(np.uint16)
    return canvas, sample_positions


def build_crack_evaluation_set() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Create 30 cracked white tablets (crack contrast uniformly spanning 8-12 GL
    over realistic coating reflectance variations 200-232 GL so cracks land at
    varied quantization bin phases!) and 30 matched healthy white tablets.
    """
    rng = np.random.default_rng(1234)
    cracked_items: list[dict[str, Any]] = []
    healthy_items: list[dict[str, Any]] = []

    patch_sz = 140
    cx = cy = patch_sz // 2
    r = 56

    for i in range(30):
        # Vary baseline tablet brightness slightly across realistic batch illumination
        base_g = float(rng.uniform(198.0, 232.0))
        base_bgr = np.array([base_g, base_g, base_g - 1.5])
        crack_gl = float(rng.uniform(8.0, 12.0))
        angle = float(rng.uniform(0.0, 180.0))

        # Cracked tablet (12-bit raw)
        c_raw = np.full((patch_sz, patch_sz, 3), 180 * 16, dtype=np.uint16)
        _, cmask = _draw_smooth_domed_tablet_12bit(
            c_raw, cx, cy, r, base_bgr,
            crack_depth_8bit=crack_gl,
            crack_angle_deg=angle,
            noise_std_12bit=10.0,  # ~0.6 GL read noise
            rng=rng,
        )
        # Healthy twin (exact same noise seed pattern, no crack)
        h_raw = np.full((patch_sz, patch_sz, 3), 180 * 16, dtype=np.uint16)
        _draw_smooth_domed_tablet_12bit(
            h_raw, cx, cy, r, base_bgr,
            crack_depth_8bit=None,
            noise_std_12bit=10.0,
            rng=np.random.default_rng(5000 + i),
        )

        # Build surrounding ring mask (local undisturbed coating beside crack)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        cm_u8 = cmask.astype(np.uint8)
        dil = cv2.dilate(cm_u8, kernel)
        bg_ring = (dil > 0) & (cm_u8 == 0)

        cracked_items.append({
            "raw_12bit": c_raw,
            "crack_mask": cmask,
            "bg_ring": bg_ring,
            "true_crack_gl": crack_gl,
            "base_gl": base_g,
        })
        healthy_items.append({
            "raw_12bit": h_raw,
            "crack_mask": cmask,
            "bg_ring": bg_ring,
        })

    return cracked_items, healthy_items


# ---------------------------------------------------------------------------
# Quantization Techniques (A: 8-bit, B: 12-bit raw, C: 4-6 bit LUT/div)
# ---------------------------------------------------------------------------

def scale_12bit_to_display_8bit(img_12: np.ndarray, method: str = "convertScaleAbs") -> np.ndarray:
    """
    Technique B display scaling: convert uint16 12-bit raw (0..4095) into
    uint8 (0..255) for screen visualization using OpenCV functions.
    """
    if method == "normalize":
        return cv2.normalize(img_12, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # Linear exact bit-shift scaling (1/16 = 0.0625)
    return cv2.convertScaleAbs(img_12, alpha=255.0 / 4095.0)


def quantize_to_bits_lut(img_8bit: np.ndarray, bits: int) -> np.ndarray:
    """
    Technique C: Re-quantize an 8-bit image to reduced bit depth (6, 5, or 4 bit)
    using cv2.LUT (equivalent to (img // step) * step).
    """
    if bits == 8:
        return img_8bit.copy()
    step = 2 ** (8 - bits)
    lut = np.array([(v // step) * step for v in range(256)], dtype=np.uint8)
    return cv2.LUT(img_8bit, lut)


def verify_lut_matches_division(img_8bit: np.ndarray, bits: int) -> bool:
    """Confirm cv2.LUT produces identical output to floor division (img // step * step)."""
    step = 2 ** (8 - bits)
    q_lut = quantize_to_bits_lut(img_8bit, bits)
    q_div = (img_8bit // step) * step
    return bool(np.array_equal(q_lut, q_div))


# ---------------------------------------------------------------------------
# Quantitative Measurements (Contrast, Detection, False Contouring, ΔE, PSNR)
# ---------------------------------------------------------------------------

def compute_psnr(ref_8bit: np.ndarray, test_8bit: np.ndarray) -> float:
    mse = float(np.mean((ref_8bit.astype(np.float64) - test_8bit.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 99.99
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_mean_delta_e_lab(ref_bgr_8: np.ndarray, test_bgr_8: np.ndarray) -> float:
    """Mean perceptual CIE L*a*b* colour difference (Euclidean ΔE in OpenCV Lab)."""
    lab_ref = cv2.cvtColor(ref_bgr_8, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_test = cv2.cvtColor(test_bgr_8, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert OpenCV 8-bit Lab scales to standard CIE scale: L* [0..100], a*/b* [-128..127]
    dL = (lab_ref[:, :, 0] - lab_test[:, :, 0]) * (100.0 / 255.0)
    da = lab_ref[:, :, 1] - lab_test[:, :, 1]
    db = lab_ref[:, :, 2] - lab_test[:, :, 2]
    de = np.sqrt(dL ** 2 + da ** 2 + db ** 2)
    return float(np.mean(de))


def evaluate_crack_survival(
    cracked_items: list[dict[str, Any]],
    bits: int,
    detect_thresh_gl: float = 5.5,
) -> dict[str, Any]:
    """
    Measure surviving crack contrast (8-bit equivalent grey levels), fraction
    of individual crack pixels that collapse to <= 1 GL (vanished), and
    detection rate (%) across 30 tablets with 8-12 GL cracks.
    """
    contrasts: list[float] = []
    vanished_fracs: list[float] = []
    detected = 0

    for item in cracked_items:
        raw_12 = item["raw_12bit"]
        cmask = item["crack_mask"]
        bg_ring = item["bg_ring"]

        if bits == 12:
            # Keep full native 12-bit precision, convert units to 8-bit equiv. GL (/16)
            ch_eq = raw_12[:, :, 1].astype(np.float32) / 16.0
        elif bits == 8:
            img_8 = scale_12bit_to_display_8bit(raw_12, "convertScaleAbs")
            ch_eq = img_8[:, :, 1].astype(np.float32)
        else:
            img_8 = scale_12bit_to_display_8bit(raw_12, "convertScaleAbs")
            q_img = quantize_to_bits_lut(img_8, bits)
            ch_eq = q_img[:, :, 1].astype(np.float32)

        bg_val = float(np.median(ch_eq[bg_ring]))
        crack_px = ch_eq[cmask]
        crack_val = float(np.median(crack_px))
        contrast_gl = max(0.0, bg_val - crack_val)
        # Fraction of crack pixels wiped out (<= 1.0 GL darker than adjacent healthy coating)
        vanished_fracs.append(float(np.mean((bg_val - crack_px) <= 1.0)) * 100.0)
        contrasts.append(contrast_gl)
        if contrast_gl >= detect_thresh_gl:
            detected += 1

    total = len(cracked_items)
    missed = total - detected
    return {
        "mean_contrast_gl": float(np.mean(contrasts)),
        "min_contrast_gl": float(np.min(contrasts)),
        "max_contrast_gl": float(np.max(contrasts)),
        "vanished_px_pct": float(np.mean(vanished_fracs)),
        "detected": detected,
        "total": total,
        "det_rate_pct": (detected / total) * 100.0,
        "miss_rate_pct": (missed / total) * 100.0,
    }


def count_unique_levels_in_tablet(img_8bit: np.ndarray, center: tuple[int, int, int]) -> int:
    """Count unique Green-channel quantized levels inside smooth tablet face."""
    cx, cy, r = center
    roi_g = img_8bit[cy - r + 10 : cy + r - 10, cx - r + 10 : cx + r - 10, 1]
    return int(len(np.unique(roi_g)))


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all(project_dir: Path) -> None:
    out_dir = project_dir / "quantized_output"
    res_dir = project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build 12-bit raw master blister strip + 30-tablet crack evaluation set
    master_12, sample_pos = build_12bit_master_strip()
    cracked_items, _ = build_crack_evaluation_set()

    # Save native 12-bit raw (uint16 PNG) and normalized display PNG
    raw_12_path = out_dir / "strip_12bit_raw_uint16.png"
    cv2.imwrite(str(raw_12_path), master_12)
    disp_12_norm = scale_12bit_to_display_8bit(master_12, "normalize")
    disp_12_abs = scale_12bit_to_display_8bit(master_12, "convertScaleAbs")
    cv2.imwrite(str(out_dir / "strip_12bit_display_normalize.png"), disp_12_norm)
    cv2.imwrite(str(out_dir / "strip_12bit_display_convertScaleAbs.png"), disp_12_abs)

    # 8-bit baseline
    img_8 = disp_12_abs.copy()
    cv2.imwrite(str(out_dir / "strip_8bit.png"), img_8)

    # Verify cv2.LUT == floor division for 6, 5, 4 bit
    for b in (6, 5, 4):
        assert verify_lut_matches_division(img_8, b), f"LUT mismatch for {b}-bit!"

    # Extract smooth white tablet region for false-contouring level count
    sw_cx, sw_cy, sw_r = sample_pos["smooth_white"]

    metrics_rows: list[dict[str, Any]] = []
    colour_de_rows: list[dict[str, Any]] = []

    for label, bits, step, levels in BIT_DEPTHS:
        if bits == 12:
            img_for_display = disp_12_abs
            raw_bytes_per_frame = IMG_W * IMG_H * 3 * 2  # uint16 = 2 B/channel
            png_path = raw_12_path
            unique_lvls = int(
                len(np.unique(
                    master_12[sw_cy - sw_r + 10 : sw_cy + sw_r - 10, sw_cx - sw_r + 10 : sw_cx + sw_r - 10, 1]
                ))
            )
            psnr_db = 99.99
            mean_de_strip = 0.0
        else:
            img_for_display = quantize_to_bits_lut(img_8, bits)
            png_path = out_dir / f"strip_{bits}bit.png"
            cv2.imwrite(str(png_path), img_for_display)
            # Theoretical packed raw bytes per frame (bit-packed, no container overhead)
            raw_bytes_per_frame = (IMG_W * IMG_H * 3 * bits) / 8.0
            unique_lvls = count_unique_levels_in_tablet(img_for_display, sample_pos["smooth_white"])
            psnr_db = compute_psnr(img_8, img_for_display)
            mean_de_strip = compute_mean_delta_e_lab(img_8, img_for_display)

        # Measure crack contrast & detection rate on the 30 realistic 8-12 GL cracked tablets
        crack_stats = evaluate_crack_survival(cracked_items, bits, detect_thresh_gl=5.5)

        # Measure ΔE on each tablet colour class (white / yellow / pink patches)
        de_by_col: dict[str, float] = {}
        for cname in ("white", "yellow", "pink"):
            cx, cy, r = sample_pos[f"smooth_{cname}"]
            ref_p = img_8[cy - 30 : cy + 30, cx - 30 : cx + 30]
            tst_p = img_for_display[cy - 30 : cy + 30, cx - 30 : cx + 30]
            de_by_col[cname] = 0.0 if bits == 12 else compute_mean_delta_e_lab(ref_p, tst_p)

        colour_de_rows.append(
            {
                "bit_depth": label,
                "bits": bits,
                "deltaE_white": round(de_by_col["white"], 2),
                "deltaE_yellow": round(de_by_col["yellow"], 2),
                "deltaE_pink": round(de_by_col["pink"], 2),
                "deltaE_strip_mean": round(mean_de_strip, 2),
            }
        )

        # Storage calculations (packed raw AND actual PNG compressed file on disk)
        raw_frame_mb = raw_bytes_per_frame / 1e6
        raw_daily_tb = (raw_frame_mb * STRIPS_PER_DAY) / 1e6
        raw_30d_tb = raw_daily_tb * DAYS_RETAINED

        png_kb = os.path.getsize(png_path) / 1024.0
        png_daily_gb = (png_kb * 1024.0 * STRIPS_PER_DAY) / 1e9
        png_30d_tb = (png_daily_gb * DAYS_RETAINED) / 1000.0

        # JPEG-92 compressed estimate (only defined on 8-bit display; 12-bit uses raw/lossless)
        if bits == 12:
            jpg_kb = 0.0
            jpg_30d_tb = raw_30d_tb  # typically kept lossless raw
        else:
            _, jbuf = cv2.imencode(".jpg", img_for_display, [cv2.IMWRITE_JPEG_QUALITY, 92])
            jpg_kb = len(jbuf) / 1024.0
            jpg_30d_tb = (len(jbuf) * STRIPS_30_DAYS) / 1e12

        metrics_rows.append(
            {
                "bit_depth": label,
                "bits": bits,
                "levels": levels,
                "step_8bit_gl": step if step > 0 else 0.0625,
                "mean_contrast_gl": round(crack_stats["mean_contrast_gl"], 2),
                "min_contrast_gl": round(crack_stats["min_contrast_gl"], 2),
                "max_contrast_gl": round(crack_stats["max_contrast_gl"], 2),
                "vanished_px_pct": round(crack_stats["vanished_px_pct"], 1),
                "detected": f"{crack_stats['detected']}/{crack_stats['total']}",
                "det_rate_pct": round(crack_stats["det_rate_pct"], 1),
                "miss_rate_pct": round(crack_stats["miss_rate_pct"], 1),
                "unique_levels_tablet": unique_lvls,
                "psnr_db": round(psnr_db, 2) if psnr_db < 99 else "Ref",
                "mean_delta_e": round(mean_de_strip, 2),
                "raw_frame_mb": round(raw_frame_mb, 2),
                "raw_daily_tb": round(raw_daily_tb, 2),
                "raw_30d_tb": round(raw_30d_tb, 2),
                "png_file_kb": round(png_kb, 1),
                "png_daily_gb": round(png_daily_gb, 1),
                "png_30d_tb": round(png_30d_tb, 2),
                "jpg92_30d_tb": round(jpg_30d_tb, 2),
            }
        )

    save_csv(res_dir / "quantization_metrics.csv", metrics_rows)
    save_csv(res_dir / "delta_e_colour_shifts.csv", colour_de_rows)

    # Spatial sampling vs intensity quantization trade-off (fixed 2 TB budget, 30 days @ 4/s)
    # 10,368,000 strips in 30 days -> max bytes per strip = 2e12 / 10,368,000 ≈ 192.9 KB/strip!
    tradeoff_rows = [
        {"config": "0.3 MP (640x480) × 8-bit",   "mp": 0.3, "bits": 8,  "packed_MB_frm": round(640*480*3*8/8/1e6, 2),   "raw_30d_TB": round(640*480*3*8/8*STRIPS_30_DAYS/1e12, 2),   "crack_px": 2.13, "crack_survives": "Poor (2.1 px)",    "verdict": "Reject"},
        {"config": "2 MP (1600x1200) × 8-bit",   "mp": 2.0, "bits": 8,  "packed_MB_frm": round(1600*1200*3*8/8/1e6, 2), "raw_30d_TB": round(1600*1200*3*8/8*STRIPS_30_DAYS/1e12, 2), "crack_px": 5.33, "crack_survives": "Best (5.3 px, 8b)","verdict": "SELECT (+JPG/PNG)"},
        {"config": "2 MP (1600x1200) × 5-bit",   "mp": 2.0, "bits": 5,  "packed_MB_frm": round(1600*1200*3*5/8/1e6, 2), "raw_30d_TB": round(1600*1200*3*5/8*STRIPS_30_DAYS/1e12, 2), "crack_px": 5.33, "crack_survives": "Lost (step=8 GL)", "verdict": "Reject (audit fail)"},
        {"config": "6 MP (3000x2000) × 4-bit",   "mp": 6.0, "bits": 4,  "packed_MB_frm": round(3000*2000*3*4/8/1e6, 2), "raw_30d_TB": round(3000*2000*3*4/8*STRIPS_30_DAYS/1e12, 2), "crack_px": 10.0, "crack_survives": "Vanished (step=16)","verdict": "Reject"},
        {"config": "2 MP (1600x1200) × 12-bit",  "mp": 2.0, "bits": 12, "packed_MB_frm": round(1600*1200*3*12/8/1e6, 2),"raw_30d_TB": round(1600*1200*3*12/8*STRIPS_30_DAYS/1e12, 2),"crack_px": 5.33, "crack_survives": "Excellent (HDR)",  "verdict": "Capture/Defect ROI"},
    ]
    save_csv(res_dir / "spatial_vs_quantization_tradeoff.csv", tradeoff_rows)

    # Save console output report (UTF-8)
    lines = [
        "=" * 92,
        "TASK 7: QUANTIZATION - COMPARE INTENSITY RESOLUTIONS (SAFECURE PHARMA)",
        "=" * 92,
        f"Image size : {IMG_W} x {IMG_H} (2 MP)  |  Throughput: {STRIPS_PER_SEC} strips/s ({STRIPS_PER_DAY:,}/day)",
        f"Cracks     : 30 cracked white tablets (8-12 GL darker)  |  Retention: {DAYS_RETAINED} days (2 TB budget)",
        f"LUT check  : cv2.LUT verified identical to (img // step) * step for 6, 5, and 4 bit.",
        "",
        "1. CRACK CONTRAST, DETECTION RATE, FALSE CONTOURING, DELTA-E & STORAGE",
        "-" * 92,
        f"{'BitDepth':<12} {'Step':>6} {'MeanGL':>8} {'Vanish%':>8} {'Det%':>7} {'UniqG':>6} {'PSNR':>6} {'dE':>5} {'PNG30d':>8} {'Raw30d':>8}",
        "-" * 92,
    ]
    for r in metrics_rows:
        psnr_s = f"{r['psnr_db']:.1f}" if isinstance(r["psnr_db"], float) else str(r["psnr_db"])
        lines.append(
            f"{r['bit_depth']:<12} {str(r['step_8bit_gl']):>6} {r['mean_contrast_gl']:>6.2f}GL "
            f"{r['vanished_px_pct']:>7.1f}% {r['det_rate_pct']:>6.1f}% {r['unique_levels_tablet']:>6d} {psnr_s:>6} "
            f"{r['mean_delta_e']:>5.2f} {r['png_30d_tb']:>6.2f}T {r['raw_30d_tb']:>6.2f}T"
        )
    lines.extend(
        [
            "",
            "2. CIE L*a*b* COLOUR DIFFERENCE (DELTA-E) BY TABLET COLOUR",
            "-" * 92,
            f"{'BitDepth':<14} {'White dE':>12} {'Yellow dE':>12} {'Pink dE':>12} {'Strip Mean dE':>15}",
            "-" * 92,
        ]
    )
    for d in colour_de_rows:
        lines.append(
            f"{d['bit_depth']:<14} {d['deltaE_white']:>12.2f} {d['deltaE_yellow']:>12.2f} "
            f"{d['deltaE_pink']:>12.2f} {d['deltaE_strip_mean']:>15.2f}"
        )
    lines.extend(
        [
            "",
            "3. SPATIAL SAMPLING vs INTENSITY QUANTIZATION (2 TB BUDGET, 30 DAYS)",
            "-" * 92,
            f"{'Configuration':<28} {'MB/frm':>8} {'Raw 30d':>10} {'px/0.4mm':>10} {'Verdict':<20}",
            "-" * 92,
        ]
    )
    for t in tradeoff_rows:
        lines.append(
            f"{t['config']:<28} {t['packed_MB_frm']:>7.2f} {t['raw_30d_TB']:>8.2f}T "
            f"{t['crack_px']:>9.2f} {t['verdict']:<20}"
        )
    r5 = next(r for r in metrics_rows if r["bits"] == 5)
    r8 = next(r for r in metrics_rows if r["bits"] == 8)
    lines.extend(
        [
            "",
            "4. AUDIT ASSESSMENT & RECOMMENDATION",
            "-" * 92,
            f"5-bit audit suitability: NOT SUITABLE — step=8 GL matches 8-12 GL crack contrast!",
            f"  (vanished crack px = {r5['vanished_px_pct']:.1f}%, ΔE={r5['mean_delta_e']:.2f}, only {r5['unique_levels_tablet']} Green levels -> false contours,",
            f"   and lossless PNG still needs {r5['png_30d_tb']:.2f} TB / 30 days > 2 TB budget!).",
            f"SELECTED: A. 8-bit (uint8) for routine storage/display (det rate {r8['det_rate_pct']:.1f}%, ΔE={r8['mean_delta_e']:.2f})",
            "  paired with optional B. 12-bit raw (uint16) capture for HDR glare headroom & master archival.",
            "Image bit depth (sensor dynamic range: 8/12-bit) != Model precision (INT8 neural weights/acts).",
            "",
            f"Saved quantized images & CSVs to: {out_dir} and {res_dir}",
        ]
    )

    report = "\n".join(lines) + "\n"
    (res_dir / "console_output.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parent)
