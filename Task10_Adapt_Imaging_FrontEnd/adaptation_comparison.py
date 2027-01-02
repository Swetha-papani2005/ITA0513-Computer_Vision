"""
adaptation_comparison.py
------------------------
Task 10: Re-apply and Adapt the Imaging Front-End [8 Marks]

Compares retaining/adapting the Task 9 Balanced front-end (2 MP global-shutter
GigE, 0.1 ms LED dome strobe, calibrated 16 mm lens, 8-bit lossless, 3-level CV)
against the NEW customer requirements:
  - Smallest defect : 0.1 mm  (was 0.4 mm  -> 4x finer!)
  - Belt speed      : 0.8 m/s (was 0.4 m/s -> 2x faster!)
  - Ambient light   : Variable daylight / mixed ambient (needs enclosed hood)
  - Imaging mode    : Reflected + back-lit transmission (for internal/hidden defects)
  - Decision time   : <= 300 ms (halved from 600 ms at 2x speed, assumed)
  - Bit depth       : 10/12-bit for subtle internal/low-contrast defects

Strategies evaluated on the same synthetic master strip (4096 x 3072 px, ~0.0293 mm/px):
  A. Retain + ROI processing   : Keep Task 9 2 MP camera & dome, shorten strobe to
                                 0.025 ms, crop ROI (50% height). No hood, reflected only.
  B. Modify sampling & acq.    : 12 MP (4000x3000) global-shutter camera, 0.025 ms strobe,
                                 enclosed hood (blocks daylight), 12-bit mono. Reflected only.
  C. Redesign sensing          : Dual-side imaging inside enclosure:
                                 Reflected 2 MP area-scan + 4096 px back-lit transmission
                                 line-scan (27.3 kHz, encoder-synced, 12-bit), new calibration.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# New customer specifications
FOV_W_MM = 120.0
FOV_H_MM = 90.0
OLD_DEFECT_MM = 0.4
NEW_DEFECT_MM = 0.1
OLD_SPEED_MM_S = 400.0   # 0.4 m/s
NEW_SPEED_MM_S = 800.0   # 0.8 m/s
MIN_FPS_NEW = NEW_SPEED_MM_S / FOV_H_MM  # 8.89 fps
DECISION_LIMIT_MS = 300.0
GIGE_USABLE_MB_S = 110.0  # ~1 Gbps practical ceiling
DAYS_30_S = 30 * 24 * 3600

# Master test panel simulating a strip FOV section at ~0.0293 mm/px (4096 wide)
# For fast execution while keeping exact physical pixel scale for 0.1 mm defects,
# we simulate a representative 60 x 30 mm high-detail inspection band at 2048 x 1024 px
# (exact same 0.0293 mm/px -> 3.41 px per 0.1 mm defect!).
BAND_W_MM, BAND_H_MM = 60.0, 30.0
MASTER_W, MASTER_H = 2048, 1024          # 0.0293 mm/px -> matches 4096 px across 120 mm!
PX_PER_MM_MASTER = MASTER_W / BAND_W_MM  # 34.13 px/mm -> 0.1 mm = 3.41 px


# ---------------------------------------------------------------------------
# Calculations: Sampling, Blur, Frame/Line Rate, Data Rate & 30-Day Storage
# ---------------------------------------------------------------------------

def build_calculation_tables() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    constraints = [
        {"parameter": "Smallest defect (mm)",       "task9_old": "0.4 mm",        "task10_new": "0.1 mm",          "change": "4x finer (INVALID)"},
        {"parameter": "Belt speed (m/s)",           "task9_old": "0.4 m/s",       "task10_new": "0.8 m/s",         "change": "2x faster (INVALID)"},
        {"parameter": "Min. frame rate (90mm FOV)", "task9_old": "4.44 fps",      "task10_new": "8.89 fps",        "change": "2x higher (MODIFY)"},
        {"parameter": "Decision time limit",        "task9_old": "600 ms",        "task10_new": "300 ms (assumed)","change": "2x tighter (MODIFY)"},
        {"parameter": "Ambient illumination",       "task9_old": "500-800 lux FL","task10_new": "Variable daylight","change": "Needs hood (INVALID)"},
        {"parameter": "Imaging mode",               "task9_old": "Reflected only","task10_new": "Reflected + trans.","change": "Dual-side (REDESIGN)"},
        {"parameter": "Bit depth",                  "task9_old": "8-bit",         "task10_new": "10/12-bit",       "change": "Higher DR (MODIFY)"},
    ]

    # Motion blur at 0.8 m/s (800 mm/s) for different exposures
    blur_rows = []
    for exp_ms in [0.100, 0.050, 0.025, 0.015]:
        blur_mm = NEW_SPEED_MM_S * (exp_ms / 1000.0)
        ratio = blur_mm / NEW_DEFECT_MM
        status = "PASS (<=0.25x)" if ratio <= 0.25 else ("Marginal" if ratio <= 0.5 else "FAIL (smears)")
        blur_rows.append({
            "exposure_ms": exp_ms,
            "exposure_us": int(round(exp_ms * 1000)),
            "blur_at_0p4_m_s_mm": round(OLD_SPEED_MM_S * (exp_ms / 1000.0), 4),
            "blur_at_0p8_m_s_mm": round(blur_mm, 4),
            "vs_0p1mm_defect": f"{ratio:.2f}x",
            "status_0p1mm": status,
        })
    return constraints, blur_rows


# ---------------------------------------------------------------------------
# Dual-Mode Master Test Panel (Reflected + Back-Lit Transmission)
# ---------------------------------------------------------------------------

def build_dual_mode_master() -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Create matched 2048x1024 (0.0293 mm/px) REFLECTED and TRANSMISSION images of
    a translucent blister-pack inspection band containing:
      - 16 surface 0.1 mm defects (dark foil chips/scratches -> visible reflected)
      - 16 transmission-only 0.1 mm defects (internal bubbles/micro-pinholes behind
        bright reflective PVC/coating -> INVISIBLE in reflected, CRISP in transmission!)
    """
    rng = np.random.default_rng(1010)
    # Reflected view: bright aluminium/PVC surface (~195 GL) with gentle reflection texture
    refl = np.full((MASTER_H, MASTER_W), 196.0, dtype=np.float32)
    refl += rng.normal(0, 3.0, size=(MASTER_H, MASTER_W)).astype(np.float32)

    # Transmission view: bright uniform backlight through clear/translucent layer (~212 GL)
    trans = np.full((MASTER_H, MASTER_W), 212.0, dtype=np.float32)
    trans += rng.normal(0, 2.5, size=(MASTER_H, MASTER_W)).astype(np.float32)

    # Faint translucent tablet/pocket boundary rings (subtle in both views)
    for cx in [340, 790, 1240, 1690]:
        for cy in [290, 730]:
            cv2.circle(refl, (cx, cy), 145, 178.0, 4)
            cv2.circle(trans, (cx, cy), 145, 194.0, 4)

    # Defect diameter = 0.1 mm = 3.4 px (radius ~ 2 px = 4 px disk in 2048 master)
    r_def = 2

    surface_pts: list[tuple[int, int]] = []
    trans_pts: list[tuple[int, int]] = []

    # 16 surface 0.1 mm defects (left/upper grid inside pockets)
    s_xs = np.linspace(220, 1820, 8)
    s_ys = [240, 680]
    for y_b in s_ys:
        for x_b in s_xs:
            cx = int(round(x_b + rng.integers(-14, 15)))
            cy = int(round(y_b + rng.integers(-14, 15)))
            # Visible dark surface speck in reflected light (contrast ~ 95 GL)
            cv2.circle(refl, (cx, cy), r_def, 98.0, -1)
            # Minor dip in transmission too (opaque speck)
            cv2.circle(trans, (cx, cy), r_def, 122.0, -1)
            surface_pts.append((cx, cy))

    # 16 transmission-only 0.1 mm defects (internal pin-holes / voids hidden by surface glare!)
    t_xs = np.linspace(220, 1820, 8)
    t_ys = [360, 800]
    for y_b in t_ys:
        for x_b in t_xs:
            cx = int(round(x_b + rng.integers(-14, 15)))
            cy = int(round(y_b + rng.integers(-14, 15)))
            # Almost zero contrast on reflected top view (~4 GL buried in noise/glare!)
            cv2.circle(refl, (cx, cy), r_def, 192.0, -1)
            # Strong dark attenuation in back-lit transmission (contrast ~ 125 GL!)
            cv2.circle(trans, (cx, cy), r_def, 85.0, -1)
            trans_pts.append((cx, cy))

    refl_u8 = np.clip(refl, 0, 255).astype(np.uint8)
    trans_u8 = np.clip(trans, 0, 255).astype(np.uint8)
    return refl_u8, trans_u8, surface_pts, trans_pts


def apply_motion_blur_mm(img: np.ndarray, blur_mm: float) -> np.ndarray:
    """Apply horizontal motion blur in master pixel scale."""
    blur_px = blur_mm * PX_PER_MM_MASTER
    if blur_px <= 0.25:
        return img.copy()
    k = max(2, int(round(blur_px)))
    kernel = np.ones((1, k), dtype=np.float32) / k
    return cv2.filter2D(img.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REPLICATE).clip(0, 255).astype(np.uint8)


def add_daylight_leak(img: np.ndarray, strength: float) -> np.ndarray:
    """Simulate external daylight window drift leaking across unenclosed strip."""
    if strength <= 0.0:
        return img.copy()
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    beam = np.exp(-0.5 * (((xx - w * 0.42) / (w * 0.20)) ** 2 + ((yy - h * 0.50) / (h * 0.35)) ** 2))
    out = img.astype(np.float32) + beam * strength
    return np.clip(out, 0, 255).astype(np.uint8)


def detect_defects(
    gray: np.ndarray,
    master_pts: list[tuple[int, int]],
    drop_thresh: float = 60.0,
) -> tuple[int, int, float]:
    """Count how many known 0.1 mm defects are detected in `gray` and return min contrast drop."""
    h, w = gray.shape
    sx, sy = w / MASTER_W, h / MASTER_H
    half_win = max(6, int(round(12 * sx)))
    found = 0
    drops = []
    for mx, my in master_pts:
        cx, cy = int(round(mx * sx)), int(round(my * sy))
        roi = gray[max(0, cy - half_win) : min(h, cy + half_win + 1), max(0, cx - half_win) : min(w, cx + half_win + 1)].astype(np.float32)
        bg = float(np.median(roi))
        peak_drop = bg - float(np.min(roi))
        drops.append(peak_drop)
        if peak_drop >= drop_thresh:
            found += 1
    return found, len(master_pts), (float(np.min(drops)) if drops else 0.0)


def count_daylight_false_positives(gray: np.ndarray) -> int:
    """Count clipped daylight-saturated pixels (> 250 GL) causing glare blindness."""
    return int(np.sum(gray > 250))


def bench_cpu_ms(w: int, h: int, channels: int = 1, runs: int = 15) -> float:
    """Measure real OpenCV CPU inspection latency (blur + threshold + morphology + contours)."""
    img = np.full((h, w), 195, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for _ in range(2):
        b = cv2.GaussianBlur(img, (3, 3), 0.8)
        _, t = cv2.threshold(b, 145, 255, cv2.THRESH_BINARY_INV)
        m = cv2.morphologyEx(t, cv2.MORPH_OPEN, kernel)
        _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t0 = time.perf_counter()
    for _ in range(runs):
        b = cv2.GaussianBlur(img, (3, 3), 0.8)
        _, t = cv2.threshold(b, 145, 255, cv2.THRESH_BINARY_INV)
        m = cv2.morphologyEx(t, cv2.MORPH_OPEN, kernel)
        _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return (((time.perf_counter() - t0) * 1000.0) / runs) * (1.0 if channels == 1 else 1.25)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all(project_dir: Path) -> None:
    out_dir = project_dir / "outputs"
    res_dir = project_dir / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calculation tables
    constraints, blur_rows = build_calculation_tables()
    save_csv(res_dir / "constraints_comparison.csv", constraints)
    save_csv(res_dir / "blur_calculations_0p8ms.csv", blur_rows)

    # 2. Build dual-mode master band (2048 x 1024 = 0.0293 mm/px)
    refl_master, trans_master, surf_pts, trans_pts = build_dual_mode_master()

    # Strategy 0 baseline: Task 9 UNCHANGED (2 MP, 0.1 ms old strobe = 0.08 mm blur, daylight leak, reflected)
    t9_raw = add_daylight_leak(apply_motion_blur_mm(refl_master, 0.080), strength=78.0)
    t9_img = cv2.resize(t9_raw, (800, 400), interpolation=cv2.INTER_AREA)  # 0.075 mm/px (1.33 px/0.1mm)
    t9_sf, t9_st, t9_smin = detect_defects(t9_img, surf_pts, drop_thresh=60.0)
    t9_tf, t9_tt, _ = detect_defects(t9_img, trans_pts, drop_thresh=60.0)

    # Strategy A: Retain Task 9 (2 MP, shorten strobe to 0.025 ms -> 0.020 mm blur, ROI crop, NO hood)
    a_raw = add_daylight_leak(apply_motion_blur_mm(refl_master, 0.020), strength=78.0)
    a_img = cv2.resize(a_raw, (800, 400), interpolation=cv2.INTER_AREA)
    a_sf, a_st, a_smin = detect_defects(a_img, surf_pts, drop_thresh=60.0)
    a_tf, a_tt, _ = detect_defects(a_img, trans_pts, drop_thresh=60.0)
    a_fp = count_daylight_false_positives(a_img)

    # Strategy B: Modify (12 MP, 4000x3000 -> 0.030 mm/px, 0.025 ms strobe, enclosed hood, 12-bit mono)
    b_raw = apply_motion_blur_mm(refl_master, 0.020)  # hood blocks daylight!
    b_img = cv2.resize(b_raw, (2000, 1000), interpolation=cv2.INTER_AREA)  # 0.030 mm/px (3.33 px/0.1mm)
    b_sf, b_st, b_smin = detect_defects(b_img, surf_pts, drop_thresh=60.0)
    b_tf, b_tt, _ = detect_defects(b_img, trans_pts, drop_thresh=60.0)
    b_fp = count_daylight_false_positives(b_img)

    # Strategy C: Redesign (Dual-side inside hood: 2 MP reflected + 4096 px back-lit transmission line-scan!)
    c_refl = cv2.resize(apply_motion_blur_mm(refl_master, 0.020), (800, 400), interpolation=cv2.INTER_AREA)
    c_trans = apply_motion_blur_mm(trans_master, 0.020)  # 2048 x 1024 exact 4k-line-scan pitch (0.0293 mm/px!)
    # Combined dual-side detection (defect caught if seen in reflected OR transmission!)
    c_sf_r, _, _ = detect_defects(c_refl, surf_pts, drop_thresh=60.0)
    c_sf_t, c_st, c_smin = detect_defects(c_trans, surf_pts, drop_thresh=60.0)
    c_tf_t, c_tt, _ = detect_defects(c_trans, trans_pts, drop_thresh=60.0)
    c_sf = max(c_sf_r, c_sf_t)
    c_tf = c_tf_t
    c_fp = count_daylight_false_positives(c_trans)

    # Save visual comparison outputs
    cv2.imwrite(str(out_dir / "t9_unchanged_refl.png"), t9_img)
    cv2.imwrite(str(out_dir / "strat_a_retain_roi_refl.png"), a_img)
    cv2.imwrite(str(out_dir / "strat_b_12mp_hood_refl.png"), b_img)
    cv2.imwrite(str(out_dir / "strat_c_dual_trans.png"), c_trans)
    cv2.imwrite(str(out_dir / "strat_c_dual_refl.png"), c_refl)

    # Real CPU processing time benchmarks on full FOV resolutions
    t_a_cpu = bench_cpu_ms(1600, 600)          # 2 MP cropped to 50% height ROI
    t_b_cpu = bench_cpu_ms(4000, 3000)         # 12 MP full frame mono
    t_c_cpu = bench_cpu_ms(1600, 1200) + bench_cpu_ms(4096, 1536)  # 2 MP refl + 4k line-scan strip

    # Estimated data rates (MB/s) at 8.89 fps (0.8 m/s across 90 mm FOV) & 30-day compressed TB
    # Note: 12-bit packed = 1.5 bytes/pixel
    a_rate = (1600 * 600 * 1.0 * MIN_FPS_NEW) / 1e6                # 8-bit ROI mono
    b_rate = (4000 * 3000 * 1.5 * MIN_FPS_NEW) / 1e6               # 12-bit packed 12 MP mono
    c_line_hz = NEW_SPEED_MM_S / (FOV_W_MM / 4096.0)               # 27,307 lines/s!
    c_rate_8 = (1600 * 1200 * 1.0 * MIN_FPS_NEW + 4096 * 1.0 * c_line_hz) / 1e6   # 8-bit dual
    c_rate_12 = (1600 * 1200 * 1.0 * MIN_FPS_NEW + 4096 * 1.5 * c_line_hz) / 1e6  # 12-bit trans

    # Total decision latency estimates (CPU + transfer over 1GigE/5GigE + overhead)
    a_lat = t_a_cpu + 15.0 + 30.0
    b_lat = t_b_cpu + 42.0 + 35.0   # assumes 5GigE/USB3 (would exceed 1GigE!)
    c_lat = t_c_cpu + 48.0 + 40.0   # dual trigger + encoder-synced line-scan

    strategy_rows = [
        {
            "strategy": "Task 9 Unchanged (baseline)",
            "decision": "BASELINE",
            "mm_per_px": 0.0750,
            "px_per_0p1mm": 1.33,
            "blur_mm": 0.080,
            "surface_det_pct": round((t9_sf / t9_st) * 100.0, 1),
            "min_surf_drop_gl": round(t9_smin, 1),
            "trans_det_pct": round((t9_tf / t9_tt) * 100.0, 1),
            "combined_det_pct": round(((t9_sf + t9_tf) / (t9_st + t9_tt)) * 100.0, 1),
            "daylight_clip_px": count_daylight_false_positives(t9_img),
            "data_rate_MB_s": round((1600 * 1200 * 3 * MIN_FPS_NEW) / 1e6, 1),
            "cpu_proc_ms": round(bench_cpu_ms(1600, 1200, 3), 1),
            "est_latency_ms": round(bench_cpu_ms(1600, 1200, 3) + 52.0, 1),
            "est_cost_inr": 142000,
        },
        {
            "strategy": "A. Retain + ROI (0.025 ms)",
            "decision": "RETAIN",
            "mm_per_px": 0.0750,
            "px_per_0p1mm": 1.33,
            "blur_mm": 0.020,
            "surface_det_pct": round((a_sf / a_st) * 100.0, 1),
            "min_surf_drop_gl": round(a_smin, 1),
            "trans_det_pct": round((a_tf / a_tt) * 100.0, 1),
            "combined_det_pct": round(((a_sf + a_tf) / (a_st + a_tt)) * 100.0, 1),
            "daylight_clip_px": a_fp,
            "data_rate_MB_s": round(a_rate, 1),
            "cpu_proc_ms": round(t_a_cpu, 1),
            "est_latency_ms": round(a_lat, 1),
            "est_cost_inr": 142000,
        },
        {
            "strategy": "B. Modify (12 MP + Hood + 12b)",
            "decision": "MODIFY",
            "mm_per_px": 0.0300,
            "px_per_0p1mm": 3.33,
            "blur_mm": 0.020,
            "surface_det_pct": round((b_sf / b_st) * 100.0, 1),
            "min_surf_drop_gl": round(b_smin, 1),
            "trans_det_pct": round((b_tf / b_tt) * 100.0, 1),
            "combined_det_pct": round(((b_sf + b_tf) / (b_st + b_tt)) * 100.0, 1),
            "daylight_clip_px": b_fp,
            "data_rate_MB_s": round(b_rate, 1),
            "cpu_proc_ms": round(t_b_cpu, 1),
            "est_latency_ms": round(b_lat, 1),
            "est_cost_inr": 285000,
        },
        {
            "strategy": "C. Redesign (Dual + 4k Line-Scan)",
            "decision": "REDESIGN",
            "mm_per_px": 0.0293,
            "px_per_0p1mm": 3.41,
            "blur_mm": 0.020,
            "surface_det_pct": round((c_sf / c_st) * 100.0, 1),
            "min_surf_drop_gl": round(c_smin, 1),
            "trans_det_pct": round((c_tf / c_tt) * 100.0, 1),
            "combined_det_pct": round(((c_sf + c_tf) / (c_st + c_tt)) * 100.0, 1),
            "daylight_clip_px": c_fp,
            "data_rate_MB_s": round(c_rate_12, 1),
            "cpu_proc_ms": round(t_c_cpu, 1),
            "est_latency_ms": round(c_lat, 1),
            "est_cost_inr": 540000,
        },
    ]
    save_csv(res_dir / "strategy_metrics.csv", strategy_rows)

    # Console output report (UTF-8)
    lines = [
        "=" * 94,
        "TASK 10: RE-APPLY AND ADAPT THE IMAGING FRONT-END (0.1 mm, 0.8 m/s, DUAL-MODE)",
        "=" * 94,
        f"New targets: Defect = {NEW_DEFECT_MM:.1f} mm  |  Speed = 0.8 m/s ({MIN_FPS_NEW:.2f} fps min)  |  Decision <= {DECISION_LIMIT_MS:.0f} ms",
        f"Line-scan C: 4096 px across 120 mm = 0.0293 mm/px (3.41 px/defect) -> {c_line_hz:,.0f} lines/s!",
        "",
        "1. MOTION BLUR AT 0.8 m/s (vs OLD 0.4 m/s)",
        "-" * 94,
        f"{'Exposure':>10} {'Blur @0.4m/s':>14} {'Blur @0.8m/s':>14} {'vs 0.1mm':>10} {'Status':<18}",
        "-" * 94,
    ]
    for br in blur_rows:
        lines.append(
            f"{br['exposure_us']:>7d} us {br['blur_at_0p4_m_s_mm']:>11.4f} mm {br['blur_at_0p8_m_s_mm']:>11.4f} mm "
            f"{br['vs_0p1mm_defect']:>10} {br['status_0p1mm']:<18}"
        )
    lines.extend(
        [
            "",
            "2. STRATEGY COMPARISON (16 SURFACE + 16 TRANSMISSION-ONLY 0.1 mm DEFECTS)",
            "-" * 94,
            f"{'Strategy':<34} {'px/0.1':>6} {'Surf%':>6} {'Trans%':>7} {'Comb%':>6} {'MB/s':>7} {'Lat(ms)':>8} {'Cost(Rs)':>9}",
            "-" * 94,
        ]
    )
    for s in strategy_rows:
        lines.append(
            f"{s['strategy']:<34} {s['px_per_0p1mm']:>6.2f} {s['surface_det_pct']:>5.1f}% "
            f"{s['trans_det_pct']:>6.1f}% {s['combined_det_pct']:>5.1f}% {s['data_rate_MB_s']:>7.1f} "
            f"{s['est_latency_ms']:>7.1f} {s['est_cost_inr']:>9,d}"
        )
    lines.extend(
        [
            "",
            "3. DECISION: REDESIGN (STRATEGY C — DUAL-SIDE SENSING INSIDE ENCLOSURE)",
            "-" * 94,
            "  - Strategy A (RETAIN) FAILS: 1.33 px < 2 px Nyquist, daylight clip, 0% transmission.",
            "  - Strategy B (MODIFY) catches surface 0.1 mm (3.33 px) but MISSES transmission-only defects!",
            "  - Strategy C (REDESIGN) catches BOTH surface & transmission-only 0.1 mm defects inside hood,",
            f"    at {c_line_hz:,.0f} lines/s, ~{c_rate_12:.1f} MB/s (12-bit trans + 8-bit refl -> needs 5GigE/10GigE!).",
            "  - NOT suitable if product switches to 100% opaque foil/carton backing (blocks backlight!).",
            "",
            f"Saved CSVs & simulated captures to: {res_dir} and {out_dir}",
        ]
    )
    report = "\n".join(lines) + "\n"
    (res_dir / "console_output.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parent)
