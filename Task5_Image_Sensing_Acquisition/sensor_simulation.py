"""
sensor_simulation.py
--------------------
Task 5 (Task 4 PDF - Digital Image Fundamentals II):
Image Sensing and Acquisition - Compare Sensor Arrangements

Scenario: SafeCure Pharma Tablet Blister-Pack Inspection Line
  - Conveyor speed   : v = 0.4 m/s (400 mm/s)
  - Field of view    : 120 mm across belt x 90 mm along belt
  - Product          : 90 x 60 mm blister strip, 10 round 8 mm tablets
                       (white / yellow / pink) on shiny aluminium foil
  - Throughput       : Up to 4 strips/s (decision <= 0.6 s)
  - Smallest defect  : 0.4 mm chip or foil pin-hole
  - Low-contrast flaw: Cracked tablet contrast 8-12 grey levels (8-bit)
  - Ambient lighting : Overhead fluorescent on 50 Hz mains (100 Hz flicker)
  - Position tol.    : +-1 mm

Sampling assumption (explicitly stated & justified):
  - Pixel pitch p = 0.10 mm/pixel (4 px across a 0.4 mm defect, comfortably
    above the 2 px Nyquist limit of 0.20 mm/px).
  - Full FOV resolution = 1200 x 900 px (1.08 MP).

Three acquisition arrangements simulated & compared:
  A. Area-scan rolling-shutter CMOS (continuous lighting + 100 Hz flicker,
     sequential row readout T_read = 16.7 ms, exposures 0.1 / 1.0 / 4.0 ms)
  B. Area-scan global-shutter CMOS with short LED strobe (0.1 ms flash
     triggered by belt encoder; freezes motion, removes skew & flicker)
  C. Line-scan camera (single sensor row acquiring line-by-line at 4,000 Hz;
     tested both encoder-synchronised and unsynchronised at +-10% belt speed)

Note on orientation for visual clarity:
  In the simulated frame, belt travel is along the horizontal axis (+X)
  and sensor rows are read top-to-bottom (+Y) so rolling-shutter skew
  appears as the classic diagonal tilt of vertical edges (x(row) = v * t_row),
  and unsynchronised line-scan speed errors visibly stretch/compress the
  strip horizontally.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# SafeCure Pharma Operating Parameters & Sampling Assumptions
# ---------------------------------------------------------------------------
BELT_SPEED_MM_S = 400.0       # 0.4 m/s
FOV_W_MM = 120.0              # horizontal axis (belt motion direction in visual frame)
FOV_H_MM = 90.0               # vertical axis (across belt)
STRIP_W_MM = 90.0             # blister strip length
STRIP_H_MM = 60.0             # blister strip width
TABLET_DIAM_MM = 8.0          # round tablet diameter
DEFECT_MM = 0.4               # smallest chip / pin-hole defect
FLICKER_FREQ_HZ = 100.0       # 50 Hz mains -> 100 Hz fluorescent flicker (10 ms period)
MAX_STRIPS_PER_SEC = 4.0

PIXEL_PITCH_MM = 0.10         # 4 pixels per 0.4 mm defect (above 2 px Nyquist)
PX_PER_MM = 1.0 / PIXEL_PITCH_MM  # 10 px/mm
IMG_W = int(round(FOV_W_MM * PX_PER_MM))  # 1200 px
IMG_H = int(round(FOV_H_MM * PX_PER_MM))  # 900 px

EXPOSURES_MS = [0.1, 1.0, 4.0]
ROLLING_READOUT_MS = 16.67    # Typical ~60 fps rolling-shutter frame readout time

# Fixed defect coordinates in ground-truth canvas (for exact quantitative probing)
# Values computed relative to strip center (IMG_W/2, IMG_H/2)
PINHOLE_POS = (int(IMG_W // 2 - 220), int(IMG_H // 2 - 235))  # bright silver foil region
CHIP_TAB_CENTER = (int(IMG_W // 2 - 180), int(IMG_H // 2 - 130))  # top-row white tablet
CRACK_TAB_CENTER = (int(IMG_W // 2 + 180), int(IMG_H // 2 - 130))  # top-row white tablet


# ---------------------------------------------------------------------------
# High-Resolution Ground-Truth Blister-Strip Scene Generator
# ---------------------------------------------------------------------------

def build_ground_truth_scene() -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """
    Create a crisp 1200x900 (0.10 mm/px) synthetic SafeCure Pharma blister
    strip image with:
      - 10 round 8 mm tablets (white, yellow, pink)
      - 0.4 mm dark foil pin-hole (4 x 4 px)
      - 0.4 mm edge chip on a white tablet (4 x 4 px)
      - 10-grey-level low-contrast crack on another white tablet
    """
    rng = np.random.default_rng(2026)

    # Dark matte conveyor belt background
    canvas = np.full((IMG_H, IMG_W, 3), 38.0, dtype=np.float32)
    canvas += rng.normal(0, 1.2, size=(IMG_H, IMG_W, 1)).astype(np.float32)

    # Subtle conveyor belt horizontal tracking lines
    for y in range(20, IMG_H, 45):
        cv2.line(canvas, (0, y), (IMG_W, y), (46, 46, 48), 1)

    # Blister strip rectangle (90 x 60 mm = 900 x 600 px) centered in FOV
    sw, sh = int(STRIP_W_MM * PX_PER_MM), int(STRIP_H_MM * PX_PER_MM)
    sx0, sy0 = (IMG_W - sw) // 2, (IMG_H - sh) // 2
    sx1, sy1 = sx0 + sw, sy0 + sh

    # Brushed metallic silver foil surface (bright ~192 GL so dark 0.4 mm pin-hole stands out)
    foil = np.full((sh, sw, 3), 192.0, dtype=np.float32)
    foil[:, :, 0] += 4.0  # slight cool silver tint
    foil += rng.normal(0, 1.8, size=(sh, 1, 1)).astype(np.float32)
    foil += rng.normal(0, 1.4, size=(sh, sw, 1)).astype(np.float32)
    canvas[sy0:sy1, sx0:sx1] = foil

    # Sharp vertical black fiducial border & heat-seal crimp marks (makes skew obvious!)
    canvas_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    cv2.rectangle(canvas_u8, (sx0, sy0), (sx1, sy1), (72, 74, 78), 4)
    cv2.rectangle(canvas_u8, (sx0 + 10, sy0 + 10), (sx1 - 10, sy1 - 10), (140, 142, 146), 2)
    # Crisp vertical reference stripes along left & right edges
    cv2.line(canvas_u8, (sx0 + 28, sy0 + 18), (sx0 + 28, sy1 - 18), (45, 48, 52), 3)
    cv2.line(canvas_u8, (sx1 - 28, sy0 + 18), (sx1 - 28, sy1 - 18), (45, 48, 52), 3)

    # 2 x 5 tablet layout (round, 8 mm = 80 px diameter, radius = 40 px)
    r_tab = int(round((TABLET_DIAM_MM / 2.0) * PX_PER_MM))  # 40 px
    col_offsets = [-360, -180, 0, 180, 360]
    row_offsets = [-130, 130]
    colours = [
        ("pink",   (156, 134, 218)),
        ("white",  (228, 228, 226)),
        ("yellow", (88,  204, 228)),
        ("white",  (228, 228, 226)),
        ("pink",   (156, 134, 218)),
        ("yellow", (88,  204, 228)),
        ("white",  (228, 228, 226)),
        ("pink",   (156, 134, 218)),
        ("white",  (228, 228, 226)),
        ("yellow", (88,  204, 228)),
    ]

    idx = 0
    for dy in row_offsets:
        for dx in col_offsets:
            cx, cy = IMG_W // 2 + dx, IMG_H // 2 + dy
            cname, bgr = colours[idx]
            # Pocket rim
            cv2.circle(canvas_u8, (cx, cy), r_tab + 14, (118, 120, 124), 4, cv2.LINE_AA)
            cv2.circle(canvas_u8, (cx, cy), r_tab + 4, (86, 88, 92), 3, cv2.LINE_AA)
            # Tablet face
            cv2.circle(canvas_u8, (cx, cy), r_tab, bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas_u8, (cx, cy), r_tab, tuple(max(0, c - 45) for c in bgr), 2, cv2.LINE_AA)
            # Faint score line
            cv2.line(canvas_u8, (cx - 26, cy), (cx + 26, cy), tuple(max(0, c - 26) for c in bgr), 1, cv2.LINE_AA)
            idx += 1

    # Text label on strip
    cv2.putText(
        canvas_u8,
        "SafeCure Pharma  |  90x60 mm  |  LOT SC-T5",
        (sx0 + 185, sy0 + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (55, 58, 62),
        2,
        cv2.LINE_AA,
    )

    # --- Inject EXACT calibrated defects (0.4 mm = 4 px at 0.10 mm/px) ---
    # 1) 0.4 mm dark foil pin-hole (4 x 4 px square / disk in clean bright foil)
    px_h, py_h = PINHOLE_POS
    canvas_u8[py_h - 2 : py_h + 2, px_h - 2 : px_h + 2] = (24, 24, 26)

    # 2) 0.4 mm edge chip on white tablet (4 px wide dark notch on right edge)
    cx_chip, cy_chip = CHIP_TAB_CENTER
    chip_pos = (cx_chip + r_tab - 3, cy_chip)
    canvas_u8[chip_pos[1] - 2 : chip_pos[1] + 2, chip_pos[0] - 2 : chip_pos[0] + 2] = (62, 64, 68)

    # 3) Low-contrast crack across healthy white tablet (~10 grey levels darker)
    # Placed in the upper half of the tablet face (avoiding the center score line!)
    cx_cr, cy_cr = CRACK_TAB_CENTER
    crack_x = cx_cr
    crack_y_center = cy_cr - 16
    crack_col = tuple(c - 10 for c in (228, 228, 226))
    cv2.line(canvas_u8, (crack_x, crack_y_center - 8), (crack_x, crack_y_center + 8), crack_col, 1)

    defect_locs = {
        "pinhole": PINHOLE_POS,
        "chip": chip_pos,
        "crack": (crack_x, crack_y_center),
        "strip_box": (sx0, sy0, sx1, sy1),
    }
    return canvas_u8, defect_locs


# ---------------------------------------------------------------------------
# Physical Sensor Simulation Functions
# ---------------------------------------------------------------------------

def apply_horizontal_motion_blur(img: np.ndarray, blur_px: float) -> np.ndarray:
    """
    Simulate 1-D box-car motion blur along the belt travel direction (+X)
    during camera exposure time: blur_px = v * t_exp / pixel_pitch.
    Uses sub-pixel fractional averaging for accurate 0.4 px / 4 px / 16 px blur.
    """
    if blur_px <= 0.15:
        return img.copy()

    k_int = int(np.floor(blur_px))
    frac = blur_px - k_int
    if k_int == 0:
        # Sub-pixel blend (e.g., 0.4 px blur for 0.1 ms exposure)
        kernel = np.array([[1.0 - frac, frac]], dtype=np.float32)
    else:
        weights = np.ones(k_int + (1 if frac > 1e-4 else 0), dtype=np.float32)
        if frac > 1e-4:
            weights[-1] = frac
        weights /= weights.sum()
        kernel = weights.reshape(1, -1)

    return cv2.filter2D(img.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REPLICATE).clip(0, 255).astype(np.uint8)


def add_sensor_noise(img: np.ndarray, sigma: float = 1.6, seed: int = 99) -> np.ndarray:
    """Add realistic CMOS read + shot noise (uint8)."""
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, size=img.shape).astype(np.float32)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def simulate_arrangement_a(
    gt_img: np.ndarray,
    exposure_ms: float,
    belt_speed_mm_s: float = BELT_SPEED_MM_S,
    readout_ms: float = ROLLING_READOUT_MS,
    include_flicker: bool = True,
    seed: int = 10,
) -> tuple[np.ndarray, float, float]:
    """
    Arrangement A: Area-scan rolling-shutter CMOS under continuous fluorescent
    lighting (100 Hz flicker, 10 ms period).

    Returns: (simulated_image, motion_blur_mm, full_frame_skew_mm)
    """
    blur_mm = belt_speed_mm_s * (exposure_ms / 1000.0)
    blur_px = blur_mm * PX_PER_MM
    blurred = apply_horizontal_motion_blur(gt_img, blur_px)

    h, w = blurred.shape[:2]
    t_rows_ms = np.linspace(0.0, readout_ms, h, dtype=np.float32)

    # Row-wise horizontal displacement due to sequential rolling readout
    skew_mm_per_row = belt_speed_mm_s * (t_rows_ms / 1000.0)
    skew_px_per_row = skew_mm_per_row * PX_PER_MM
    full_frame_skew_mm = float(skew_mm_per_row[-1])

    # Center the skew shift so strip stays well inside the frame
    center_shift = skew_px_per_row[h // 2]
    map_x = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - (skew_px_per_row - center_shift)[:, None]
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    out = cv2.remap(blurred, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # 100 Hz fluorescent flicker modulation integrated over exposure window
    if include_flicker:
        # Rectified mains flicker: I(t) = 1 + 0.18 * sin(2*pi*100Hz*t)
        # Integrated across [t_row, t_row + exposure] attenuates ripple for long exposures
        phi = 2.0 * np.pi * FLICKER_FREQ_HZ * (t_rows_ms / 1000.0)
        dphi = 2.0 * np.pi * FLICKER_FREQ_HZ * (exposure_ms / 1000.0)
        sinc_factor = np.sin(dphi / 2.0) / (dphi / 2.0) if dphi > 1e-5 else 1.0
        gain_row = 1.0 + 0.18 * sinc_factor * np.sin(phi + dphi / 2.0)
        out *= gain_row[:, None, None]

    return add_sensor_noise(np.clip(out, 0, 255).astype(np.uint8), sigma=1.8, seed=seed), blur_mm, full_frame_skew_mm


def simulate_arrangement_b(
    gt_img: np.ndarray,
    strobe_ms: float = 0.1,
    belt_speed_mm_s: float = BELT_SPEED_MM_S,
    seed: int = 20,
) -> tuple[np.ndarray, float]:
    """
    Arrangement B: Area-scan global-shutter CMOS with encoder-triggered
    short LED strobe (e.g., 0.1 ms). All pixels expose simultaneously ->
    zero skew, negligible blur (0.04 mm), ambient 100 Hz flicker suppressed.
    """
    blur_mm = belt_speed_mm_s * (strobe_ms / 1000.0)
    blur_px = blur_mm * PX_PER_MM
    blurred = apply_horizontal_motion_blur(gt_img, blur_px)
    return add_sensor_noise(blurred, sigma=1.5, seed=seed), blur_mm


def simulate_arrangement_c(
    gt_img: np.ndarray,
    line_exposure_ms: float = 0.1,
    belt_speed_mm_s: float = BELT_SPEED_MM_S,
    encoder_synced: bool = True,
    seed: int = 30,
) -> tuple[np.ndarray, float, float]:
    """
    Arrangement C: Line-scan camera acquiring one column/line at a time at
    nominal 4,000 lines/s (0.10 mm/line at 0.4 m/s).
      - encoder_synced=True  -> exact aspect ratio (scale = 1.000)
      - encoder_synced=False -> constant 4,000 Hz clock, so belt speed error
        stretches/compresses the image along belt travel (scale = v_nom / v_actual).
    """
    blur_mm = belt_speed_mm_s * (line_exposure_ms / 1000.0)
    blur_px = blur_mm * PX_PER_MM
    blurred = apply_horizontal_motion_blur(gt_img, blur_px)

    if encoder_synced:
        scale_x = 1.0
        out = blurred
    else:
        # Constant clock captures fewer columns when belt runs fast (compression)
        # and more columns when belt runs slow (stretching)
        scale_x = BELT_SPEED_MM_S / belt_speed_mm_s
        h, w = blurred.shape[:2]
        new_w = max(10, int(round(w * scale_x)))
        resized = cv2.resize(blurred, (new_w, h), interpolation=cv2.INTER_LINEAR)
        # Place centered on original FOV canvas (dark conveyor belt fill)
        out = np.full_like(blurred, 38)
        if new_w <= w:
            x0 = (w - new_w) // 2
            out[:, x0 : x0 + new_w] = resized
        else:
            cx0 = (new_w - w) // 2
            out = resized[:, cx0 : cx0 + w]

    return add_sensor_noise(out, sigma=1.5, seed=seed), blur_mm, scale_x


# ---------------------------------------------------------------------------
# Quantitative 0.4 mm Defect Detectability Measurement
# ---------------------------------------------------------------------------

def measure_defect_contrast(
    blurred_img: np.ndarray,
    pos: tuple[int, int],
    half_win_x: int = 22,
    half_win_y: int = 6,
    bg_side: str = "both",
) -> dict[str, float]:
    """
    Measure peak dark contrast drop (grey levels), local SNR, and blurred
    FWHM width (mm) along the belt motion axis for a small defect ROI.
    """
    gray = cv2.cvtColor(blurred_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x, y = pos
    roi = gray[y - half_win_y : y + half_win_y + 1, x - half_win_x : x + half_win_x + 1]

    # Reference undisturbed background (left-only for right-edge chip so rim isn't mixed in)
    if bg_side == "left":
        bg_vals = roi[:, :8].ravel()
    else:
        bg_vals = np.concatenate([roi[:, :5].ravel(), roi[:, -5:].ravel()])
    bg_mean = float(np.median(bg_vals))
    bg_std = max(1.0, float(np.std(bg_vals)))

    # 1-D horizontal profile through the defect center row (search narrow band around x)
    prof = roi[half_win_y, :]
    if bg_side == "left":
        drop_prof = bg_mean - prof[10 : half_win_x + 12]
    else:
        drop_prof = bg_mean - prof
    peak_drop = float(np.max(drop_prof))
    snr = peak_drop / bg_std

    # Apparent blurred width where contrast drop >= 50% of peak
    if peak_drop > 1.0:
        fwhm_px = int(np.sum(drop_prof >= 0.5 * peak_drop))
    else:
        fwhm_px = 0
    fwhm_mm = fwhm_px * PIXEL_PITCH_MM

    return {
        "bg_mean": bg_mean,
        "bg_std": bg_std,
        "peak_drop_gl": peak_drop,
        "snr": snr,
        "fwhm_mm": fwhm_mm,
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_all(project_dir: Path) -> None:
    data_dir = project_dir / "outputs"
    results_dir = project_dir / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    gt_img, defect_locs = build_ground_truth_scene()
    cv2.imwrite(str(data_dir / "ground_truth.png"), gt_img)

    # Generate core arrangement outputs for visual inspection
    img_a_01, _, _ = simulate_arrangement_a(gt_img, 0.1)
    img_a_10, _, _ = simulate_arrangement_a(gt_img, 1.0)
    img_a_40, blur_a4, skew_a4 = simulate_arrangement_a(gt_img, 4.0)
    img_b, blur_b = simulate_arrangement_b(gt_img, 0.1)
    img_c_sync, blur_c, _ = simulate_arrangement_c(gt_img, 0.1, BELT_SPEED_MM_S, encoder_synced=True)
    img_c_fast, _, scale_fast = simulate_arrangement_c(gt_img, 0.1, BELT_SPEED_MM_S * 1.10, encoder_synced=False)
    img_c_slow, _, scale_slow = simulate_arrangement_c(gt_img, 0.1, BELT_SPEED_MM_S * 0.90, encoder_synced=False)

    cv2.imwrite(str(data_dir / "arr_a_rolling_0p1ms.png"), img_a_01)
    cv2.imwrite(str(data_dir / "arr_a_rolling_1p0ms.png"), img_a_10)
    cv2.imwrite(str(data_dir / "arr_a_rolling_4p0ms.png"), img_a_40)
    cv2.imwrite(str(data_dir / "arr_b_global_strobe.png"), img_b)
    cv2.imwrite(str(data_dir / "arr_c_linescan_synced.png"), img_c_sync)
    cv2.imwrite(str(data_dir / "arr_c_linescan_plus10.png"), img_c_fast)
    cv2.imwrite(str(data_dir / "arr_c_linescan_minus10.png"), img_c_slow)

    # 1. Motion Blur & Defect Detectability Experiment (0.1, 1.0, 4.0 ms at 0.4 m/s)
    # Using pure global-exposure motion blur + sensor noise so defect metrics are clean & comparable
    blur_rows: list[dict[str, Any]] = []
    detect_rows: list[dict[str, Any]] = []

    for exp_ms in EXPOSURES_MS:
        sim_clean_blur, blur_mm = simulate_arrangement_b(gt_img, strobe_ms=exp_ms, belt_speed_mm_s=BELT_SPEED_MM_S, seed=42)
        blur_px = blur_mm * PX_PER_MM

        m_pin = measure_defect_contrast(sim_clean_blur, defect_locs["pinhole"], half_win_x=22, half_win_y=6, bg_side="both")
        m_chip = measure_defect_contrast(sim_clean_blur, defect_locs["chip"], half_win_x=22, half_win_y=6, bg_side="left")
        m_crack = measure_defect_contrast(sim_clean_blur, defect_locs["crack"], half_win_x=20, half_win_y=4, bg_side="both")

        # Detection criteria:
        #   - 0.4 mm pin-hole: peak drop >= 55 GL & SNR >= 8 (sharp separation from foil noise/glare)
        #   - 0.4 mm edge chip: peak drop >= 40 GL & SNR >= 6 & FWHM <= 1.0 mm (shape preserved)
        #   - 10-GL crack: peak drop >= 5 GL & SNR >= 2.5
        pin_ok = (m_pin["peak_drop_gl"] >= 55.0) and (m_pin["snr"] >= 8.0)
        chip_ok = (m_chip["peak_drop_gl"] >= 40.0) and (m_chip["snr"] >= 6.0) and (m_chip["fwhm_mm"] <= 1.0)
        crack_ok = (m_crack["peak_drop_gl"] >= 5.0) and (m_crack["snr"] >= 2.5)

        blur_rows.append(
            {
                "exposure_ms": exp_ms,
                "belt_speed_m_s": 0.4,
                "blur_mm": round(blur_mm, 3),
                "blur_px": round(blur_px, 2),
                "blur_vs_0p4mm_defect": f"{blur_mm / DEFECT_MM:.2f}x",
                "rolling_skew_mm_16p7ms": round(BELT_SPEED_MM_S * (ROLLING_READOUT_MS / 1000.0), 2),
                "pinhole_drop_gl": round(m_pin["peak_drop_gl"], 1),
                "pinhole_snr": round(m_pin["snr"], 1),
                "pinhole_fwhm_mm": round(m_pin["fwhm_mm"], 2),
                "pinhole_detect": "PASS" if pin_ok else "FAIL",
                "chip_drop_gl": round(m_chip["peak_drop_gl"], 1),
                "chip_detect": "PASS" if chip_ok else "FAIL",
                "crack_drop_gl": round(m_crack["peak_drop_gl"], 1),
                "crack_detect": "PASS" if crack_ok else "FAIL",
            }
        )

        for dname, met, status in [
            ("0.4 mm foil pin-hole", m_pin, pin_ok),
            ("0.4 mm tablet chip", m_chip, chip_ok),
            ("10-GL low-contrast crack", m_crack, crack_ok),
        ]:
            detect_rows.append(
                {
                    "exposure_ms": exp_ms,
                    "blur_mm": round(blur_mm, 3),
                    "defect": dname,
                    "peak_drop_gl": round(met["peak_drop_gl"], 2),
                    "snr": round(met["snr"], 2),
                    "fwhm_mm": round(met["fwhm_mm"], 2),
                    "detected": "PASS" if status else "FAIL",
                }
            )

    save_csv(results_dir / "blur_skew_metrics.csv", blur_rows)
    save_csv(results_dir / "defect_detectability.csv", detect_rows)

    # 2. Required Line Rate Calculations for Arrangement C
    line_rate_rows: list[dict[str, Any]] = []
    for pitch_mm, note in [
        (0.20, "Nyquist minimum (2 px / 0.4 mm defect)"),
        (0.10, "Recommended (4 px / 0.4 mm defect)"),
        (0.05, "High-precision (8 px / 0.4 mm defect)"),
    ]:
        line_hz = BELT_SPEED_MM_S / pitch_mm
        line_w_px = int(round(FOV_W_MM / pitch_mm))
        fov_h_lines = int(round(FOV_H_MM / pitch_mm))
        data_mb_s = (line_w_px * line_hz * 1.0) / 1e6  # 8-bit mono bytes/s
        line_rate_rows.append(
            {
                "pixel_pitch_mm": pitch_mm,
                "px_per_0p4mm_defect": round(DEFECT_MM / pitch_mm, 1),
                "sensor_width_px": line_w_px,
                "required_line_rate_hz": round(line_hz, 0),
                "lines_per_90mm_fov": fov_h_lines,
                "mono_bandwidth_MB_s": round(data_mb_s, 2),
                "notes": note,
            }
        )
    save_csv(results_dir / "line_rate_calculations.csv", line_rate_rows)

    # 3. Belt Speed +-10% Variation Analysis
    speed_rows: list[dict[str, Any]] = []
    for label, factor in [("Nominal (0%)", 1.00), ("Slow (-10%)", 0.90), ("Fast (+10%)", 1.10)]:
        v = BELT_SPEED_MM_S * factor
        blur_a_4ms = v * 0.004
        skew_a_16p7 = v * (ROLLING_READOUT_MS / 1000.0)
        aspect_c_unsync = BELT_SPEED_MM_S / v  # width scale relative to nominal
        strip_len_unsync = STRIP_W_MM * aspect_c_unsync
        speed_rows.append(
            {
                "condition": label,
                "belt_speed_m_s": round(v / 1000.0, 3),
                "A_4ms_blur_mm": round(blur_a_4ms, 3),
                "A_skew_16p7ms_mm": round(skew_a_16p7, 2),
                "C_unsync_scale_pct": round(aspect_c_unsync * 100.0, 1),
                "C_unsync_strip_len_mm": round(strip_len_unsync, 2),
                "C_sync_strip_len_mm": STRIP_W_MM,
            }
        )
    save_csv(results_dir / "speed_variation_analysis.csv", speed_rows)

    # -----------------------------------------------------------------------
    # Build Crisp Console Report (UTF-8)
    # -----------------------------------------------------------------------
    lines = [
        "=" * 84,
        "TASK 5 (PDF TASK 4): IMAGE SENSING & ACQUISITION - SENSOR COMPARISON",
        "=" * 84,
        f"Scenario       : SafeCure Pharma | v = 0.4 m/s | FOV = 120 x 90 mm | 4 strips/s",
        f"Sampling       : {PIXEL_PITCH_MM:.2f} mm/px ({IMG_W} x {IMG_H} px, {DEFECT_MM/PIXEL_PITCH_MM:.0f} px per 0.4 mm defect)",
        f"Ambient light  : 500-800 lux fluorescent (100 Hz flicker, 10 ms period)",
        "",
        "1. MOTION BLUR & 0.4 mm DEFECT DETECTABILITY (v = 0.4 m/s = 400 mm/s)",
        "-" * 84,
        f"{'Exposure':>10} {'Blur(mm)':>10} {'vs 0.4mm':>10} {'Pin-hole GL':>13} {'SNR':>7} {'FWHM':>8} {'Pin':>6} {'Chip':>6} {'Crack':>6}",
        "-" * 84,
    ]
    for r in blur_rows:
        lines.append(
            f"{r['exposure_ms']:>7.1f} ms {r['blur_mm']:>9.2f} {r['blur_vs_0p4mm_defect']:>10} "
            f"{r['pinhole_drop_gl']:>10.1f} GL {r['pinhole_snr']:>6.1f} {r['pinhole_fwhm_mm']:>6.2f}mm "
            f"{r['pinhole_detect']:>6} {r['chip_detect']:>6} {r['crack_detect']:>6}"
        )
    lines.extend(
        [
            "-" * 84,
            f"Rolling-shutter skew (A, T_read = {ROLLING_READOUT_MS:.2f} ms): {skew_a4:.2f} mm full-frame shift",
            f"  (across a 60 mm strip height: {BELT_SPEED_MM_S * (ROLLING_READOUT_MS/1000.0) * (60.0/90.0):.2f} mm diagonal tilt!)",
            "",
            "2. REQUIRED LINE RATE FOR ARRANGEMENT C (LINE-SCAN CAMERA)",
            "-" * 84,
            f"{'Pitch (mm/px)':>14} {'Px / 0.4mm':>12} {'Width (px)':>12} {'Line Rate':>14} {'Mono BW':>12}",
            "-" * 84,
        ]
    )
    for r in line_rate_rows:
        lines.append(
            f"{r['pixel_pitch_mm']:>14.2f} {r['px_per_0p4mm_defect']:>11.1f}x {r['sensor_width_px']:>12d} "
            f"{r['required_line_rate_hz']:>11.0f} Hz {r['mono_bandwidth_MB_s']:>8.2f} MB/s"
        )
    lines.extend(
        [
            "",
            "3. BELT SPEED VARIATION (+-10%) IMPACT",
            "-" * 84,
            f"{'Condition':<16} {'Speed':>9} {'A(4ms) Blur':>13} {'A Skew':>10} {'C Unsync Scale':>16} {'Strip Len':>11}",
            "-" * 84,
        ]
    )
    for r in speed_rows:
        lines.append(
            f"{r['condition']:<16} {r['belt_speed_m_s']:>6.2f} m/s {r['A_4ms_blur_mm']:>10.2f} mm "
            f"{r['A_skew_16p7ms_mm']:>7.2f} mm {r['C_unsync_scale_pct']:>14.1f}% {r['C_unsync_strip_len_mm']:>8.2f} mm"
        )
    lines.extend(
        [
            "",
            "4. RECOMMENDED ARRANGEMENT FOR SAFECURE PHARMA",
            "-" * 84,
            "SELECTED: B. Area-scan global-shutter CMOS + encoder-triggered 0.1 ms LED strobe",
            "  - Blur = 0.04 mm (10x smaller than 0.4 mm defect) | Zero skew | Beats 100 Hz flicker",
            "  - Frame rate needed: 4 fps (10 fps camera gives ample margin) | Fits Rs. 2,00,000 budget",
            "",
            f"Saved CSVs & simulated images to: {results_dir} and {data_dir}",
            "  - blur_skew_metrics.csv | defect_detectability.csv",
            "  - line_rate_calculations.csv | speed_variation_analysis.csv",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    (results_dir / "console_output.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    run_all(Path(__file__).resolve().parent)
