"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 5 (PDF Task 4):
  1. screenshots/01_sensor_comparison_dashboard.png
  2. screenshots/02_sensor_arrangements_visual.png
  3. screenshots/03_speed_variation_and_pipeline.png
  4. screenshots/04_console_output_screenshot.png
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sensor_simulation as sim


def _load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_dashboard(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    blur_rows = _load_csv(res_dir / "blur_skew_metrics.csv")
    det_rows = _load_csv(res_dir / "defect_detectability.csv")
    line_rows = _load_csv(res_dir / "line_rate_calculations.csv")

    fig = plt.figure(figsize=(16.4, 10.8), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[0.95, 1.15, 1.05],
        width_ratios=[1.1, 1.1, 1.0],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 5 (PDF Task 4): Image Sensing & Acquisition  |  Sensor Arrangement Comparison",
        fontsize=17.5, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure Pharma  •  v = 0.4 m/s  •  FOV 120 × 90 mm (0.10 mm/px, 1200 × 900)  •  Smallest defect: 0.4 mm  •  100 Hz ambient flicker",
        fontsize=10.0, color="#4B5563",
    )

    # --- Row 0, Col 0-1: Arrangement Comparison Table ---
    ax_tbl = fig.add_subplot(gs[0, :2])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Sensor Arrangement Comparison (A vs B vs C)",
        fontsize=12.0, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = ["Arrangement", "Motion Blur", "Skew / Speed Risk", "100 Hz Flicker", "Rate Needed", "Choice"]
    cell_text = [
        ["A. Rolling-shutter CMOS\n(continuous light)", "0.04–1.60 mm\n(exp. dependent)", "6.67 mm tilt\n(16.7 ms read)", "High\n(dark bands)", "4 fps\n(10 fps margin)", "Reject"],
        ["B. Global-shutter CMOS\n+ 0.1 ms LED strobe", "0.04 mm\n(0.1× defect)", "Zero skew;\nencoder trigger", "Suppressed\nby LED flash", "4 fps\n(10 fps margin)", "SELECT"],
        ["C. Line-scan camera\n+ encoder (4,000 Hz)", "0.04 mm\n(0.1 ms line)", "Needs encoder;\n±10% distortion", "Suppressed\nby line LED", "4,000 lines/s\n(4.8 MB/s mono)", "Alt."],
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.08, 1.0, 0.84],
        colWidths=[0.24, 0.15, 0.17, 0.15, 0.17, 0.12],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.9)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold", color="#111827")
            if c == 5:
                if r == 2:
                    cell.set_facecolor("#DCFCE7")
                    cell.set_text_props(fontweight="bold", color="#166534")
                elif r == 1:
                    cell.set_facecolor("#FEE2E2")
                    cell.set_text_props(fontweight="bold", color="#991B1B")
                else:
                    cell.set_facecolor("#FEF3C7")
                    cell.set_text_props(fontweight="bold", color="#92400E")

    # --- Row 0, Col 2: Line-scan Required Line Rate ---
    ax_lr = fig.add_subplot(gs[0, 2])
    ax_lr.set_facecolor("#FFFFFF")
    p_labels = [f"{r['pixel_pitch_mm']} mm\n({r['px_per_0p4mm_defect']} px)" for r in line_rows]
    l_hz = [float(r["required_line_rate_hz"]) for r in line_rows]
    bars = ax_lr.bar(p_labels, l_hz, color=["#94A3B8", "#2563EB", "#1E3A5F"], width=0.52, zorder=3)
    ax_lr.set_ylim(0, max(l_hz) * 1.28)
    ax_lr.set_ylabel("Line Rate (Hz / lines per s)", fontsize=9.0, color="#374151")
    ax_lr.set_title("C: Required Line Rate vs Sampling", fontsize=11.0, fontweight="bold", color="#1F2937", pad=10)
    ax_lr.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bars, l_hz):
        ax_lr.text(b.get_x() + b.get_width() / 2, v + 220, f"{int(v):,} Hz", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")
    for sp in ["top", "right"]:
        ax_lr.spines[sp].set_visible(False)

    # --- Row 1, Col 0-1: Motion Blur vs Exposure Time ---
    ax_blur = fig.add_subplot(gs[1, :2])
    ax_blur.set_facecolor("#FFFFFF")
    exps = [f"{r['exposure_ms']} ms" for r in blur_rows]
    blurs = [float(r["blur_mm"]) for r in blur_rows]
    b_cols = ["#059669", "#F59E0B", "#DC2626"]
    bars_b = ax_blur.bar(exps, blurs, color=b_cols, width=0.45, zorder=3)
    ax_blur.axhline(0.4, color="#DC2626", linestyle="--", linewidth=1.6, label="Smallest defect size (0.40 mm)", zorder=2)
    ax_blur.set_ylim(0, 1.98)
    ax_blur.set_ylabel("Motion Blur Length (mm)", fontsize=9.6, color="#374151")
    ax_blur.set_title("Motion Blur at v = 0.4 m/s  (blur = belt speed × exposure)", fontsize=11.5, fontweight="bold", color="#1F2937", loc="left", pad=10)
    ax_blur.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, r in zip(bars_b, blur_rows):
        v = float(r["blur_mm"])
        ax_blur.text(
            b.get_x() + b.get_width() / 2, v + 0.05,
            f"{v:.2f} mm ({r['blur_vs_0p4mm_defect']} defect)",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1F2937",
        )
    ax_blur.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#E5E7EB")
    for sp in ["top", "right"]:
        ax_blur.spines[sp].set_visible(False)

    # --- Row 1, Col 2: Pin-hole Contrast Drop vs Exposure ---
    ax_pin = fig.add_subplot(gs[1, 2])
    ax_pin.set_facecolor("#FFFFFF")
    pin_drops = [float(r["pinhole_drop_gl"]) for r in blur_rows]
    pb = ax_pin.bar(exps, pin_drops, color=["#059669", "#2563EB", "#DC2626"], width=0.52, zorder=3)
    ax_pin.axhline(55, color="#DC2626", linestyle="--", linewidth=1.3, label="Detect threshold (55 GL)", zorder=2)
    ax_pin.set_ylim(0, 228)
    ax_pin.set_ylabel("Peak Contrast Drop (GL)", fontsize=9.0, color="#374151")
    ax_pin.set_title("0.4 mm Foil Pin-Hole Contrast", fontsize=11.0, fontweight="bold", color="#1F2937", pad=10)
    ax_pin.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, r in zip(pb, blur_rows):
        v = float(r["pinhole_drop_gl"])
        y_txt = v + 15 if v < 55 else v + 5
        ax_pin.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.0f} GL\n({r['pinhole_detect']})", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1F2937")
    ax_pin.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_pin.spines[sp].set_visible(False)

    # --- Row 2: Quantitative Detectability Matrix Table ---
    ax_det = fig.add_subplot(gs[2, :])
    ax_det.axis("off")
    ax_det.set_title(
        "Measured Defect Detectability Across Exposures (0.4 mm Pin-Hole, 0.4 mm Edge Chip & 10-GL Low-Contrast Crack)",
        fontsize=11.6, fontweight="bold", color="#1F2937", loc="left", pad=8,
    )
    d_cols = ["Exposure", "Motion Blur (mm)", "Defect Type", "Peak Drop (GL)", "Local SNR", "Blurred FWHM (mm)", "Detectable?"]
    d_text = [
        [f"{r['exposure_ms']} ms", f"{float(r['blur_mm']):.2f} mm", r["defect"], f"{float(r['peak_drop_gl']):.1f} GL", f"{float(r['snr']):.1f}", f"{float(r['fwhm_mm']):.2f} mm", r["detected"]]
        for r in det_rows
    ]
    dtbl = ax_det.table(
        cellText=d_text,
        colLabels=d_cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.0, 1.0, 0.90],
        colWidths=[0.11, 0.14, 0.25, 0.13, 0.11, 0.15, 0.11],
    )
    dtbl.auto_set_font_size(False)
    dtbl.set_fontsize(8.4)
    for (r, c), cell in dtbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if c == 6:
                passed = cell.get_text().get_text() == "PASS"
                cell.set_facecolor("#DCFCE7" if passed else "#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#166534" if passed else "#991B1B")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_visual_arrangements(project_dir: Path, out_path: Path) -> None:
    out_dir = project_dir / "outputs"
    gt = cv2.cvtColor(cv2.imread(str(out_dir / "ground_truth.png")), cv2.COLOR_BGR2RGB)
    img_a = cv2.cvtColor(cv2.imread(str(out_dir / "arr_a_rolling_4p0ms.png")), cv2.COLOR_BGR2RGB)
    img_b = cv2.cvtColor(cv2.imread(str(out_dir / "arr_b_global_strobe.png")), cv2.COLOR_BGR2RGB)
    img_c = cv2.cvtColor(cv2.imread(str(out_dir / "arr_c_linescan_synced.png")), cv2.COLOR_BGR2RGB)

    # Also load 0.1 / 1.0 / 4.0 ms pure blur frames for defect zoom row
    raw_gt = cv2.imread(str(out_dir / "ground_truth.png"))
    b_01, _ = sim.simulate_arrangement_b(raw_gt, 0.1, seed=42)
    b_10, _ = sim.simulate_arrangement_b(raw_gt, 1.0, seed=42)
    b_40, _ = sim.simulate_arrangement_b(raw_gt, 4.0, seed=42)
    b_01 = cv2.cvtColor(b_01, cv2.COLOR_BGR2RGB)
    b_10 = cv2.cvtColor(b_10, cv2.COLOR_BGR2RGB)
    b_40 = cv2.cvtColor(b_40, cv2.COLOR_BGR2RGB)

    px_h, py_h = sim.PINHOLE_POS
    ch_x, ch_y = sim.CHIP_TAB_CENTER[0] + 37, sim.CHIP_TAB_CENTER[1]
    crop_r = 26

    fig = plt.figure(figsize=(16.2, 10.6), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.15, 1.0],
        hspace=0.34, left=0.035, right=0.965, top=0.86, bottom=0.045,
    )

    fig.text(
        0.035, 0.942,
        "Simulated Acquisition Output: Rolling-Shutter vs Global Strobe vs Line-Scan",
        fontsize=17.0, fontweight="bold", color="#111827",
    )
    fig.text(
        0.035, 0.910,
        "Belt speed v = 0.4 m/s (left → right)  •  Vertical fiducial bars expose rolling-shutter skew  •  Bottom row zooms 0.4 mm defects",
        fontsize=10.0, color="#4B5563",
    )

    # Top row: 4 full strip views
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], wspace=0.08)
    full_specs = [
        (gt, "Ground Truth Scene\n(Static, Ideal Reference)", "#475569", "No blur • No skew • No flicker"),
        (img_a, "A. Rolling-Shutter (4.0 ms)\n100 Hz Flicker + Skew + Blur", "#DC2626", "6.67 mm skew • 1.60 mm blur • Bands"),
        (img_b, "B. Global-Shutter + Strobe\n(0.1 ms Encoder LED Flash)", "#059669", "0.04 mm blur • Zero skew • Crisp"),
        (img_c, "C. Line-Scan (Synced)\n(4,000 Hz + Encoder)", "#2563EB", "0.04 mm blur • Exact 90×60 mm"),
    ]
    for j, (im, title, bcol, foot) in enumerate(full_specs):
        ax = fig.add_subplot(top_gs[0, j])
        ax.imshow(im)
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=bcol, pad=7)
        ax.set_xlabel(foot, fontsize=8.0, color=bcol, fontweight="bold", labelpad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(2.3)

    # Bottom row: 6 zoomed defect crops (pin-hole & chip at 0.1 / 1.0 / 4.0 ms)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[1], wspace=0.10)
    zoom_specs = [
        (b_01[py_h - crop_r : py_h + crop_r, px_h - crop_r : px_h + crop_r], "0.4 mm Pin-Hole\n0.1 ms (0.04 mm blur)", "#059669", "PASS • Sharp 4×4 px"),
        (b_10[py_h - crop_r : py_h + crop_r, px_h - crop_r : px_h + crop_r], "0.4 mm Pin-Hole\n1.0 ms (0.40 mm blur)", "#2563EB", "PASS • Slightly smeared"),
        (b_40[py_h - crop_r : py_h + crop_r, px_h - crop_r : px_h + crop_r], "0.4 mm Pin-Hole\n4.0 ms (1.60 mm blur)", "#DC2626", "FAIL • 1.50 mm streak"),
        (b_01[ch_y - crop_r : ch_y + crop_r, ch_x - crop_r : ch_x + crop_r], "0.4 mm Edge Chip\n0.1 ms (0.04 mm blur)", "#059669", "PASS • Crisp notch"),
        (b_10[ch_y - crop_r : ch_y + crop_r, ch_x - crop_r : ch_x + crop_r], "0.4 mm Edge Chip\n1.0 ms (0.40 mm blur)", "#2563EB", "PASS • Edge softened"),
        (b_40[ch_y - crop_r : ch_y + crop_r, ch_x - crop_r : ch_x + crop_r], "0.4 mm Edge Chip\n4.0 ms (1.60 mm blur)", "#DC2626", "FAIL • Washed out"),
    ]
    for j, (crop, title, bcol, foot) in enumerate(zoom_specs):
        ax = fig.add_subplot(bot_gs[0, j])
        ax.imshow(crop)
        ax.set_title(title, fontsize=9.0, fontweight="bold", color="#1F2937", pad=6)
        ax.set_xlabel(foot, fontsize=7.9, color=bcol, fontweight="bold", labelpad=4)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(2.1)

    fig.text(
        0.035, 0.435,
        "Zoomed 0.4 mm Defect Crops (5.2 mm × 5.2 mm region) — Horizontal Motion Blur Comparison:",
        fontsize=11.0, fontweight="bold", color="#1E3A5F",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_speed_and_signal_chain(project_dir: Path, out_path: Path) -> None:
    out_dir = project_dir / "outputs"
    c_sync = cv2.cvtColor(cv2.imread(str(out_dir / "arr_c_linescan_synced.png")), cv2.COLOR_BGR2RGB)
    c_fast = cv2.cvtColor(cv2.imread(str(out_dir / "arr_c_linescan_plus10.png")), cv2.COLOR_BGR2RGB)
    c_slow = cv2.cvtColor(cv2.imread(str(out_dir / "arr_c_linescan_minus10.png")), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(15.6, 9.6), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.15, 0.85],
        hspace=0.34, left=0.04, right=0.96, top=0.84, bottom=0.06,
    )

    fig.text(
        0.04, 0.935,
        "Line-Scan Belt Speed Variation (±10%) & CMOS Image Acquisition Signal Chain",
        fontsize=16.5, fontweight="bold", color="#111827",
    )
    fig.text(
        0.04, 0.902,
        "Without encoder synchronisation, ±10% belt speed drift distorts tablet roundness & strip length (90 mm → 81.8 or 100.0 mm)",
        fontsize=10.0, color="#4B5563",
    )

    # Top row: 3 line-scan comparisons
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0], wspace=0.10)
    specs = [
        (c_slow, "C Unsynced: Belt −10% (0.36 m/s)\nStretched to 111.1% (100.0 mm long)", "#D97706"),
        (c_sync, "C Encoder-Synced (0.40 m/s nominal)\nExact Geometry (90.0 × 60.0 mm)", "#059669"),
        (c_fast, "C Unsynced: Belt +10% (0.44 m/s)\nCompressed to 90.9% (81.8 mm long)", "#DC2626"),
    ]
    for j, (im, title, bcol) in enumerate(specs):
        ax = fig.add_subplot(top_gs[0, j])
        ax.imshow(im)
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=bcol, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        # Draw nominal 90 mm reference dashed box
        sx0, sy0, sx1, sy1 = 150, 150, 1050, 750
        ax.plot([sx0, sx1, sx1, sx0, sx0], [sy0, sy0, sy1, sy1, sy0], "--", color="#38BDF8", linewidth=1.6, label="Nominal 90×60 mm")
        if j == 1:
            ax.legend(loc="lower center", fontsize=8.0, frameon=True, facecolor="#0F172A", labelcolor="white")
        for sp in ax.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(2.3)

    # Bottom row: Clean CMOS Signal Chain Diagram
    ax_sc = fig.add_subplot(gs[1])
    ax_sc.set_xlim(0, 100)
    ax_sc.set_ylim(0, 32)
    ax_sc.axis("off")
    ax_sc.text(
        0.5, 29.0,
        "Sensor Signal Chain (CMOS Global-Shutter Architecture — Recommended for SafeCure Pharma)",
        fontsize=11.6, fontweight="bold", color="#1E3A5F", va="center",
    )

    stages = [
        ("1. Photon", "Light reflected from\nblister strip & LED\nstrobe hits pixel", "#DBEAFE", "#1D4ED8"),
        ("2. Charge / Voltage", "Photodiode converts\nphotons → electrons;\nfloating diffusion", "#E0E7FF", "#4338CA"),
        ("3. Analogue\nConditioning", "CDS noise cancel,\namplifier (gain) &\noffset control", "#FEF3C7", "#B45309"),
        ("4. ADC", "Quantizes analogue\nvoltage into 8-bit\n(0–255) or 12-bit", "#FCE7F3", "#BE185D"),
        ("5. Digital\nPixel Value", "Array [row, col]\nsent over GigE to\nedge CPU (OpenCV)", "#DCFCE7", "#15803D"),
    ]
    box_w, box_h = 16.5, 16.5
    gap = 3.8
    start_x = 1.2
    y0 = 8.0

    for idx, (head, desc, fill, edge) in enumerate(stages):
        x0 = start_x + idx * (box_w + gap)
        rect = FancyBboxPatch(
            (x0, y0), box_w, box_h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fill, edgecolor=edge, linewidth=2.0,
        )
        ax_sc.add_patch(rect)
        ax_sc.text(x0 + box_w / 2, y0 + box_h - 4.0, head, ha="center", va="center", fontsize=10.2, fontweight="bold", color=edge)
        ax_sc.text(x0 + box_w / 2, y0 + 5.6, desc, ha="center", va="center", fontsize=8.4, color="#1F2937")
        if idx < len(stages) - 1:
            arr = FancyArrowPatch(
                (x0 + box_w + 0.6, y0 + box_h / 2),
                (x0 + box_w + gap - 0.6, y0 + box_h / 2),
                arrowstyle="-|>,head_length=6,head_width=4",
                color="#334155", linewidth=2.0,
            )
            ax_sc.add_patch(arr)

    # Bottom caption summarizing CCD vs CMOS + Advanced Sensors
    ax_sc.text(
        50.0, 2.2,
        "CMOS vs CCD: CMOS chosen (global shutter, lower cost, higher speed, low power, on-chip ADC).   "
        "Event cameras: fast motion, poor static colour check.   Hyperspectral: great chemical ID, exceeds ₹2L budget & CPU limits.",
        ha="center", va="center", fontsize=8.6, color="#374151", style="italic",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.0),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task5_Image_Sensing_Acquisition> python sensor_simulation.py", ""] + text.strip("\n").split("\n")

    font_candidates = [
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\cour.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).exists()), None)
    font = ImageFont.truetype(font_path, 16) if font_path else ImageFont.load_default()
    title_font = ImageFont.truetype(font_path, 14) if font_path else ImageFont.load_default()

    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    max_w = max(int(probe.textlength(line, font=font)) for line in lines)
    pad_x, pad_y = 26, 20
    header_h = 40
    line_h = 23
    width = max(1080, max_w + pad_x * 2 + 24)
    height = header_h + pad_y * 2 + line_h * len(lines)

    img = Image.new("RGB", (width, height), "#0F172A")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, header_h], fill="#1E293B")
    for idx, col in enumerate(["#EF4444", "#F59E0B", "#22C55E"]):
        cx = 22 + idx * 22
        draw.ellipse([cx - 6, 14, cx + 6, 26], fill=col)
    draw.text((96, 12), "Windows PowerShell  —  Task5_Image_Sensing_Acquisition / sensor_simulation.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 5") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. "):
            col = "#FCD34D"
        elif "SELECTED:" in line:
            col = "#4ADE80"
        elif "FAIL" in line:
            col = "#F87171"
        elif "PASS   PASS   PASS" in line:
            col = "#4ADE80"
        elif line.startswith("Saved CSVs"):
            col = "#A7F3D0"
        else:
            col = "#E2E8F0"
        draw.text((pad_x, y), line, fill=col, font=font)
        y += line_h

    draw.rectangle([0, 0, width - 1, height - 1], outline="#334155", width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    shots_dir = project_dir / "screenshots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    make_dashboard(project_dir, shots_dir / "01_sensor_comparison_dashboard.png")
    make_visual_arrangements(project_dir, shots_dir / "02_sensor_arrangements_visual.png")
    make_speed_and_signal_chain(project_dir, shots_dir / "03_speed_variation_and_pipeline.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 5 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
