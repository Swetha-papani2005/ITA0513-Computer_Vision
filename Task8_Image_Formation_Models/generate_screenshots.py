"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 8:
  1. screenshots/01_optics_lighting_dashboard.png
  2. screenshots/02_illumination_and_filtering_visual.png
  3. screenshots/03_projection_calibration_visual.png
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
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_dashboard(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    cfg_rows = _load_csv(res_dir / "optics_lighting_summary.csv")
    flt_rows = _load_csv(res_dir / "filtering_defect_detection.csv")
    fl_rows = _load_csv(res_dir / "focal_length_calculations.csv")

    fig = plt.figure(figsize=(16.5, 10.6), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[0.95, 1.15, 0.95],
        width_ratios=[1.12, 1.05, 1.0],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 8: Image Formation Models  |  Optics & Lighting Comparison",
        fontsize=18.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure Pharma  •  FOV 120 × 90 mm, WD 300 mm  •  Pinhole x = f·X/Z & Photometric f = i·r  •  Tolerance: ±0.20 mm",
        fontsize=9.9, color="#4B5563",
    )

    # --- Row 0: Configuration Comparison Table ---
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Comparison of Configurations A, B, and C (8.00 mm Tablet Raised +6 mm Above Foil Plane)",
        fontsize=11.8, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = ["Configuration", "Projection Model", "Size @ +6 mm", "Height Error", "Distortion", "Non-Unif. %", "Glare %", "Est. Cost"]
    cell_text = [
        [
            r["config"], r["projection"],
            f"{float(r['apparent_8mm_at_6mm_height']):.3f} mm",
            f"{float(r['size_error_mm']):+.3f} mm ({float(r['size_error_pct']):.2f}%)",
            r["corner_distortion_err"],
            f"{float(r['illum_nonunif_pct']):.1f}%",
            f"{float(r['glare_area_pct']):.1f}%",
            f"₹{int(r['est_cost_inr']):,}",
        ]
        for r in cfg_rows
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.08, 1.0, 0.84],
        colWidths=[0.22, 0.16, 0.10, 0.13, 0.14, 0.09, 0.07, 0.09],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.85)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#ECFDF5" if r == 2 else ("#FFFFFF" if r % 2 == 1 else "#F9FAFB"))
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold", color="#065F46" if r == 2 else "#111827")
            if r == 1 and c in (3, 5, 6):
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#991B1B")
            if r == 3 and c == 7:
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#991B1B")

    # --- Row 1, Col 0: Perspective Size Error vs ±0.2 mm Tolerance ---
    ax_sz = fig.add_subplot(gs[1, 0])
    ax_sz.set_facecolor("#FFFFFF")
    short = ["A. Ambient\n(uncalib.)", "B. Dome +\nCalib. ✓", "C. Dome +\nTelecentric"]
    errs = [float(r["size_error_mm"]) for r in cfg_rows]
    b_sz = ax_sz.bar(short, errs, color=["#DC2626", "#059669", "#1E3A5F"], width=0.52, zorder=3)
    ax_sz.axhline(0.20, color="#DC2626", linestyle="--", linewidth=1.4, label="Tolerance (+0.20 mm)")
    ax_sz.set_ylim(0, 0.255)
    ax_sz.set_ylabel("Apparent Size Error (mm)", fontsize=9.0, color="#374151")
    ax_sz.set_title("Height Error (6 mm Raised Tablet)", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_sz.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(b_sz, errs):
        ax_sz.text(b.get_x() + b.get_width() / 2, v + 0.008, f"+{v:.3f} mm", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")
    ax_sz.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_sz.spines[sp].set_visible(False)

    # --- Row 1, Col 1: Illumination Non-Uniformity & Glare ---
    ax_il = fig.add_subplot(gs[1, 1])
    ax_il.set_facecolor("#FFFFFF")
    x = np.arange(3)
    w = 0.34
    nu_vals = [float(r["illum_nonunif_pct"]) for r in cfg_rows]
    gl_vals = [float(r["glare_area_pct"]) for r in cfg_rows]
    b1 = ax_il.bar(x - w / 2, nu_vals, w, label="Non-uniformity (%)", color="#F59E0B", zorder=3)
    b2 = ax_il.bar(x + w / 2, gl_vals, w, label="Specular glare (%)", color="#DC2626", zorder=3)
    ax_il.set_xticks(x)
    ax_il.set_xticklabels(["A. Ambient", "B. Dome ✓", "C. Dome+Tele"], fontsize=8.8, fontweight="bold")
    ax_il.set_ylim(0, 64)
    ax_il.set_ylabel("Percentage (%)", fontsize=9.0, color="#374151")
    ax_il.set_title("Illumination Non-Uniformity & Glare", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_il.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for grp in [b1, b2]:
        for bar in grp:
            v = bar.get_height()
            ax_il.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1F2937")
    ax_il.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_il.spines[sp].set_visible(False)

    # --- Row 1, Col 2: Focal Length for 120 mm FOV @ 300 mm WD ---
    ax_fl = fig.add_subplot(gs[1, 2])
    ax_fl.set_facecolor("#FFFFFF")
    s_lbls = [r["sensor"].split(" ")[0] for r in fl_rows]
    fl_vals = [float(r["exact_focal_mm"]) for r in fl_rows]
    bf = ax_fl.bar(s_lbls, fl_vals, color=["#64748B", "#059669", "#2563EB", "#1E3A5F"], width=0.52, zorder=3)
    ax_fl.set_ylim(0, 28)
    ax_fl.set_ylabel("Exact Focal Length (mm)", fontsize=9.0, color="#374151")
    ax_fl.set_title("Focal Length (120 mm FOV @ 300 mm)", fontsize=10.6, fontweight="bold", color="#1F2937", pad=9)
    ax_fl.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, r in zip(bf, fl_rows):
        v = float(r["exact_focal_mm"])
        ax_fl.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}\n({r['nearest_std_lens_mm']}mm)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1F2937")
    for sp in ["top", "right"]:
        ax_fl.spines[sp].set_visible(False)

    # --- Row 2, Col 0-1: False-Positive Foil Pixels Before vs After Correction ---
    ax_fp = fig.add_subplot(gs[2, :2])
    ax_fp.set_facecolor("#FFFFFF")
    f_names = [r["method"] for r in flt_rows]
    f_fps = [int(r["fp_pixels"]) for r in flt_rows]
    bfp = ax_fp.bar(f_names, f_fps, color=["#DC2626", "#2563EB", "#7C3AED", "#059669"], width=0.48, zorder=3)
    ax_fp.set_ylim(0, 6800)
    ax_fp.set_ylabel("False-Positive Foil Pixels", fontsize=9.2, color="#374151")
    ax_fp.set_title("Pin-Hole False Positives on Healthy Foil (All Methods Found 6/6 Real Pin-Holes)", fontsize=11.2, fontweight="bold", color="#1F2937", loc="left", pad=9)
    ax_fp.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, r in zip(bfp, flt_rows):
        v = int(r["fp_pixels"])
        ax_fp.text(b.get_x() + b.get_width() / 2, v + 180, f"{v:,} px ({float(r['fp_foil_pct']):.2f}%)", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1F2937")
    for sp in ["top", "right"]:
        ax_fp.spines[sp].set_visible(False)

    # --- Row 2, Col 2: Justified Decision Card ---
    ax_card = fig.add_subplot(gs[2, 2])
    ax_card.axis("off")
    ax_card.add_patch(plt.Rectangle((0.0, 0.02), 1.0, 0.94, facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0, transform=ax_card.transAxes))
    ax_card.text(0.06, 0.84, "JUSTIFIED CHOICE", fontsize=10.5, fontweight="bold", color="#065F46", transform=ax_card.transAxes)
    ax_card.text(0.06, 0.67, "B. Diffuse Dome LED\n+ 16 mm Calibrated Lens", fontsize=11.8, fontweight="bold", color="#111827", transform=ax_card.transAxes)
    ax_card.text(
        0.06, 0.13,
        "• Cuts non-uniformity 51.6% → 1.2%, glare 9.3% → 0%\n"
        "• Height-corr. size error = +0.010 mm (≪ ±0.20 mm)\n"
        "• Calibration RMS = 0.0414 px (k1 = -0.1844)\n"
        "• ₹73k optics+light vs ₹6.35L telecentric (8.7× cheaper!)",
        fontsize=8.3, color="#1F2937", transform=ax_card.transAxes, linespacing=1.52,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_illumination_and_filtering(project_dir: Path, out_path: Path) -> None:
    od = project_dir / "outputs"
    maps = np.load(od / "illum_maps.npz")
    i_amb, i_dome = maps["i_amb"], maps["i_dome"]

    f_amb = cv2.imread(str(od / "config_a_ambient_raw.png"), cv2.IMREAD_GRAYSCALE)
    f_ff = cv2.imread(str(od / "flatfield_corrected.png"), cv2.IMREAD_GRAYSCALE)
    f_hm = cv2.imread(str(od / "homomorphic_filtered.png"), cv2.IMREAD_GRAYSCALE)
    f_dome = cv2.imread(str(od / "config_b_diffuse_dome.png"), cv2.IMREAD_GRAYSCALE)

    m_amb = cv2.imread(str(od / "mask_before_ambient.png"), cv2.IMREAD_GRAYSCALE)
    m_ff = cv2.imread(str(od / "mask_after_flatfield.png"), cv2.IMREAD_GRAYSCALE)
    m_hm = cv2.imread(str(od / "mask_after_homomorphic.png"), cv2.IMREAD_GRAYSCALE)
    m_dome = cv2.imread(str(od / "mask_dome.png"), cv2.IMREAD_GRAYSCALE)

    fig, axes = plt.subplots(
        2, 4, figsize=(16.4, 8.2), dpi=165,
        gridspec_kw={"hspace": 0.24, "wspace": 0.08, "left": 0.055, "right": 0.985, "top": 0.84, "bottom": 0.06},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(
        0.055, 0.935,
        "Photometric Model f = i·r : Illumination Maps, Filtering & Defect Masks",
        fontsize=16.8, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.896,
        "Ambient uneven lighting creates 5,623 false-positive foil pixels; flat-field, homomorphic (log f = log i + log r), & dome LED reduce FP to ZERO",
        fontsize=9.8, color="#4B5563",
    )

    top_specs = [
        (i_amb,  "inferno", "1. Ambient Illum. i(x,y)\nNon-uniformity: 51.6% | Glare: 9.3%", "#DC2626"),
        (f_ff,   "gray",    "2. Flat-Field Corrected\nr_hat = f / i_ref × mean(i_ref)", "#2563EB"),
        (f_hm,   "gray",    "3. Homomorphic Filtered\nlog f = log i + log r (FFT)", "#7C3AED"),
        (i_dome, "inferno", "4. Diffuse Dome LED i(x,y)\nNon-uniformity: 1.2% | Glare: 0.0%", "#059669"),
    ]
    bot_specs = [
        (m_amb,  "BEFORE: Ambient Raw Mask\n6/6 found  |  5,623 FP px (1.89%)", "#DC2626"),
        (m_ff,   "AFTER: Flat-Field Mask\n6/6 found  |  0 FP px (0.00%)", "#2563EB"),
        (m_hm,   "AFTER: Homomorphic Mask\n6/6 found  |  0 FP px (0.00%)", "#7C3AED"),
        (m_dome, "DIRECT: Diffuse Dome Mask\n6/6 found  |  0 FP px (0.00%)", "#059669"),
    ]
    for j in range(4):
        im_t, cmap_t, t_lbl, col = top_specs[j]
        if cmap_t == "inferno":
            axes[0, j].imshow(im_t, cmap=cmap_t, vmin=0.25, vmax=1.35)
        else:
            axes[0, j].imshow(im_t, cmap=cmap_t, vmin=0, vmax=255)
        axes[0, j].set_title(t_lbl, fontsize=9.2, fontweight="bold", color=col, pad=7)
        for sp in axes[0, j].spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.1)

        im_b, b_lbl, col_b = bot_specs[j]
        axes[1, j].imshow(im_b, cmap="gray")
        axes[1, j].set_xlabel(b_lbl, fontsize=8.3, fontweight="bold", color=col_b, labelpad=5)
        for sp in axes[1, j].spines.values():
            sp.set_edgecolor(col_b); sp.set_linewidth(2.1)

        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])

    axes[0, 0].set_ylabel("Map / Image", fontsize=10.0, fontweight="bold", color="#1E3A5F", labelpad=8)
    axes[1, 0].set_ylabel("Defect Mask", fontsize=10.0, fontweight="bold", color="#1E3A5F", labelpad=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def make_projection_and_calibration(project_dir: Path, out_path: Path) -> None:
    od = project_dir / "outputs"
    chk = cv2.cvtColor(cv2.imread(str(od / "calibration_checkerboard_detected.png")), cv2.COLOR_BGR2RGB)
    dist = cv2.imread(str(od / "config_a_ambient_distorted.png"), cv2.IMREAD_GRAYSCALE)
    und = cv2.imread(str(od / "config_b_undistorted_demo.png"), cv2.IMREAD_GRAYSCALE)

    fig = plt.figure(figsize=(15.8, 9.2), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, height_ratios=[1.12, 0.90],
        hspace=0.34, wspace=0.14, left=0.04, right=0.96, top=0.84, bottom=0.06,
    )

    fig.text(
        0.04, 0.938,
        "Geometric Model x = f·X/Z : Checkerboard Calibration & Telecentric Projection",
        fontsize=16.5, fontweight="bold", color="#111827",
    )
    fig.text(
        0.04, 0.903,
        "Real OpenCV calibration (8/8 tilted boards, RMS = 0.0414 px, k1 = -0.1844) removes barrel distortion; +6 mm height causes +0.163 mm error",
        fontsize=9.8, color="#4B5563",
    )

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(chk)
    ax0.set_title("1. cv2.findChessboardCorners\n8/8 poses • RMS = 0.0414 px", fontsize=9.8, fontweight="bold", color="#1E3A5F", pad=7)
    ax0.set_xticks([]); ax0.set_yticks([])

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(dist, cmap="gray")
    ax1.set_title("2. Standard Lens (Barrel k1 = -0.18)\nCurved strip borders & corner stretch", fontsize=9.8, fontweight="bold", color="#DC2626", pad=7)
    ax1.set_xticks([]); ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#DC2626"); sp.set_linewidth(2.2)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(und, cmap="gray")
    ax2.set_title("3. After cv2.undistort()\nStraight borders restored for metrology", fontsize=9.8, fontweight="bold", color="#059669", pad=7)
    ax2.set_xticks([]); ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#059669"); sp.set_linewidth(2.2)

    # Bottom row: Clean Pinhole Perspective vs Telecentric Orthographic Diagram
    ax_d = fig.add_subplot(gs[1, :])
    ax_d.set_xlim(0, 100); ax_d.set_ylim(0, 34); ax_d.axis("off")

    # Left half: Pinhole Perspective (Z=300 vs Z=294 -> +2.04% magnification!)
    ax_d.add_patch(Rectangle((1.5, 2.0), 46.0, 30.0, facecolor="#FFFFFF", edgecolor="#DC2626", linewidth=1.8))
    ax_d.text(24.5, 29.2, "Standard Perspective Lens (x = f · X / Z)", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#991B1B")
    # Optical center (pinhole)
    px_c, py_c = 24.5, 24.5
    ax_d.plot(px_c, py_c, "o", color="#1E3A5F", markersize=8)
    ax_d.text(px_c + 2.0, py_c, "Lens / Pinhole (WD = 300 mm)", fontsize=7.6, color="#1E3A5F", va="center")
    # Foil plane (Z=300) and raised tablet top (Z=294)
    ax_d.plot([7, 42], [6.5, 6.5], "-", color="#475569", linewidth=2.5)
    ax_d.text(42.5, 6.5, "Foil\n300mm", fontsize=6.9, va="center", color="#475569")
    ax_d.plot([14.5, 34.5], [10.8, 10.8], "-", color="#059669", linewidth=4.5)
    ax_d.text(35.2, 10.8, "Top\n294mm", fontsize=6.9, va="center", color="#059669")
    # Diverging rays from pinhole through tablet top edges -> wider shadow on foil ref!
    ax_d.plot([px_c, 12.2], [py_c, 6.5], "--", color="#DC2626", linewidth=1.4)
    ax_d.plot([px_c, 36.8], [py_c, 6.5], "--", color="#DC2626", linewidth=1.4)
    ax_d.text(24.5, 4.0, "8.00 mm tablet appears 8.163 mm (+0.163 mm / +2.04% error!)", ha="center", fontsize=8.0, fontweight="bold", color="#991B1B")

    # Right half: Telecentric Orthographic (parallel rays -> ZERO height error!)
    ax_d.add_patch(Rectangle((52.5, 2.0), 46.0, 30.0, facecolor="#FFFFFF", edgecolor="#059669", linewidth=1.8))
    ax_d.text(75.5, 29.2, "Telecentric Lens (Near-Orthographic Projection)", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#065F46")
    ax_d.plot([61, 90], [23.8, 23.8], "-", color="#1E3A5F", linewidth=5.0)
    ax_d.text(75.5, 25.4, "Large Telecentric Front Element (≈ ₹5.72 L)", ha="center", fontsize=7.6, color="#1E3A5F")
    ax_d.plot([58, 93], [6.5, 6.5], "-", color="#475569", linewidth=2.5)
    ax_d.text(93.5, 6.5, "Foil\n300mm", fontsize=6.9, va="center", color="#475569")
    ax_d.plot([65.5, 85.5], [10.8, 10.8], "-", color="#059669", linewidth=4.5)
    ax_d.text(86.2, 10.8, "Top\n294mm", fontsize=6.9, va="center", color="#059669")
    # Parallel vertical rays!
    ax_d.plot([65.5, 65.5], [23.8, 6.5], "--", color="#059669", linewidth=1.5)
    ax_d.plot([85.5, 85.5], [23.8, 6.5], "--", color="#059669", linewidth=1.5)
    ax_d.text(75.5, 4.0, "8.00 mm tablet stays 8.000 mm (0.000 mm error regardless of height!)", ha="center", fontsize=8.0, fontweight="bold", color="#065F46")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task8_Image_Formation_Models> python optics_lighting_comparison.py", ""] + text.strip("\n").split("\n")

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
    width = max(1120, max_w + pad_x * 2 + 24)
    height = header_h + pad_y * 2 + line_h * len(lines)

    img = Image.new("RGB", (width, height), "#0F172A")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, header_h], fill="#1E293B")
    for idx, col in enumerate(["#EF4444", "#F59E0B", "#22C55E"]):
        cx = 22 + idx * 22
        draw.ellipse([cx - 6, 14, cx + 6, 26], fill=col)
    draw.text((96, 12), "Windows PowerShell  —  Task8_Image_Formation_Models / optics_lighting_comparison.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 8") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. ") or line.startswith("5. "):
            col = "#FCD34D"
        elif "SELECTED:" in line or "0.00%" in line:
            col = "#4ADE80"
        elif "5623" in line:
            col = "#F87171"
        elif line.startswith("Saved outputs"):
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

    make_dashboard(project_dir, shots_dir / "01_optics_lighting_dashboard.png")
    make_illumination_and_filtering(project_dir, shots_dir / "02_illumination_and_filtering_visual.png")
    make_projection_and_calibration(project_dir, shots_dir / "03_projection_calibration_visual.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 8 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
