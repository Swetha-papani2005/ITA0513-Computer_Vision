"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 7:
  1. screenshots/01_quantization_dashboard.png
  2. screenshots/02_requantized_image_series.png
  3. screenshots/03_false_contouring_and_tradeoff.png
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
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import quantization_comparison as qc


def _load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_dashboard(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    rows = _load_csv(res_dir / "quantization_metrics.csv")
    de_rows = _load_csv(res_dir / "delta_e_colour_shifts.csv")

    fig = plt.figure(figsize=(16.5, 10.8), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[1.0, 1.12, 0.96],
        width_ratios=[1.05, 1.05, 1.0],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 7: Quantization  |  Intensity Resolution Comparison",
        fontsize=18.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure Pharma  •  2 MP (1600 × 1200)  •  30 cracked tablets (8–12 GL)  •  4 strips/s (30 days, 2 TB budget)  •  Synthetic 12-bit master",
        fontsize=9.9, color="#4B5563",
    )

    # --- Row 0: Full Comparison Table ---
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Measured Contrast, Detection Rate, False Contouring, ΔE Colour Shift & Storage per Bit Depth",
        fontsize=11.8, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = [
        "Bit Depth", "Levels", "Step (8-bit)", "Mean Crack GL", "Vanished Px %",
        "Detection %", "Unique G Lvls", "PSNR (dB)", "Strip ΔE", "Raw / Day", "Raw 30d", "PNG 30d",
    ]
    cell_text = [
        [
            r["bit_depth"], r["levels"], str(r["step_8bit_gl"]),
            f"{float(r['mean_contrast_gl']):.2f} GL", f"{float(r['vanished_px_pct']):.1f}%",
            f"{float(r['det_rate_pct']):.1f}%", r["unique_levels_tablet"],
            str(r["psnr_db"]), f"{float(r['mean_delta_e']):.2f}",
            f"{float(r['raw_daily_tb']):.2f} TB", f"{float(r['raw_30d_tb']):.2f} TB",
            f"{float(r['png_30d_tb']):.2f} TB",
        ]
        for r in rows
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.04, 1.0, 0.88],
        colWidths=[0.105, 0.068, 0.088, 0.095, 0.092, 0.085, 0.090, 0.075, 0.068, 0.078, 0.078, 0.078],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.85)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if r == 2 and c in (0, 5, 8):
                cell.set_facecolor("#DCFCE7")
                cell.set_text_props(fontweight="bold", color="#166534")
            if r == 4 and c in (4, 6, 8):
                cell.set_facecolor("#FEF3C7")
                cell.set_text_props(fontweight="bold", color="#92400E")
            if r == 5 and c in (4, 5, 6, 8):
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#991B1B")

    # --- Row 1, Col 0: Vanished Crack Pixels & Detection Rate ---
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.set_facecolor("#FFFFFF")
    short = ["12-bit", "8-bit", "6-bit", "5-bit", "4-bit"]
    x = np.arange(len(short))
    van = [float(r["vanished_px_pct"]) for r in rows]
    det = [float(r["det_rate_pct"]) for r in rows]
    w = 0.36
    b1 = ax_c.bar(x - w / 2, det, w, label="Detection rate (%)", color="#059669", zorder=3)
    b2 = ax_c.bar(x + w / 2, van, w, label="Vanished crack px (%)", color="#DC2626", zorder=3)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short, fontsize=9.0, fontweight="bold")
    ax_c.set_ylim(0, 134)
    ax_c.set_ylabel("Percentage (%)", fontsize=9.0, color="#374151")
    ax_c.set_title("Crack Detection vs Vanished Pixels", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_c.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for bar in b1:
        ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#166534")
    for bar in b2:
        ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#991B1B")
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_c.spines[sp].set_visible(False)

    # --- Row 1, Col 1: Unique Green Levels (False Contouring) ---
    ax_u = fig.add_subplot(gs[1, 1])
    ax_u.set_facecolor("#FFFFFF")
    uniqs = [int(r["unique_levels_tablet"]) for r in rows]
    bu = ax_u.bar(short, uniqs, color=["#1E3A5F", "#059669", "#2563EB", "#F59E0B", "#DC2626"], width=0.55, zorder=3)
    ax_u.set_yscale("log")
    ax_u.set_ylim(4, 3200)
    ax_u.set_ylabel("Unique Green Levels (log scale)", fontsize=9.0, color="#374151")
    ax_u.set_title("Smooth Tablet Levels (False Contouring)", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_u.grid(axis="y", which="both", color="#E5E7EB", linewidth=0.6, zorder=0)
    for b, v in zip(bu, uniqs):
        ax_u.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1F2937")
    for sp in ["top", "right"]:
        ax_u.spines[sp].set_visible(False)

    # --- Row 1, Col 2: ΔE Colour Shift by Tablet Colour ---
    ax_de = fig.add_subplot(gs[1, 2])
    ax_de.set_facecolor("#FFFFFF")
    w2 = 0.25
    de_w = [float(d["deltaE_white"]) for d in de_rows]
    de_y = [float(d["deltaE_yellow"]) for d in de_rows]
    de_p = [float(d["deltaE_pink"]) for d in de_rows]
    ax_de.bar(x - w2, de_w, w2, label="White", color="#64748B", zorder=3)
    ax_de.bar(x, de_y, w2, label="Yellow", color="#EAB308", zorder=3)
    ax_de.bar(x + w2, de_p, w2, label="Pink", color="#EC4899", zorder=3)
    ax_de.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Visible ΔE ≈ 2")
    ax_de.set_xticks(x)
    ax_de.set_xticklabels(short, fontsize=8.8, fontweight="bold")
    ax_de.set_ylim(0, 6.8)
    ax_de.set_ylabel("Mean ΔE (CIE L*a*b*)", fontsize=9.0, color="#374151")
    ax_de.set_title("Colour Shift (ΔE vs 8-bit Reference)", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_de.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    ax_de.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_de.spines[sp].set_visible(False)

    # --- Row 2, Col 0-1: 30-Day Storage (Raw Packed vs Lossless PNG vs 2 TB Limit) ---
    ax_st = fig.add_subplot(gs[2, :2])
    ax_st.set_facecolor("#FFFFFF")
    raw30 = [float(r["raw_30d_tb"]) for r in rows]
    png30 = [float(r["png_30d_tb"]) for r in rows]
    b_r = ax_st.bar(x - w / 2, raw30, w, label="Packed Raw 30-day (TB)", color="#1E3A5F", zorder=3)
    b_p = ax_st.bar(x + w / 2, png30, w, label="Lossless PNG 30-day (TB)", color="#2563EB", zorder=3)
    ax_st.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Edge PC Storage Budget (2 TB)")
    ax_st.set_yscale("log")
    ax_st.set_ylim(1.0, 260)
    ax_st.set_xticks(x)
    ax_st.set_xticklabels(short, fontsize=9.6, fontweight="bold")
    ax_st.set_ylabel("30-Day Storage (TB, log scale)", fontsize=9.2, color="#374151")
    ax_st.set_title("30-Day Storage at 4 Strips/s (Even 5-bit Lossless PNG = 3.47 TB > 2 TB!)", fontsize=11.2, fontweight="bold", color="#1F2937", loc="left", pad=9)
    ax_st.grid(axis="y", which="both", color="#E5E7EB", linewidth=0.6, zorder=0)
    for bar in b_r:
        v = bar.get_height()
        ax_st.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.1f}T", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1F2937")
    for bar in b_p:
        v = bar.get_height()
        ax_st.text(bar.get_x() + bar.get_width() / 2, v * 1.15, f"{v:.1f}T", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1D4ED8")
    ax_st.legend(loc="upper right", ncol=3, fontsize=7.8, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_st.spines[sp].set_visible(False)

    # --- Row 2, Col 2: Decision Summary Card ---
    ax_card = fig.add_subplot(gs[2, 2])
    ax_card.axis("off")
    ax_card.add_patch(
        plt.Rectangle((0.0, 0.02), 1.0, 0.94, facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0, transform=ax_card.transAxes)
    )
    ax_card.text(0.06, 0.84, "JUSTIFIED CHOICE", fontsize=10.5, fontweight="bold", color="#065F46", transform=ax_card.transAxes)
    ax_card.text(0.06, 0.67, "8-bit (uint8) Standard\n(+ 12-bit raw HDR capture)", fontsize=12.0, fontweight="bold", color="#111827", transform=ax_card.transAxes)
    ax_card.text(
        0.06, 0.14,
        "• 8-bit keeps 8–12 GL cracks intact (ΔE = 0.00)\n"
        "• 12-bit adds HDR glare headroom before scaling\n"
        "• 5-bit FAILS audit (24.2% px lost, 3.47 TB PNG)\n"
        "• 4-bit FAILS severely (53.3% det, ΔE = 4.34)",
        fontsize=8.7, color="#1F2937", transform=ax_card.transAxes, linespacing=1.55,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_requantized_series(project_dir: Path, out_path: Path) -> None:
    qo = project_dir / "quantized_output"
    files = [
        ("12-bit → display\n(4096 levels)", "strip_12bit_display_convertScaleAbs.png", "#1E3A5F"),
        ("8-bit (uint8)\n(256 levels) [SELECT]", "strip_8bit.png", "#059669"),
        ("6-bit (step=4)\n(64 levels)", "strip_6bit.png", "#2563EB"),
        ("5-bit (step=8)\n(32 levels)", "strip_5bit.png", "#D97706"),
        ("4-bit (step=16)\n(16 levels)", "strip_4bit.png", "#DC2626"),
    ]

    # Tablet positions matching build_12bit_master_strip()
    cw_x, cw_y, r = 800 - 230, 600 - 175, 92   # cracked white tablet (10 GL crack)
    sw_x, sw_y = 800 + 230, 600 - 175         # smooth white tablet (false contouring!)

    fig, axes = plt.subplots(
        3, 5, figsize=(16.5, 9.8), dpi=170,
        gridspec_kw={"hspace": 0.24, "wspace": 0.08, "left": 0.08, "right": 0.98, "top": 0.85, "bottom": 0.04},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(
        0.08, 0.940,
        "Re-Quantized Blister-Strip Series: 12-bit → 8-bit → 6-bit → 5-bit → 4-bit",
        fontsize=17.0, fontweight="bold", color="#111827",
    )
    fig.text(
        0.08, 0.908,
        "Notice false-contouring stair-steps growing on the smooth domed coating (Row 2) and the 10-GL crack breaking up (Row 3)",
        fontsize=9.9, color="#4B5563",
    )

    row_labels = [
        "Full Strip\n(2 MP)",
        "Smooth White\nTablet (Banding)",
        "10-GL Cracked\nTablet (Zoom)",
    ]
    for j, (title, fname, col) in enumerate(files):
        rgb = cv2.cvtColor(cv2.imread(str(qo / fname)), cv2.COLOR_BGR2RGB)
        # Row 0: Full blister strip
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(title, fontsize=9.5, fontweight="bold", color=col, pad=7)

        # Row 1: Smooth white tablet (shows false contouring)
        smooth_crop = rgb[sw_y - r : sw_y + r, sw_x - r : sw_x + r]
        axes[1, j].imshow(smooth_crop)

        # Row 2: Cracked white tablet zoomed slightly more tightly around center 10-GL crack
        crack_crop = rgb[cw_y - 68 : cw_y + 68, cw_x - 68 : cw_x + 68]
        # Contrast-boost slightly ONLY? No! Keep TRUE pixel values so viewer sees honest visibility!
        axes[2, j].imshow(crack_crop)

        for i in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if j == 0:
                axes[i, j].set_ylabel(row_labels[i], fontsize=10.0, fontweight="bold", color="#1E3A5F", labelpad=9)
            for sp in axes[i, j].spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_false_contouring_and_tradeoff(project_dir: Path, out_path: Path) -> None:
    qo = project_dir / "quantized_output"
    res_dir = project_dir / "results"
    tradeoff = _load_csv(res_dir / "spatial_vs_quantization_tradeoff.csv")

    fig = plt.figure(figsize=(15.8, 9.5), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.1, 0.95],
        hspace=0.38, wspace=0.22, left=0.06, right=0.96, top=0.86, bottom=0.08,
    )

    fig.text(
        0.06, 0.938,
        "False-Contouring Profiles, Crack Cross-Section & Storage Trade-Off",
        fontsize=16.5, fontweight="bold", color="#111827",
    )
    fig.text(
        0.06, 0.905,
        "Horizontal intensity profiles across the 10-GL crack tablet (left) & smooth coating (right) reveal stair-step quantization",
        fontsize=9.9, color="#4B5563",
    )

    cw_x, cw_y = 800 - 230, 600 - 175
    sw_x, sw_y = 800 + 230, 600 - 175
    raw_12 = cv2.imread(str(qo / "strip_12bit_raw_uint16.png"), cv2.IMREAD_UNCHANGED)
    im_8 = cv2.imread(str(qo / "strip_8bit.png"))
    im_6 = cv2.imread(str(qo / "strip_6bit.png"))
    im_5 = cv2.imread(str(qo / "strip_5bit.png"))
    im_4 = cv2.imread(str(qo / "strip_4bit.png"))

    series = [
        ("12-bit (÷16)", raw_12[:, :, 1].astype(np.float32) / 16.0, "#1E3A5F", 1.8, "-"),
        ("8-bit",        im_8[:, :, 1].astype(np.float32),          "#059669", 1.5, "-"),
        ("6-bit",        im_6[:, :, 1].astype(np.float32),          "#2563EB", 1.4, "--"),
        ("5-bit",        im_5[:, :, 1].astype(np.float32),          "#D97706", 1.6, "-"),
        ("4-bit",        im_4[:, :, 1].astype(np.float32),          "#DC2626", 1.8, "-"),
    ]

    # Top-left: Crack cross-section
    ax_cr = fig.add_subplot(gs[0, 0])
    ax_cr.set_facecolor("#FFFFFF")
    xs = np.arange(-28, 29)
    for lbl, ch, col, lw, ls in series:
        prof = ch[cw_y, cw_x - 28 : cw_x + 29]
        ax_cr.plot(xs, prof, label=lbl, color=col, linewidth=lw, linestyle=ls, alpha=0.92)
    ax_cr.set_title("1-D Profile Across 10-GL Crack (Green Channel)", fontsize=11.0, fontweight="bold", color="#1F2937", pad=8)
    ax_cr.set_xlabel("Offset from crack center (pixels)", fontsize=9.2)
    ax_cr.set_ylabel("Intensity (8-bit equiv. GL)", fontsize=9.2)
    ax_cr.grid(color="#E5E7EB", linewidth=0.7)
    ax_cr.legend(fontsize=8.0, loc="lower left", ncol=2, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_cr.spines[sp].set_visible(False)

    # Top-right: Smooth domed coating profile (false contouring stair steps!)
    ax_sm = fig.add_subplot(gs[0, 1])
    ax_sm.set_facecolor("#FFFFFF")
    xs_s = np.arange(-70, 71)
    for lbl, ch, col, lw, ls in series:
        prof = ch[sw_y, sw_x - 70 : sw_x + 71]
        ax_sm.plot(xs_s, prof, label=lbl, color=col, linewidth=lw, linestyle=ls, alpha=0.92)
    ax_sm.set_title("Smooth Domed Tablet Profile — False Contouring Steps!", fontsize=11.0, fontweight="bold", color="#1F2937", pad=8)
    ax_sm.set_xlabel("Position across tablet face (pixels)", fontsize=9.2)
    ax_sm.set_ylabel("Intensity (8-bit equiv. GL)", fontsize=9.2)
    ax_sm.grid(color="#E5E7EB", linewidth=0.7)
    ax_sm.legend(fontsize=8.0, loc="lower center", ncol=3, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_sm.spines[sp].set_visible(False)

    # Bottom: Spatial Sampling vs Intensity Quantization table + HDR vs INT8 box
    ax_tb = fig.add_subplot(gs[1, 0])
    ax_tb.axis("off")
    ax_tb.set_title("Spatial Sampling vs Intensity Quantization (Fixed 2 TB Budget)", fontsize=11.0, fontweight="bold", color="#1F2937", loc="left", pad=8)
    tcols = ["Config", "MB/frm", "Raw 30d", "px/0.4mm", "Verdict"]
    tvals = [[r["config"], f"{float(r['packed_MB_frm']):.2f}", f"{float(r['raw_30d_TB']):.1f} TB", f"{float(r['crack_px']):.2f}", r["verdict"]] for r in tradeoff]
    ttbl = ax_tb.table(cellText=tvals, colLabels=tcols, cellLoc="center", bbox=[0.0, 0.04, 1.0, 0.88], colWidths=[0.33, 0.12, 0.14, 0.15, 0.26])
    ttbl.auto_set_font_size(False)
    ttbl.set_fontsize(8.0)
    for (r, c), cell in ttbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#DCFCE7" if r == 2 else ("#FFFFFF" if r % 2 == 1 else "#F9FAFB"))
            if r == 2:
                cell.set_text_props(fontweight="bold", color="#166534")

    ax_note = fig.add_subplot(gs[1, 1])
    ax_note.axis("off")
    ax_note.set_title("Image Bit Depth vs Model Precision (Key Distinction)", fontsize=11.0, fontweight="bold", color="#1F2937", loc="left", pad=8)
    ax_note.add_patch(plt.Rectangle((0.0, 0.50), 1.0, 0.42, facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.8, transform=ax_note.transAxes))
    ax_note.text(0.04, 0.81, "Image Bit Depth (Sensor / HDR Acquisition)", fontsize=9.8, fontweight="bold", color="#1D4ED8", transform=ax_note.transAxes)
    ax_note.text(
        0.04, 0.56,
        "Controls how finely scene light is quantized (8-bit = 256 vs 12-bit = 4096 levels).\n"
        "HDR / 12-bit prevents foil glare clipping & preserves subtle 8–12 GL tablet cracks.",
        fontsize=8.3, color="#1F2937", transform=ax_note.transAxes, linespacing=1.45,
    )
    ax_note.add_patch(plt.Rectangle((0.0, 0.02), 1.0, 0.42, facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.8, transform=ax_note.transAxes))
    ax_note.text(0.04, 0.33, "Model Precision (INT8 Neural Quantization on Edge CPU)", fontsize=9.8, fontweight="bold", color="#B45309", transform=ax_note.transAxes)
    ax_note.text(
        0.04, 0.08,
        "Compresses neural network weights & activations (FP32 → INT8) for fast CPU inference.\n"
        "Does NOT change raw sensor bit depth — an INT8 model can still inspect 8/12-bit images!",
        fontsize=8.3, color="#1F2937", transform=ax_note.transAxes, linespacing=1.45,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task7_Quantization_Intensity_Resolution> python quantization_comparison.py", ""] + text.strip("\n").split("\n")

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
    draw.text((96, 12), "Windows PowerShell  —  Task7_Quantization_Intensity_Resolution / quantization_comparison.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 7") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. "):
            col = "#FCD34D"
        elif "SELECTED:" in line or "SELECT " in line:
            col = "#4ADE80"
        elif "NOT SUITABLE" in line or "Reject" in line or "53.3%" in line:
            col = "#F87171"
        elif line.startswith("Saved quantized"):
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

    make_dashboard(project_dir, shots_dir / "01_quantization_dashboard.png")
    make_requantized_series(project_dir, shots_dir / "02_requantized_image_series.png")
    make_false_contouring_and_tradeoff(project_dir, shots_dir / "03_false_contouring_and_tradeoff.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 7 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
