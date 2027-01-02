"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 10:
  1. screenshots/01_task10_adaptation_dashboard.png
  2. screenshots/02_strategy_visual_comparison.png
  3. screenshots/03_decision_matrix_and_architecture.png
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


def _load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_dashboard(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    s_rows = _load_csv(res_dir / "strategy_metrics.csv")
    b_rows = _load_csv(res_dir / "blur_calculations_0p8ms.csv")

    fig = plt.figure(figsize=(16.5, 10.8), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[0.96, 1.14, 0.96],
        width_ratios=[1.12, 1.05, 1.02],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 10: Re-apply & Adapt Imaging Front-End  |  0.1 mm, 0.8 m/s & Dual-Mode",
        fontsize=17.8, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure New Spec  •  Defect: 0.1 mm (4× finer)  •  Speed: 0.8 m/s (2× faster, 8.89 fps)  •  Variable daylight  •  Reflected + back-lit transmission",
        fontsize=9.8, color="#4B5563",
    )

    # --- Row 0: Full Strategy Comparison Table ---
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Comparison of Task 9 Baseline vs Adaptation Strategies A, B, and C",
        fontsize=11.8, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = ["Strategy", "Decision", "px / 0.1 mm", "Blur (mm)", "Surface %", "Trans-Only %", "Combined %", "Daylight Clip", "MB/s", "Latency", "Est. Cost"]
    cell_text = [
        [
            r["strategy"], r["decision"], f"{float(r['px_per_0p1mm']):.2f}", f"{float(r['blur_mm']):.3f}",
            f"{float(r['surface_det_pct']):.1f}%", f"{float(r['trans_det_pct']):.1f}%",
            f"{float(r['combined_det_pct']):.1f}%", f"{int(r['daylight_clip_px']):,} px",
            f"{float(r['data_rate_MB_s']):.1f}", f"{float(r['est_latency_ms']):.1f} ms",
            f"₹{int(r['est_cost_inr']):,}",
        ]
        for r in s_rows
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.06, 1.0, 0.86],
        colWidths=[0.22, 0.08, 0.08, 0.075, 0.075, 0.09, 0.08, 0.09, 0.065, 0.075, 0.075],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.85)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#ECFDF5" if r == 4 else ("#FFFFFF" if r % 2 == 1 else "#F9FAFB"))
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold" if r == 4 else "normal", color="#065F46" if r == 4 else "#111827")
            if c == 5 and r in (1, 2, 3):
                cell.set_facecolor("#FEE2E2"); cell.set_text_props(fontweight="bold", color="#991B1B")
            if c == 6 and r == 4:
                cell.set_facecolor("#DCFCE7"); cell.set_text_props(fontweight="bold", color="#166534")
            if c == 7 and r in (1, 2):
                cell.set_facecolor("#FEF3C7"); cell.set_text_props(fontweight="bold", color="#92400E")

    # --- Row 1, Col 0-1: Surface vs Transmission-Only Detection ---
    ax_det = fig.add_subplot(gs[1, :2])
    ax_det.set_facecolor("#FFFFFF")
    short = ["Task 9\nUnchanged", "A. Retain\n+ ROI", "B. Modify\n(12 MP+Hood)", "C. Redesign\n(Dual+4k) ✓"]
    x = np.arange(4)
    w = 0.25
    surf = [float(r["surface_det_pct"]) for r in s_rows]
    trans = [float(r["trans_det_pct"]) for r in s_rows]
    comb = [float(r["combined_det_pct"]) for r in s_rows]
    b1 = ax_det.bar(x - w, surf, w, label="Surface 0.1 mm Defects (16)", color="#2563EB", zorder=3)
    b2 = ax_det.bar(x, trans, w, label="Transmission-Only Defects (16)", color="#F59E0B", zorder=3)
    b3 = ax_det.bar(x + w, comb, w, label="Combined (32)", color="#059669", zorder=3)
    ax_det.set_xticks(x)
    ax_det.set_xticklabels(short, fontsize=9.2, fontweight="bold")
    ax_det.set_ylim(0, 126)
    ax_det.set_ylabel("Detection Rate (%)", fontsize=9.4, color="#374151")
    ax_det.set_title("0.1 mm Defect Detection: Surface vs Transmission-Only", fontsize=11.4, fontweight="bold", color="#1F2937", loc="left", pad=9)
    ax_det.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for grp in [b1, b2, b3]:
        for bar in grp:
            v = bar.get_height()
            ax_det.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1F2937")
    ax_det.legend(loc="upper center", ncol=3, fontsize=7.9, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_det.spines[sp].set_visible(False)

    # --- Row 1, Col 2: Sampling Adequacy (px / 0.1 mm) vs Nyquist ---
    ax_nyq = fig.add_subplot(gs[1, 2])
    ax_nyq.set_facecolor("#FFFFFF")
    pxv = [float(r["px_per_0p1mm"]) for r in s_rows]
    bn = ax_nyq.bar(["T9", "A", "B", "C ✓"], pxv, color=["#94A3B8", "#F59E0B", "#2563EB", "#059669"], width=0.52, zorder=3)
    ax_nyq.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Nyquist min (2 px)")
    ax_nyq.axhline(3.0, color="#059669", linestyle=":", linewidth=1.4, label="Preferred (3+ px)")
    ax_nyq.set_ylim(0, 4.4)
    ax_nyq.set_ylabel("Pixels per 0.1 mm defect", fontsize=9.0, color="#374151")
    ax_nyq.set_title("Sampling for 0.1 mm Defects", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_nyq.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bn, pxv):
        ax_nyq.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f} px", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")
    ax_nyq.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_nyq.spines[sp].set_visible(False)

    # --- Row 2, Col 0: Motion Blur at 0.8 m/s ---
    ax_bl = fig.add_subplot(gs[2, 0])
    ax_bl.set_facecolor("#FFFFFF")
    exps = [f"{r['exposure_us']} µs" for r in b_rows]
    blurs = [float(r["blur_at_0p8_m_s_mm"]) for r in b_rows]
    bb = ax_bl.bar(exps, blurs, color=["#DC2626", "#F59E0B", "#059669", "#1E3A5F"], width=0.52, zorder=3)
    ax_bl.axhline(0.025, color="#059669", linestyle="--", linewidth=1.3, label="Target ≤ 0.025 mm")
    ax_bl.set_ylim(0, 0.102)
    ax_bl.set_ylabel("Motion Blur (mm)", fontsize=9.0, color="#374151")
    ax_bl.set_title("Motion Blur @ 0.8 m/s", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_bl.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bb, blurs):
        if 0.018 <= v <= 0.024:
            ax_bl.text(b.get_x() + b.get_width() / 2, v * 0.55, f"{v:.3f}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        else:
            ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1F2937")
    ax_bl.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_bl.spines[sp].set_visible(False)

    # --- Row 2, Col 1: Data Rate vs 1 Gbps GigE Limit ---
    ax_dr = fig.add_subplot(gs[2, 1])
    ax_dr.set_facecolor("#FFFFFF")
    rates = [float(r["data_rate_MB_s"]) for r in s_rows]
    bdr = ax_dr.bar(["T9", "A", "B", "C ✓"], rates, color=["#64748B", "#059669", "#F59E0B", "#DC2626"], width=0.52, zorder=3)
    ax_dr.axhline(110.0, color="#DC2626", linestyle="--", linewidth=1.4, label="1 Gbps GigE (~110 MB/s)")
    ax_dr.set_ylim(0, 235)
    ax_dr.set_ylabel("Data Rate (MB/s)", fontsize=9.0, color="#374151")
    ax_dr.set_title("Data Rate vs 1 Gbps GigE", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_dr.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bdr, rates):
        ax_dr.text(b.get_x() + b.get_width() / 2, v + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F2937")
    ax_dr.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_dr.spines[sp].set_visible(False)

    # --- Row 2, Col 2: REDESIGN Decision Card ---
    ax_card = fig.add_subplot(gs[2, 2])
    ax_card.axis("off")
    ax_card.add_patch(plt.Rectangle((0.0, 0.02), 1.0, 0.94, facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0, transform=ax_card.transAxes))
    ax_card.text(0.06, 0.84, "ADAPTATION DECISION", fontsize=10.2, fontweight="bold", color="#065F46", transform=ax_card.transAxes)
    ax_card.text(0.06, 0.67, "REDESIGN (Strategy C)\nDual-Side + Enclosed Hood", fontsize=11.6, fontweight="bold", color="#111827", transform=ax_card.transAxes)
    ax_card.text(
        0.06, 0.12,
        "• 100% combined detection (surface + trans-only)\n"
        "• 4k line-scan: 27,307 Hz, 3.41 px / 0.1 mm\n"
        "• Upgrade link to 5GigE/10GigE (184.8 MB/s)\n"
        "• Fails if pack has 100% opaque foil/carton back",
        fontsize=8.1, color="#1F2937", transform=ax_card.transAxes, linespacing=1.52,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_visual_comparison(project_dir: Path, out_path: Path) -> None:
    od = project_dir / "outputs"
    im_t9 = cv2.imread(str(od / "t9_unchanged_refl.png"), cv2.IMREAD_GRAYSCALE)
    im_a = cv2.imread(str(od / "strat_a_retain_roi_refl.png"), cv2.IMREAD_GRAYSCALE)
    im_b = cv2.imread(str(od / "strat_b_12mp_hood_refl.png"), cv2.IMREAD_GRAYSCALE)
    im_c_tr = cv2.imread(str(od / "strat_c_dual_trans.png"), cv2.IMREAD_GRAYSCALE)

    fig, axes = plt.subplots(
        2, 4, figsize=(16.4, 8.2), dpi=165,
        gridspec_kw={"hspace": 0.28, "wspace": 0.08, "left": 0.06, "right": 0.985, "top": 0.84, "bottom": 0.06},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(0.06, 0.935, "Simulated Inspection Views: Task 9 Baseline vs Strategies A, B, and C",
             fontsize=16.6, fontweight="bold", color="#111827")
    fig.text(0.06, 0.896, "Top: full inspection band (notice daylight leak in T9 & A!)  •  Bottom: zoomed region containing both surface & transmission-only 0.1 mm defects",
             fontsize=9.6, color="#4B5563")

    specs = [
        (im_t9,   "Task 9 Unchanged\n(2 MP, 100 µs, No Hood)", "#94A3B8", "Blur 0.08mm • Daylight clip • 46.9%"),
        (im_a,    "A. Retain + ROI\n(2 MP, 25 µs, No Hood)",  "#D97706", "1.33 px • Daylight clip • 40.6%"),
        (im_b,    "B. Modify (12 MP)\n(Enclosed, Reflected)",   "#2563EB", "3.33 px • Surface 100% / Trans 0%"),
        (im_c_tr, "C. Redesign (Dual)\n(4k Back-Lit Trans.) ✓","#059669", "3.41 px • BOTH 100% detected!"),
    ]
    for j, (im, title, col, foot) in enumerate(specs):
        axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(title, fontsize=9.6, fontweight="bold", color=col, pad=7)
        for sp in axes[0, j].spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.1)

        # Zoom tightly on same physical patch around 1 surface (y=240) + 1 trans-only (y=360) defect near x=680
        h, w = im.shape
        x0, x1 = int(w * 0.25), int(w * 0.42)
        y0, y1 = int(h * 0.17), int(h * 0.43)
        axes[1, j].imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[1, j].set_xlabel(foot, fontsize=8.0, fontweight="bold", color=col, labelpad=5)
        for sp in axes[1, j].spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(2.1)

        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])

    axes[0, 0].set_ylabel("Full Band\n(60 × 30 mm)", fontsize=9.8, fontweight="bold", color="#1E3A5F", labelpad=8)
    axes[1, 0].set_ylabel("Zoomed\n0.1 mm Defects", fontsize=9.8, fontweight="bold", color="#1E3A5F", labelpad=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def make_decision_matrix_and_arch(project_dir: Path, out_path: Path) -> None:
    fig = plt.figure(figsize=(16.0, 8.8), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.15, 0.95], hspace=0.28, left=0.04, right=0.96, top=0.87, bottom=0.05)

    fig.text(0.04, 0.938, "Task 10: RETAIN / MODIFY / REDESIGN Matrix & Dual-Side Architecture",
             fontsize=16.5, fontweight="bold", color="#111827")
    fig.text(0.04, 0.904, "Mapping every Task 9 component to the new 0.1 mm, 0.8 m/s, variable daylight & dual-mode requirements",
             fontsize=9.8, color="#4B5563")

    # Top: Component decision table
    ax_t = fig.add_subplot(gs[0]); ax_t.axis("off")
    cols = ["Task 9 Component", "Status", "Why (Changed Constraint)", "Task 10 Adapted Spec"]
    rows = [
        ["Reflected 2 MP camera",      "RETAIN",   "Adequate for macro front-side layout & colour",     "Keep Basler 2 MP GigE + dome for front checks"],
        ["LED dome strobe driver",     "MODIFY",   "0.1 ms = 0.08 mm blur @ 0.8 m/s (smears 0.1 mm!)", "Shorten strobe to <= 25 us (0.02 mm blur)"],
        ["Quantization (8-bit)",       "MODIFY",   "Internal/low-contrast voids need wider DR",         "Upgrade transmission side to 10/12-bit"],
        ["Open-air lighting",          "REDESIGN", "Daylight leaks -> 46,340 clipped pixels",           "Light-tight enclosed hood blocking ambient light"],
        ["Single-side reflection",     "REDESIGN", "0% detection on transmission-only defects",         "Add back-lit transmission 4k line-scan (27.3 kHz)"],
        ["1 Gbps GigE + 2 TB edge PC", "REDESIGN", "184.8 MB/s exceeds 1 Gbps GigE (~110 MB/s)",        "Upgrade to 5GigE/10GigE + expanded NVMe/RAID"],
        ["Calibration (Task 8)",       "MODIFY",   "New dual-side geometry requires co-registration",   "Re-calibrate both cameras + encoder sync"],
        ["Three-level CV pipeline",    "MODIFY",   "Fewer samples for new defect types",                "Fuse dual streams + audit-ready few-shot gate"],
    ]
    tbl = ax_t.table(cellText=rows, colLabels=cols, cellLoc="center", bbox=[0.0, 0.0, 1.0, 0.96], colWidths=[0.22, 0.11, 0.34, 0.33])
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB"); cell.set_linewidth(0.85)
        if r == 0:
            cell.set_facecolor("#1E3A5F"); cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if c in (0, 2, 3): cell.set_text_props(ha="left")
            if c == 1:
                st = cell.get_text().get_text()
                bg, fg = ("#DCFCE7", "#166534") if st == "RETAIN" else (("#FEF3C7", "#92400E") if st == "MODIFY" else ("#FEE2E2", "#991B1B"))
                cell.set_facecolor(bg); cell.set_text_props(fontweight="bold", color=fg)

    # Bottom: Dual-Side Strategy C Architecture Diagram
    ax_a = fig.add_subplot(gs[1]); ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 34); ax_a.axis("off")
    ax_a.add_patch(FancyBboxPatch((2.0, 4.0), 66.0, 27.5, boxstyle="round,pad=0.6,rounding_size=1.2",
                                  facecolor="#E2E8F0", edgecolor="#334155", linewidth=2.2, linestyle="--"))
    ax_a.text(35.0, 29.8, "Light-Tight Enclosed Inspection Hood (Blocks Variable Daylight)", ha="center", va="center",
              fontsize=9.6, fontweight="bold", color="#1E293B")

    # Top camera: Reflected 2 MP
    ax_a.add_patch(FancyBboxPatch((7.0, 20.0), 23.0, 7.2, boxstyle="round,pad=0.4,rounding_size=0.9", facecolor="#DBEAFE", edgecolor="#1D4ED8", linewidth=1.9))
    ax_a.text(18.5, 23.6, "Reflected 2 MP Area-Scan\nLED Dome (25 µs strobe)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1E3A8A")

    # Strip / Conveyor in middle
    ax_a.add_patch(FancyBboxPatch((6.0, 13.8), 58.0, 3.6, boxstyle="round,pad=0.2,rounding_size=0.5", facecolor="#FEF3C7", edgecolor="#B45309", linewidth=1.6))
    ax_a.text(35.0, 15.6, "Translucent Strip  @  0.8 m/s  (Rotary Encoder Sync  →  8.89 fps / 27.3 kHz)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E")

    # Bottom: Back-lit transmission 4k line-scan + LED bar
    ax_a.add_patch(FancyBboxPatch((38.0, 20.0), 25.0, 7.2, boxstyle="round,pad=0.4,rounding_size=0.9", facecolor="#DCFCE7", edgecolor="#15803D", linewidth=1.9))
    ax_a.text(50.5, 23.6, "4k Transmission Line-Scan\n4096 px, 12-bit, 27.3 kHz", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#166534")

    ax_a.add_patch(FancyBboxPatch((38.0, 6.2), 25.0, 5.2, boxstyle="round,pad=0.3,rounding_size=0.8", facecolor="#FCE7F3", edgecolor="#BE185D", linewidth=1.6))
    ax_a.text(50.5, 8.8, "High-Intensity LED Backlight\n(Transmission Illumination)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#9D174D")

    ax_a.add_patch(FancyArrowPatch((18.5, 20.0), (18.5, 17.5), arrowstyle="-|>,head_length=5,head_width=3.5", color="#1D4ED8", linewidth=1.8))
    ax_a.add_patch(FancyArrowPatch((50.5, 11.5), (50.5, 13.7), arrowstyle="-|>,head_length=5,head_width=3.5", color="#BE185D", linewidth=1.8))
    ax_a.add_patch(FancyArrowPatch((50.5, 17.5), (50.5, 19.9), arrowstyle="-|>,head_length=5,head_width=3.5", color="#15803D", linewidth=1.8))

    # Right side: Edge PC + Fusion + Audit Gate
    ax_a.add_patch(FancyBboxPatch((72.5, 11.5), 25.0, 14.5, boxstyle="round,pad=0.5,rounding_size=1.0", facecolor="#ECFDF5", edgecolor="#059669", linewidth=2.0))
    ax_a.text(85.0, 22.0, "5GigE / 10GigE Edge PC\n(Dual-Stream Fusion)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065F46")
    ax_a.text(85.0, 16.0, "184.8 MB/s • ≤ 300 ms\nClassical CV + Few-Shot\n(human audit for new defects)", ha="center", va="center", fontsize=7.6, color="#1F2937")
    ax_a.add_patch(FancyArrowPatch((68.2, 18.8), (72.3, 18.8), arrowstyle="-|>,head_length=6,head_width=4", color="#334155", linewidth=2.0))

    ax_a.text(50.0, 1.3, "Limit Condition: Strategy C becomes unsuitable if packs switch to 100% opaque double-sided foil/carton backing (blocks back-lit transmission).",
              ha="center", va="center", fontsize=8.3, fontweight="bold", color="#991B1B")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task10_Adapt_Imaging_Frontend> python adaptation_comparison.py", ""] + text.strip("\n").split("\n")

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
    draw.text((96, 12), "Windows PowerShell  —  Task10_Adapt_Imaging_Frontend / adaptation_comparison.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 10") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. "):
            col = "#FCD34D"
        elif "100.0% 100.0%" in line or "PASS" in line:
            col = "#4ADE80"
        elif "FAIL" in line or "NOT suitable" in line:
            col = "#F87171"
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

    make_dashboard(project_dir, shots_dir / "01_task10_adaptation_dashboard.png")
    make_visual_comparison(project_dir, shots_dir / "02_strategy_visual_comparison.png")
    make_decision_matrix_and_arch(project_dir, shots_dir / "03_decision_matrix_and_architecture.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 10 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
