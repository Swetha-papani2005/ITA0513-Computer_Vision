"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 9:
  1. screenshots/01_system_comparison_dashboard.png
  2. screenshots/02_end_to_end_block_diagram.png
  3. screenshots/03_simulated_configurations_visual.png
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
    summary = _load_csv(res_dir / "system_comparison_summary.csv")
    conds = _load_csv(res_dir / "condition_accuracy.csv")

    fig = plt.figure(figsize=(16.5, 10.8), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[0.95, 1.15, 1.0],
        width_ratios=[1.12, 1.08, 1.0],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 9: Integrated System  |  Complete Front-End Configurations",
        fontsize=18.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure Pharma  •  75 held-out test strips (5 classes × 5 conditions)  •  Budget: ₹2,00,000  •  Limits: ≤ 0.5% escape, ≤ 600 ms, ≤ 2 TB",
        fontsize=9.9, color="#4B5563",
    )

    # --- Row 0: Complete Comparison Table ---
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Measured Comparison of Configurations A, B, and C (+ Option D Smart AI Camera Cost)",
        fontsize=11.8, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = ["Configuration", "All Acc.", "Clean-Only", "Difficult", "Escape %", "Latency", "Est. Cost (₹)", "Budget", "30d Storage"]
    labels_map = {
        "A_Budget": "A. Budget (0.3 MP USB rolling)",
        "B_Balanced": "B. Balanced (2 MP GigE strobe) ✓",
        "C_Premium": "C. Premium (6 MP telecentric 12b)",
    }
    cell_text = [
        [
            labels_map[s["config"]],
            f"{float(s['acc_all_pct']):.1f}%",
            f"{float(s['acc_clean_pct']):.1f}%",
            f"{float(s['acc_difficult_pct']):.1f}%",
            f"{float(s['escape_rate_pct']):.2f}%",
            f"{float(s['avg_latency_ms']):.1f} ms",
            f"₹{int(s['cost_inr']):,}",
            s["fits_2L_budget"],
            f"{float(s['storage_30d_tb']):.2f} TB",
        ]
        for s in summary
    ] + [[
        "D. Smart AI Camera (Cognex D900/3800)*", "—", "—", "—", "—", "< 50 ms", "₹4,20,000*", "FAIL", "~1.5 TB",
    ]]

    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.08, 1.0, 0.84],
        colWidths=[0.26, 0.085, 0.09, 0.085, 0.085, 0.09, 0.115, 0.08, 0.11],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.85)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#ECFDF5" if r == 2 else ("#FFFFFF" if r % 2 == 1 else "#F9FAFB"))
            if c == 0:
                cell.set_text_props(ha="left", fontweight="bold" if r == 2 else "normal", color="#065F46" if r == 2 else "#111827")
            if c == 7 and r >= 1:
                ok = cell.get_text().get_text() == "PASS"
                cell.set_facecolor("#DCFCE7" if ok else "#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#166534" if ok else "#991B1B")
            if c == 4 and r in (1, 2, 3):
                ok = float(summary[r - 1]["escape_rate_pct"]) <= 0.5
                cell.set_facecolor("#DCFCE7" if ok else "#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#166534" if ok else "#991B1B")
    ax_tbl.text(0.0, 0.0, "*Option D price is mid-range market estimate (Cognex In-Sight D900/3800: ~$3.5k–$8k+ USD + accessories); not physically simulated here.", fontsize=7.6, color="#6B7280", style="italic")

    # --- Row 1, Col 0-1: Clean-Only vs Realistic Conditions ---
    ax_cl = fig.add_subplot(gs[1, :2])
    ax_cl.set_facecolor("#FFFFFF")
    short = ["A. Budget", "B. Balanced ✓", "C. Premium"]
    x = np.arange(3)
    w = 0.25
    clean_v = [float(s["acc_clean_pct"]) for s in summary]
    diff_v = [float(s["acc_difficult_pct"]) for s in summary]
    all_v = [float(s["acc_all_pct"]) for s in summary]
    b1 = ax_cl.bar(x - w, clean_v, w, label="Clean-Only (ideal well-lit)", color="#60A5FA", zorder=3)
    b2 = ax_cl.bar(x, diff_v, w, label="Difficult Conditions (glare/shadow/touch)", color="#F59E0B", zorder=3)
    b3 = ax_cl.bar(x + w, all_v, w, label="All 75 Test Strips Combined", color="#059669", zorder=3)
    ax_cl.set_xticks(x)
    ax_cl.set_xticklabels(short, fontsize=9.8, fontweight="bold")
    ax_cl.set_ylim(0, 126)
    ax_cl.set_ylabel("Accuracy (%)", fontsize=9.4, color="#374151")
    ax_cl.set_title("Clean-Only Trap vs Realistic Factory Conditions", fontsize=11.4, fontweight="bold", color="#1F2937", loc="left", pad=9)
    ax_cl.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for grp in [b1, b2, b3]:
        for bar in grp:
            v = bar.get_height()
            ax_cl.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1F2937")
    ax_cl.legend(loc="upper center", ncol=3, fontsize=7.9, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_cl.spines[sp].set_visible(False)

    # --- Row 1, Col 2: Per-Condition Accuracy Heatmap ---
    ax_hm = fig.add_subplot(gs[1, 2])
    c_names = [r["condition"] for r in conds]
    mat = np.array([[float(r["A_Budget"]), float(r["B_Balanced"]), float(r["C_Premium"])] for r in conds])
    im = ax_hm.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax_hm.set_xticks([0, 1, 2])
    ax_hm.set_xticklabels(["A", "B ✓", "C"], fontsize=9.5, fontweight="bold")
    ax_hm.set_yticks(range(len(c_names)))
    ax_hm.set_yticklabels([c.replace("_", " ").title() for c in c_names], fontsize=8.8)
    ax_hm.set_title("Accuracy by Condition (%)", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    for i in range(mat.shape[0]):
        for j in range(3):
            v = mat[i, j]
            tc = "#111827" if 28 <= v <= 88 else "white"
            ax_hm.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    # --- Row 2, Col 0-1: Vendor Cost vs ₹2,00,000 Budget ---
    ax_cost = fig.add_subplot(gs[2, :2])
    ax_cost.set_facecolor("#FFFFFF")
    cost_names = ["A. Budget", "B. Balanced ✓", "D. Smart AI*", "C. Premium"]
    cost_vals = [12500, 142000, 420000, 745000]
    cost_lakhs = [v / 1e5 for v in cost_vals]
    bc = ax_cost.bar(cost_names, cost_lakhs, color=["#64748B", "#059669", "#F59E0B", "#DC2626"], width=0.50, zorder=3)
    ax_cost.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Budget Limit (₹2.00 Lakh)")
    ax_cost.set_ylim(0, 9.0)
    ax_cost.set_ylabel("Estimated Cost (₹ Lakhs)", fontsize=9.2, color="#374151")
    ax_cost.set_title("Total Imaging Front-End Cost vs ₹2,00,000 Budget (Vendor-Cited Estimates)", fontsize=11.2, fontweight="bold", color="#1F2937", loc="left", pad=9)
    ax_cost.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bc, cost_lakhs):
        if 1.1 <= v <= 1.8:
            ax_cost.text(b.get_x() + b.get_width() / 2, v * 0.52, f"₹{v:.2f} L", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        else:
            ax_cost.text(b.get_x() + b.get_width() / 2, v + 0.18, f"₹{v:.2f} L", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1F2937")
    ax_cost.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_cost.spines[sp].set_visible(False)

    # --- Row 2, Col 2: End-to-End Latency vs 600 ms Limit ---
    ax_lat = fig.add_subplot(gs[2, 2])
    ax_lat.set_facecolor("#FFFFFF")
    lats = [float(s["avg_latency_ms"]) for s in summary]
    bl = ax_lat.bar(short, lats, color=["#64748B", "#059669", "#1E3A5F"], width=0.52, zorder=3)
    ax_lat.axhline(600, color="#DC2626", linestyle="--", linewidth=1.5, label="600 ms limit")
    ax_lat.set_ylim(0, 1060)
    ax_lat.set_ylabel("End-to-End Latency (ms)", fontsize=9.0, color="#374151")
    ax_lat.set_title("Latency vs 600 ms Decision Limit", fontsize=11.0, fontweight="bold", color="#1F2937", pad=9)
    ax_lat.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bl, lats):
        ax_lat.text(b.get_x() + b.get_width() / 2, v + 24, f"{v:.0f} ms", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#1F2937")
    ax_lat.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_lat.spines[sp].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_block_diagram(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    summary = _load_csv(res_dir / "system_comparison_summary.csv")
    b_lat = float(next(s["avg_latency_ms"] for s in summary if s["config"] == "B_Balanced"))

    fig, ax = plt.subplots(figsize=(16.0, 6.8), dpi=170)
    fig.patch.set_facecolor("#F4F6FA")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    ax.text(50, 37.2, "SafeCure Pharma — End-to-End Inspection System Block Diagram (Configuration B: Balanced)",
            ha="center", va="center", fontsize=14.8, fontweight="bold", color="#111827")
    ax.text(50, 34.4, f"Allocated Time Budget = 200 ms total (400 ms safety margin below 600 ms limit)  •  Measured prototype latency ≈ {b_lat:.1f} ms",
            ha="center", va="center", fontsize=9.8, color="#4B5563")

    # Two neat rows of connected blocks (5 on top, 4 on bottom with turn-around arrow)
    top_blocks = [
        ("1. Scene", "90×60 mm strip\n10 tablets, 0.4 m/s\n±1 mm guide", "—", "#E2E8F0", "#475569"),
        ("2. Illumination", "LED Dome + Strobe\n0.1 ms flash\nBeats 100 Hz", "0.1 ms", "#FEF3C7", "#B45309"),
        ("3. Optics", "16 mm C-mount\nCalibrated lens\n300 mm WD", "—", "#DBEAFE", "#1D4ED8"),
        ("4. Sensor", "2 MP Global-Shutter\nCMOS (IMX392)\nZero skew", "1 ms\n(readout)", "#E0E7FF", "#4338CA"),
        ("5. Sampling &\nQuantization", "1600×1200 (0.075mm)\n8-bit uint8 (256 lvl)\n5.3 px / 0.4 mm", "25 ms\n(GigE TX)", "#FCE7F3", "#BE185D"),
    ]
    bot_blocks = [
        ("6. Digital Image", "BGR→Lab/HSV array\n8-bit lossless\n30-day archive", "15 ms\n(archive)", "#F3E8FF", "#7E22CE"),
        ("7. Low / Mid / High\nProcessing", "Illum. norm → Pockets\n→ Foil pin-holes →\nkNN Classifier", "110 ms\n(CPU budget)", "#DCFCE7", "#15803D"),
        ("8. Decision &\nTraceability", "ACCEPT / REJECT\nSave image + feats\n+ timestamp + score", "19 ms\n(log/audit)", "#CCFBF1", "#0F766E"),
        ("9. Reject Gate", "PLC solenoid signal\n0.3 m downstream\n(0.75 s travel)", "30 ms\n(PLC I/O)", "#FEE2E2", "#B91C1C"),
    ]

    bw, bh, gap = 16.4, 10.6, 3.3
    y_top, y_bot = 20.5, 5.0
    x_start_t = 2.4

    for idx, (title, body, tbud, fc, ec) in enumerate(top_blocks):
        x0 = x_start_t + idx * (bw + gap)
        ax.add_patch(FancyBboxPatch((x0, y_top), bw, bh, boxstyle="round,pad=0.5,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=2.0))
        ax.text(x0 + bw / 2, y_top + bh - 2.3, title, ha="center", va="center", fontsize=9.3, fontweight="bold", color=ec)
        ax.text(x0 + bw / 2, y_top + 4.4, body, ha="center", va="center", fontsize=7.6, color="#1F2937", linespacing=1.35)
        ax.text(x0 + bw / 2, y_top - 1.5, f"Budget: {tbud}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#334155")
        if idx < 4:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.55, y_top + bh / 2), (x0 + bw + gap - 0.55, y_top + bh / 2),
                                         arrowstyle="-|>,head_length=5.5,head_width=3.8", color="#334155", linewidth=1.9))

    # Connector arrow from Block 5 down-left to Block 6
    x_b5 = x_start_t + 4 * (bw + gap) + bw / 2
    x_start_b = 9.0
    gap_b = 4.6
    ax.plot([x_b5, x_b5, x_start_b + bw / 2], [y_top - 2.6, 17.6, 17.6], color="#334155", linewidth=1.9)
    ax.add_patch(FancyArrowPatch((x_start_b + bw / 2, 17.6), (x_start_b + bw / 2, y_bot + bh + 0.55),
                                 arrowstyle="-|>,head_length=5.5,head_width=3.8", color="#334155", linewidth=1.9))

    for idx, (title, body, tbud, fc, ec) in enumerate(bot_blocks):
        x0 = x_start_b + idx * (bw + gap_b)
        ax.add_patch(FancyBboxPatch((x0, y_bot), bw, bh, boxstyle="round,pad=0.5,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=2.0))
        ax.text(x0 + bw / 2, y_bot + bh - 2.3, title, ha="center", va="center", fontsize=9.3, fontweight="bold", color=ec)
        ax.text(x0 + bw / 2, y_bot + 4.4, body, ha="center", va="center", fontsize=7.6, color="#1F2937", linespacing=1.35)
        ax.text(x0 + bw / 2, y_bot - 1.5, f"Budget: {tbud}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#334155")
        if idx < 3:
            ax.add_patch(FancyArrowPatch((x0 + bw + 0.55, y_bot + bh / 2), (x0 + bw + gap_b - 0.55, y_bot + bh / 2),
                                         arrowstyle="-|>,head_length=5.5,head_width=3.8", color="#334155", linewidth=1.9))

    ax.text(50, 1.3, "Stage Budget Sum:  0.1 + 1 + 25 + 15 + 110 + 19 + 30 = 200.1 ms   ≪   600 ms decision limit   (≤ 750 ms reject-gate travel time)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#065F46",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#DCFCE7", edgecolor="#059669", linewidth=1.2))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_visual_captures(project_dir: Path, out_path: Path) -> None:
    vis_dir = project_dir / "sample_captures"
    cases = [
        ("wrong-colour", "clean", "Wrong-Colour\n(Clean)"),
        ("broken", "glare", "Broken Tablet\n(Foil Glare)"),
        ("OK", "shadow", "OK Strip\n(Shadow + Flicker)"),
        ("pinhole", "touching_strips", "0.4 mm Pin-Hole\n(Touching Strips)"),
    ]
    cfgs = [
        ("A_Budget", "A. Budget\n(0.3 MP Rolling + Ambient + JPG)", "#DC2626"),
        ("B_Balanced", "B. Balanced [SELECTED]\n(2 MP Global + LED Dome Strobe)", "#059669"),
        ("C_Premium", "C. Premium\n(6 MP Telecentric + 12-bit)", "#1E3A5F"),
    ]

    fig, axes = plt.subplots(
        len(cases), len(cfgs), figsize=(14.6, 11.4), dpi=165,
        gridspec_kw={"hspace": 0.16, "wspace": 0.08, "left": 0.105, "right": 0.975, "top": 0.865, "bottom": 0.03},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(
        0.105, 0.946,
        "Simulated Front-End Captures Across Configurations A, B, and C",
        fontsize=16.8, fontweight="bold", color="#111827",
    )
    fig.text(
        0.105, 0.916,
        "Same physical blister strip seen through Budget rolling-shutter vs Balanced LED dome strobe vs Premium telecentric optics",
        fontsize=9.8, color="#4B5563",
    )

    for i, (cls, cond, rlbl) in enumerate(cases):
        for j, (cfg, clbl, col) in enumerate(cfgs):
            p = vis_dir / f"{cfg}_{cls}_{cond}.png"
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            axes[i, j].imshow(rgb)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(clbl, fontsize=9.8, fontweight="bold", color=col, pad=8)
            if j == 0:
                axes[i, j].set_ylabel(rlbl, fontsize=9.6, fontweight="bold", color="#111827", labelpad=10)
            for sp in axes[i, j].spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task9_Integrated_System_Comparison> python integrated_comparison.py", ""] + text.strip("\n").split("\n")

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
    draw.text((96, 12), "Windows PowerShell  —  Task9_Integrated_System_Comparison / integrated_comparison.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 9") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. "):
            col = "#FCD34D"
        elif "SELECTED" in line or "B_Balanced" in line:
            col = "#4ADE80"
        elif "FAIL" in line:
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

    make_dashboard(project_dir, shots_dir / "01_system_comparison_dashboard.png")
    make_block_diagram(project_dir, shots_dir / "02_end_to_end_block_diagram.png")
    make_visual_captures(project_dir, shots_dir / "03_simulated_configurations_visual.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 9 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
