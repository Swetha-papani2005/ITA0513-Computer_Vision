"""
generate_screenshots.py
-----------------------
Generates four high-resolution screenshots for Task 6 (PDF Task 4):
  1. screenshots/01_sampling_comparison_dashboard.png
  2. screenshots/02_downsampling_visual_comparison.png
  3. screenshots/03_super_resolution_and_nyquist.png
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

import sampling_comparison as sc


def _load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_dashboard(project_dir: Path, out_path: Path) -> None:
    res_dir = project_dir / "results"
    res_rows = _load_csv(res_dir / "resolution_comparison.csv")
    interp_rows = _load_csv(res_dir / "interpolation_detection_metrics.csv")
    fsize_rows = _load_csv(res_dir / "file_sizes_and_compression.csv")

    fig = plt.figure(figsize=(16.5, 11.0), dpi=175)
    fig.patch.set_facecolor("#F4F6FA")
    gs = gridspec.GridSpec(
        3, 3,
        figure=fig,
        height_ratios=[0.96, 1.15, 0.96],
        width_ratios=[1.12, 1.08, 1.02],
        hspace=0.48, wspace=0.28,
        left=0.055, right=0.965, top=0.88, bottom=0.06,
    )

    fig.text(
        0.055, 0.946,
        "Task 6 (PDF Task 4): Sampling  |  Spatial Resolution Comparison",
        fontsize=18.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.055, 0.916,
        "SafeCure Pharma  •  FOV 120 × 90 mm  •  Smallest defect: 0.4 mm  •  Min rate: 4.44 fps (400/90)  •  30-day storage budget: 2 TB",
        fontsize=10.0, color="#4B5563",
    )

    # --- Row 0, Col 0-1: Resolution Summary Table ---
    ax_tbl = fig.add_subplot(gs[0, :2])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Spatial Resolution, Data Rate, 30-Day Storage & CPU Time",
        fontsize=11.8, fontweight="bold", color="#1F2937", loc="left", pad=10,
    )
    cols = ["Resolution", "mm/px", "px / 0.4mm", "±½ px Err", "MB/s (4.44)", "30d Uncomp.", "30d JPG-92", "CPU ms"]
    cell_text = []
    for r, fs in zip(res_rows, fsize_rows):
        cell_text.append([
            f"{r['resolution']}\n({r['megapixels']} MP)",
            f"{float(r['mm_per_px_x']):.4f}",
            f"{float(r['px_per_0p4mm']):.2f} px",
            f"±{float(r['half_px_err_mm']):.3f} mm",
            f"{float(r['data_rate_MB_s_4p44fps']):.2f}",
            f"{float(r['storage_30d_TB_uncomp']):.2f} TB",
            f"{float(fs['est_30d_jpg92_TB_4sps']):.2f} TB",
            f"{float(r['proc_time_ms']):.2f} ms",
        ])

    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.08, 1.0, 0.84],
        colWidths=[0.15, 0.11, 0.12, 0.13, 0.13, 0.13, 0.12, 0.11],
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
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if r == 2 and c in (0, 2, 6):
                cell.set_facecolor("#DCFCE7")
                cell.set_text_props(fontweight="bold", color="#166534")
            if r == 3 and c in (5, 6):
                cell.set_facecolor("#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#991B1B")
            if r == 1 and c == 2:
                cell.set_facecolor("#FEF3C7")
                cell.set_text_props(fontweight="bold", color="#92400E")

    # --- Row 0, Col 2: Pixels across 0.4 mm defect vs Nyquist ---
    ax_nyq = fig.add_subplot(gs[0, 2])
    ax_nyq.set_facecolor("#FFFFFF")
    names = ["0.3 MP\n(640×480)", "2 MP\n(1600×1200)", "6 MP\n(3000×2000)"]
    px_vals = [float(r["px_per_0p4mm"]) for r in res_rows]
    bars = ax_nyq.bar(names, px_vals, color=["#F59E0B", "#059669", "#1E3A5F"], width=0.52, zorder=3)
    ax_nyq.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.4, label="Nyquist min (2 px)", zorder=2)
    ax_nyq.axhline(3.5, color="#059669", linestyle=":", linewidth=1.4, label="Preferred (3–4 px)", zorder=2)
    ax_nyq.set_ylim(0, 12.6)
    ax_nyq.set_ylabel("Pixels across 0.4 mm defect", fontsize=9.0, color="#374151")
    ax_nyq.set_title("Nyquist Sampling Adequacy", fontsize=11.0, fontweight="bold", color="#1F2937", pad=10)
    ax_nyq.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, v in zip(bars, px_vals):
        ax_nyq.text(b.get_x() + b.get_width() / 2, v + 0.28, f"{v:.2f} px", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1F2937")
    ax_nyq.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_nyq.spines[sp].set_visible(False)

    # --- Row 1, Col 0-1: 30-Day Storage (Uncompressed vs JPEG-92 vs 2 TB Limit) ---
    ax_st = fig.add_subplot(gs[1, :2])
    ax_st.set_facecolor("#FFFFFF")
    x = np.arange(3)
    w = 0.34
    uncomp = [float(r["storage_30d_TB_uncomp"]) for r in res_rows]
    jpg92 = [float(f["est_30d_jpg92_TB_4sps"]) for f in fsize_rows]
    b1 = ax_st.bar(x - w / 2, uncomp, w, label="Uncompressed RGB (4.44 fps)", color="#1E3A5F", zorder=3)
    b2 = ax_st.bar(x + w / 2, jpg92, w, label="JPEG-92 Triggered (4 strips/s)", color="#059669", zorder=3)
    ax_st.axhline(2.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Edge PC Storage Limit (2 TB)", zorder=2)
    ax_st.set_yscale("log")
    ax_st.set_ylim(0.15, 450)
    ax_st.set_xticks(x)
    ax_st.set_xticklabels(names, fontsize=9.8, fontweight="bold", color="#1F2937")
    ax_st.set_ylabel("30-Day Storage (TB, log scale)", fontsize=9.4, color="#374151")
    ax_st.set_title("30-Day Archival Storage vs 2 TB Edge PC Limit", fontsize=11.5, fontweight="bold", color="#1F2937", loc="left", pad=10)
    ax_st.grid(axis="y", which="both", color="#E5E7EB", linewidth=0.6, zorder=0)
    for grp in [b1, b2]:
        for bar in grp:
            v = bar.get_height()
            if 1.1 <= v <= 1.9:
                ax_st.text(bar.get_x() + bar.get_width() / 2, v * 0.66, f"{v:.2f} TB", ha="center", va="center", fontsize=8.1, fontweight="bold", color="white")
            else:
                ax_st.text(bar.get_x() + bar.get_width() / 2, v * 1.16, f"{v:.2f} TB", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1F2937")
    ax_st.legend(loc="upper left", ncol=3, fontsize=8.0, frameon=True, facecolor="white")
    for sp in ["top", "right"]:
        ax_st.spines[sp].set_visible(False)

    # --- Row 1, Col 2: Measured CPU Processing Time ---
    ax_cpu = fig.add_subplot(gs[1, 2])
    ax_cpu.set_facecolor("#FFFFFF")
    cpu_ms = [float(r["proc_time_ms"]) for r in res_rows]
    bc = ax_cpu.bar(names, cpu_ms, color=["#64748B", "#059669", "#DC2626"], width=0.52, zorder=3)
    ax_cpu.set_ylim(0, max(cpu_ms) * 1.35)
    ax_cpu.set_ylabel("Time (ms / frame)", fontsize=9.0, color="#374151")
    ax_cpu.set_title("Measured OpenCV Pipeline Time", fontsize=11.0, fontweight="bold", color="#1F2937", pad=10)
    ax_cpu.grid(axis="y", color="#E5E7EB", linewidth=0.7, zorder=0)
    for b, r in zip(bc, res_rows):
        v = float(r["proc_time_ms"])
        ax_cpu.text(b.get_x() + b.get_width() / 2, v + max(cpu_ms) * 0.035, f"{v:.1f} ms\n({r['max_cpu_fps']} fps)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1F2937")
    for sp in ["top", "right"]:
        ax_cpu.spines[sp].set_visible(False)

    # --- Row 2: 40-Pinhole Detection & Escape Rate Table ---
    ax_det = fig.add_subplot(gs[2, :])
    ax_det.axis("off")
    ax_det.text(
        0.0, 1.05,
        "Measured 0.4 mm Defect Detection & Size Error (40 Pin-Holes, Threshold = 72 GL: INTER_NEAREST vs INTER_AREA)",
        transform=ax_det.transAxes,
        fontsize=11.6, fontweight="bold", color="#1F2937", ha="left", va="bottom",
    )
    d_cols = ["Resolution", "Interpolation", "Found", "Escape Rate", "Min Drop (GL)", "Mean Diam", "Mean Error", "≤ 0.5% Limit"]
    d_text = [
        [
            r["resolution"],
            r["interpolation"],
            r["detected"],
            f"{float(r['escape_rate_pct']):.1f}%",
            f"{float(r['min_drop_gl']):.1f} GL",
            f"{float(r['mean_diam_mm']):.3f} mm",
            f"{float(r['mean_size_err_mm']):.3f} mm" if r["mean_size_err_mm"] != "" else "N/A",
            r["passes_0p5pct_escape"],
        ]
        for r in interp_rows
    ]
    dtbl = ax_det.table(
        cellText=d_text,
        colLabels=d_cols,
        cellLoc="center",
        loc="center",
        bbox=[0.0, 0.02, 1.0, 0.94],
        colWidths=[0.13, 0.16, 0.10, 0.12, 0.13, 0.12, 0.12, 0.12],
    )
    dtbl.auto_set_font_size(False)
    dtbl.set_fontsize(8.5)
    for (r, c), cell in dtbl.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#1E3A5F")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F9FAFB")
            if c == 7:
                ok = cell.get_text().get_text() == "PASS"
                cell.set_facecolor("#DCFCE7" if ok else "#FEE2E2")
                cell.set_text_props(fontweight="bold", color="#166534" if ok else "#991B1B")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=175)
    plt.close(fig)


def make_downsampling_visual(project_dir: Path, out_path: Path) -> None:
    so = project_dir / "sampling_output"
    fig, axes = plt.subplots(
        2, 3, figsize=(15.6, 9.6), dpi=170,
        gridspec_kw={"hspace": 0.30, "wspace": 0.10, "left": 0.075, "right": 0.975, "top": 0.835, "bottom": 0.06},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(
        0.075, 0.942,
        "Down-Sampling Comparison: INTER_NEAREST vs INTER_AREA (Zoomed 0.4 mm Pin-Hole)",
        fontsize=16.8, fontweight="bold", color="#111827",
    )
    fig.text(
        0.075, 0.908,
        "Same 3.2 mm × 3.2 mm crop around the central 0.4 mm dark foil pin-hole (1500, 1000) across all three spatial resolutions",
        fontsize=10.0, color="#4B5563",
    )

    specs = [
        ("0.3MP", 640, 480, "0.3 MP (640 × 480)\n0.1875 mm/px • 2.13 px/defect", "#D97706"),
        ("2MP", 1600, 1200, "2 MP (1600 × 1200)  [SELECTED]\n0.0750 mm/px • 5.33 px/defect", "#059669"),
        ("6MP", 3000, 2000, "6 MP (3000 × 2000)\n0.0400 mm/px • 10.00 px/defect", "#1E3A5F"),
    ]
    for j, (tag, w, h, title, col) in enumerate(specs):
        # Crop same physical 3.2 mm x 3.2 mm box around center
        half_x = max(5, int(round(1.6 / (120.0 / w))))
        half_y = max(5, int(round(1.6 / (90.0 / h))))
        cx, cy = w // 2, h // 2

        for i, method in enumerate(["nearest", "area"]):
            im = cv2.cvtColor(cv2.imread(str(so / f"blister_{tag}_{method}.png")), cv2.COLOR_BGR2RGB)
            crop = im[cy - half_y : cy + half_y, cx - half_x : cx + half_x]
            # Display pixelated source pixels honestly (no viewer smoothing!)
            axes[i, j].imshow(crop, interpolation="nearest")
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(title, fontsize=10.0, fontweight="bold", color=col, pad=8)
            if j == 0:
                axes[i, j].set_ylabel(
                    "cv2.INTER_NEAREST\n(nearest-neighbour)" if i == 0 else "cv2.INTER_AREA\n(area averaging)",
                    fontsize=10.2, fontweight="bold", color="#1E3A5F", labelpad=10,
                )
            axes[i, j].set_xlabel(f"Crop grid: {crop.shape[1]} × {crop.shape[0]} pixels", fontsize=8.4, color="#4B5563", labelpad=4)
            for sp in axes[i, j].spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(2.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_super_resolution_and_full_strip(project_dir: Path, out_path: Path) -> None:
    so = project_dir / "sampling_output"
    orig_6mp = cv2.cvtColor(cv2.imread(str(so / "blister_6MP_area.png")), cv2.COLOR_BGR2RGB)
    img_03 = cv2.cvtColor(cv2.imread(str(so / "blister_0.3MP_area.png")), cv2.COLOR_BGR2RGB)
    sr_up = cv2.cvtColor(cv2.imread(str(so / "upscaled_from_0p3MP_bicubic.png")), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(
        1, 3, figsize=(15.8, 6.1), dpi=170,
        gridspec_kw={"wspace": 0.12, "left": 0.03, "right": 0.97, "top": 0.725, "bottom": 0.11},
    )
    fig.patch.set_facecolor("#F4F6FA")
    fig.text(
        0.03, 0.915,
        "Super-Resolution Critique & Genuine Audit Evidence (Section 6)",
        fontsize=16.2, fontweight="bold", color="#111827",
    )
    fig.text(
        0.03, 0.858,
        "Upscaling a 0.3 MP capture back to 6 MP CANNOT recover authentic sensor evidence lost at sampling time (Real-ESRGAN hallucinates detail!)",
        fontsize=9.8, color="#4B5563",
    )

    # Zoom around top-row 2nd white tablet right edge (0.4 mm chip at (1080+96, 700))
    panels = [
        (orig_6mp[630:770, 1110:1250], "1. True 6 MP Sensor Capture\n(0.4 mm edge chip clearly resolved)", "#059669", "Authentic sensor evidence — audit valid"),
        (img_03[int(630*480/2000):int(770*480/2000), int(1110*640/3000):int(1250*640/3000)], "2. Original 0.3 MP Capture\n(Only ~2 px across defect, blocky)", "#D97706", "Detail already attenuated by sampling"),
        (sr_up[630:770, 1110:1250], "3. Upscaled 0.3 MP → 6 MP\n(Smooth pixels, NO new true evidence)", "#DC2626", "GAN/bicubic detail ≠ genuine audit proof"),
    ]
    for j, (crop, title, col, foot) in enumerate(panels):
        axes[j].imshow(crop, interpolation="nearest")
        axes[j].set_title(title, fontsize=10.2, fontweight="bold", color=col, pad=9)
        axes[j].set_xlabel(foot, fontsize=8.8, fontweight="bold", color=col, labelpad=6)
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        for sp in axes[j].spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def make_console_screenshot(project_dir: Path, out_path: Path) -> None:
    text = (project_dir / "results" / "console_output.txt").read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = ["PS C:\\ITA0513-Computer_Vision\\Task6_Spatial_Resolution_Sampling> python sampling_comparison.py", ""] + text.strip("\n").split("\n")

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
    draw.text((96, 12), "Windows PowerShell  —  Task6_Spatial_Resolution_Sampling / sampling_comparison.py", fill="#CBD5E1", font=title_font)

    y = header_h + pad_y
    for i, line in enumerate(lines):
        if i == 0:
            col = "#38BDF8"
        elif line.startswith("=") or line.startswith("-"):
            col = "#475569"
        elif line.startswith("TASK 6") or line.startswith("1. ") or line.startswith("2. ") or line.startswith("3. ") or line.startswith("4. "):
            col = "#FCD34D"
        elif "SELECTED:" in line:
            col = "#4ADE80"
        elif "FAIL" in line:
            col = "#F87171"
        elif "PASS" in line:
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

    make_dashboard(project_dir, shots_dir / "01_sampling_comparison_dashboard.png")
    make_downsampling_visual(project_dir, shots_dir / "02_downsampling_visual_comparison.png")
    make_super_resolution_and_full_strip(project_dir, shots_dir / "03_super_resolution_and_nyquist.png")
    make_console_screenshot(project_dir, shots_dir / "04_console_output_screenshot.png")
    print(f"All Task 6 screenshots saved to: {shots_dir}")
    for p in sorted(shots_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
