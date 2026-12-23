"""
build_contact_sheets.py
-----------------------
Generates compact, report-ready visual contact sheets in `reports/`:
  1. dataset_contact_sheet.png        (all 30 synthetic strip images + GT labels)
  2. unseen_defects_contact_sheet.png (all 5 unseen-defect stress test outputs)
  3. comparison_showcase.png          (one example each: normal, missing, broken, wrong_colour)
"""

import csv
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_dataset_sheet(root: Path) -> None:
    labels_csv = root / "dataset" / "labels.csv"
    with open(labels_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(6, 5, figsize=(15, 10.5))
    fig.suptitle(
        "Dataset Contact Sheet — 30 Synthetic Tablet Strip Images (synthetic_simulated)",
        fontsize=15,
        fontweight="bold",
        y=0.985,
    )
    for ax, r in zip(axes.ravel(), rows):
        img = cv2.imread(str(root / "dataset" / r["image"]))
        ax.imshow(bgr_to_rgb(img))
        is_acc = r["condition"] == "ACCEPT"
        col = "#15803d" if is_acc else "#b91c1c"
        ax.set_title(f"{r['image']}  [{r['condition']}: {r['defect_type']}]", fontsize=8.5, color=col, fontweight="bold", pad=3)
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = root / "reports" / "dataset_contact_sheet.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def make_unseen_sheet(root: Path) -> None:
    unseen_csv = root / "automated_results" / "unseen_defect_results.csv"
    with open(unseen_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(3, 2, figsize=(13, 10.0))
    fig.suptitle(
        "Approach C — Unseen-Defect Stress Test (Unprogrammed Defect Types)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    for ax, r in zip(axes.ravel(), rows):
        img = cv2.imread(str(root / "automated_results" / f"unseen_annotated_{r['image']}"))
        ax.imshow(bgr_to_rgb(img))
        ok = r["outcome"] == "CORRECT"
        col = "#15803d" if ok else "#b91c1c"
        ax.set_title(
            f"{r['unseen_defect_type']} | exp={r['expected_condition']} | pred={r['rule_prediction']} -> {r['outcome']}",
            fontsize=9.5,
            color=col,
            fontweight="bold",
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0)

    # Hide unused 6th slot and place legend note
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(
        0.05, 0.55,
        "Key Takeaway:\n\n"
        "• Programmed rules achieved 30/30 (100%)\n"
        "  on normal, missing, broken & wrong-colour.\n\n"
        "• On 5 unseen anomalies, rules caught\n"
        "  only 1/5 (micro_chip) — missing 3 surface\n"
        "  defects (FN) and raising 1 glare alarm (FP).\n\n"
        "• Corrective path: glare-controlled lighting,\n"
        "  ML anomaly models & human review queue.",
        fontsize=10.5,
        va="center",
        bbox=dict(boxstyle="round,pad=0.7", facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.5),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = root / "reports" / "unseen_defects_contact_sheet.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def make_showcase(root: Path) -> None:
    with open(root / "dataset" / "labels.csv", "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    picked: List[Dict] = []
    for target in ("none", "missing", "broken", "wrong_colour"):
        match = next((r for r in rows if r["defect_type"] == target), None)
        if match:
            picked.append(match)

    fig, axes = plt.subplots(len(picked), 2, figsize=(13, 10.5))
    fig.suptitle(
        "Side-by-Side Comparison: Approach B (Enhanced) vs. Approach C (Automated CV)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    for row_idx, r in enumerate(picked):
        enh = cv2.imread(str(root / "enhanced_images" / f"enhanced_{r['image']}"))
        auto = cv2.imread(str(root / "automated_results" / f"annotated_{r['image']}"))
        axes[row_idx, 0].imshow(bgr_to_rgb(enh))
        axes[row_idx, 0].set_title(f"{r['image']} ({r['defect_type']}) — Approach B Enhanced (LAB EqHist + 2x Resize)", fontsize=9.5, fontweight="bold")
        axes[row_idx, 0].axis("off")
        axes[row_idx, 1].imshow(bgr_to_rgb(auto))
        axes[row_idx, 1].set_title(f"{r['image']} ({r['defect_type']}) — Approach C Automated Detection", fontsize=9.5, fontweight="bold")
        axes[row_idx, 1].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = root / "reports" / "comparison_showcase.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"[OK] Saved {out}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    make_dataset_sheet(base)
    make_unseen_sheet(base)
    make_showcase(base)
