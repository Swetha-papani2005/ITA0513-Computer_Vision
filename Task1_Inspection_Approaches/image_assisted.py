"""
image_assisted.py  (Approach B – Image-Processing-Assisted Inspection)
--------------------------------------------------------------------
Implements OpenCV image enhancement to aid human visual inspection:
  1. Grayscale histogram equalization  (cv2.equalizeHist)
  2. Colour-preserving LAB luminance equalization (cv2.equalizeHist on L channel)
  3. High-quality resizing / upscaling (cv2.resize with INTER_CUBIC)
  4. Center-ROI zoom view for inspecting subtle cracks, chips & colour differences

Outputs:
  - enhanced_images/enhanced_strip_XX.jpg   (enhanced upscaled image)
  - enhanced_images/compare_strip_XX.jpg    (Original | Gray EqHist | Colour EqHist | Zoom)
  - enhanced_images/enhancement_timing.csv  (exact OpenCV processing time per strip)
  - manual_results/assisted_decisions.csv   (optional human grading session decisions)

Notice the key concept:
  Image Processing maps  Image -> Enhanced Image.
  The HUMAN inspector still makes every ACCEPT/REJECT decision.

Usage:
    python image_assisted.py --enhance-only                  # batch enhance + time all 30 strips
    python image_assisted.py --evaluator E1 --round 1        # interactive assisted grading session
    python image_assisted.py --status                        # check human grading progress
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np


TIMING_FIELDS = [
    "image",
    "orig_width",
    "orig_height",
    "enhanced_width",
    "enhanced_height",
    "gray_eq_ms",
    "colour_eq_ms",
    "resize_ms",
    "zoom_ms",
    "total_enhance_ms",
    "total_enhance_sec",
]

DECISION_FIELDS = [
    "evaluator",
    "round",
    "image",
    "presentation_order",
    "decision_code",
    "decision_label",
    "defect_type",
    "enhancement_time_sec",
    "human_decision_time_sec",
    "total_time_sec",
    "timestamp",
    "notes",
]

DEFECT_MAP = {
    "0": ("0", "ACCEPT", "none"),
    "a": ("0", "ACCEPT", "none"),
    "1": ("1", "REJECT", "unspecified"),
    "m": ("1", "REJECT", "missing"),
    "b": ("1", "REJECT", "broken"),
    "c": ("1", "REJECT", "wrong_colour"),
    "o": ("1", "REJECT", "other"),
}


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def list_strip_images(dataset_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted((p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in exts), key=lambda p: p.name)


def enhance_strip(
    img: np.ndarray,
    resize_scale: float = 2.0,
    zoom_crop_ratio: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Apply OpenCV enhancement functions and return:
      (gray_eq_bgr, colour_eq_img, resized_img, zoom_img, timing_ms_dict)
    """
    h, w = img.shape[:2]

    # 1. Classic grayscale histogram equalization (cv2.equalizeHist)
    t0 = time.perf_counter()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)
    gray_eq_bgr = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2BGR)
    t1 = time.perf_counter()

    # 2. Colour-preserving LAB luminance equalization (keeps tablet hue intact!)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.equalizeHist(l_ch)
    lab_eq = cv2.merge((l_eq, a_ch, b_ch))
    colour_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)
    t2 = time.perf_counter()

    # 3. Upscaling with cv2.resize (cubic interpolation for smoother edges)
    new_w = int(round(w * resize_scale))
    new_h = int(round(h * resize_scale))
    resized = cv2.resize(colour_eq, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    t3 = time.perf_counter()

    # 4. Zoomed center ROI view for fine defect inspection
    crop_w = int(round(w * zoom_crop_ratio))
    crop_h = int(round(h * zoom_crop_ratio))
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    zoom_roi = colour_eq[y0:y0 + crop_h, x0:x0 + crop_w]
    zoom_img = cv2.resize(zoom_roi, (w, h), interpolation=cv2.INTER_CUBIC)
    t4 = time.perf_counter()

    timing_ms = {
        "gray_eq_ms": (t1 - t0) * 1000.0,
        "colour_eq_ms": (t2 - t1) * 1000.0,
        "resize_ms": (t3 - t2) * 1000.0,
        "zoom_ms": (t4 - t3) * 1000.0,
        "total_enhance_ms": (t4 - t0) * 1000.0,
        "total_enhance_sec": (t4 - t0),
    }
    return gray_eq_bgr, colour_eq, resized, zoom_img, timing_ms


def add_panel_label(panel: np.ndarray, text: str) -> np.ndarray:
    """Overlay a clean header strip onto a visualization panel."""
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (20, 22, 26), -1)
    cv2.putText(out, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def build_comparison_panel(
    orig: np.ndarray,
    gray_eq_bgr: np.ndarray,
    colour_eq: np.ndarray,
    zoom_img: np.ndarray,
    title: str,
) -> np.ndarray:
    """Create a 2x2 side-by-side comparison grid for reports & human inspectors."""
    h, w = orig.shape[:2]
    p1 = add_panel_label(orig, f"{title} | 1. Original")
    p2 = add_panel_label(gray_eq_bgr, "2. cv2.equalizeHist (Grayscale)")
    p3 = add_panel_label(colour_eq, "3. cv2.equalizeHist (LAB Luminance)")
    p4 = add_panel_label(zoom_img, "4. Center Zoom ROI (cv2.resize)")
    top = np.hstack([p1, p2])
    bot = np.hstack([p3, p4])
    grid = np.vstack([top, bot])
    # Add light divider lines
    cv2.line(grid, (w, 0), (w, h * 2), (255, 255, 255), 2)
    cv2.line(grid, (0, h), (w * 2, h), (255, 255, 255), 2)
    return grid


def run_batch_enhance(root: Path) -> Dict[str, float]:
    """Enhance all 30 strips, save comparison images, and record timing CSV."""
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    enhanced_dir = root / cfg["paths"]["enhanced_dir"]
    enhanced_dir.mkdir(parents=True, exist_ok=True)
    timing_csv = enhanced_dir / "enhancement_timing.csv"

    scale = float(cfg["enhancement_params"]["resize_scale"])
    zoom_ratio = float(cfg["enhancement_params"]["zoom_crop_ratio"])
    images = list_strip_images(dataset_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {dataset_dir}")

    # Warm-up call so one-time OpenCV init doesn't skew the first image timing
    warm_img = cv2.imread(str(images[0]))
    if warm_img is not None:
        enhance_strip(warm_img, scale, zoom_ratio)

    rows = []
    timing_lookup: Dict[str, float] = {}
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray_eq_bgr, colour_eq, resized, zoom_img, timing = enhance_strip(img, scale, zoom_ratio)
        panel = build_comparison_panel(img, gray_eq_bgr, colour_eq, zoom_img, img_path.name)

        cv2.imwrite(str(enhanced_dir / f"enhanced_{img_path.name}"), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        cv2.imwrite(str(enhanced_dir / f"compare_{img_path.name}"), panel, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        timing_lookup[img_path.name] = timing["total_enhance_sec"]
        rows.append({
            "image": img_path.name,
            "orig_width": img.shape[1],
            "orig_height": img.shape[0],
            "enhanced_width": resized.shape[1],
            "enhanced_height": resized.shape[0],
            "gray_eq_ms": f"{timing['gray_eq_ms']:.3f}",
            "colour_eq_ms": f"{timing['colour_eq_ms']:.3f}",
            "resize_ms": f"{timing['resize_ms']:.3f}",
            "zoom_ms": f"{timing['zoom_ms']:.3f}",
            "total_enhance_ms": f"{timing['total_enhance_ms']:.3f}",
            "total_enhance_sec": f"{timing['total_enhance_sec']:.6f}",
        })

    with open(timing_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    ms_vals = [float(r["total_enhance_ms"]) for r in rows]
    print(f"[OK] Enhanced {len(rows)} strip images -> {enhanced_dir}")
    print(f"[OK] Timing CSV saved -> {timing_csv}")
    print(
        f"     Enhancement latency (OpenCV only, excl. human decision): "
        f"mean={np.mean(ms_vals):.2f} ms | median={np.median(ms_vals):.2f} ms | max={np.max(ms_vals):.2f} ms"
    )
    return timing_lookup


def create_decision_template(csv_path: Path) -> None:
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
            writer.writeheader()


def load_existing_keys(csv_path: Path) -> Set[Tuple[str, int, str]]:
    if not csv_path.exists():
        return set()
    keys: Set[Tuple[str, int, str]] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                keys.add((row["evaluator"], int(row["round"]), row["image"]))
            except (KeyError, ValueError):
                continue
    return keys


def print_status(csv_path: Path, evaluators: List[str], rounds: List[int], total_images: int) -> None:
    existing = load_existing_keys(csv_path)
    expected = len(evaluators) * len(rounds) * total_images
    print("=" * 60)
    print("Approach B (Image-Assisted Inspection) – Recording Progress")
    print("=" * 60)
    print(f"CSV path : {csv_path}")
    print(f"Progress : {len(existing)} / {expected} decisions recorded")
    print("-" * 60)
    for ev in evaluators:
        for rd in rounds:
            done = sum(1 for (e, r, _) in existing if e == ev and r == rd)
            status = "DONE" if done == total_images else "PENDING"
            print(f"  {ev} | Round {rd}: {done:2d} / {total_images:2d}  [{status}]")
    print("=" * 60)


def run_interactive_session(root: Path, evaluator: str, round_num: int) -> None:
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    enhanced_dir = root / cfg["paths"]["enhanced_dir"]
    csv_path = root / cfg["paths"]["manual_results_dir"] / "assisted_decisions.csv"
    create_decision_template(csv_path)

    images = list_strip_images(dataset_dir)
    scale = float(cfg["enhancement_params"]["resize_scale"])
    zoom_ratio = float(cfg["enhancement_params"]["zoom_crop_ratio"])

    seed = int(cfg["manual_protocol"]["random_seed"]) + 500 + hash((evaluator, round_num)) % 10000
    order = images[:]
    random.Random(seed).shuffle(order)

    existing = load_existing_keys(csv_path)
    remaining = [(idx + 1, p) for idx, p in enumerate(order) if (evaluator, round_num, p.name) not in existing]
    if not remaining:
        print(f"[OK] {evaluator} Round {round_num} already complete.")
        return

    print("\n" + "=" * 62)
    print(f"APPROACH B (IMAGE-ASSISTED) | Evaluator: {evaluator} | Round: {round_num}")
    print("Keys: [0/A]Accept  [M]Missing  [B]Broken  [C]Colour  [O]Other  [Q]Quit")
    print("=" * 62)

    win_name = "Approach B - Enhanced Strip Inspection"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1200, 580)

    try:
        for pos, img_path in remaining:
            compare_path = enhanced_dir / f"compare_{img_path.name}"
            orig = cv2.imread(str(img_path))
            if orig is None:
                continue
            gray_eq_bgr, colour_eq, _, zoom_img, timing = enhance_strip(orig, scale, zoom_ratio)
            panel = cv2.imread(str(compare_path)) if compare_path.exists() else build_comparison_panel(
                orig, gray_eq_bgr, colour_eq, zoom_img, img_path.name
            )
            enh_sec = timing["total_enhance_sec"]

            cv2.imshow(win_name, panel)
            start_t = time.perf_counter()
            choice = ""
            while choice not in DEFECT_MAP and choice != "q":
                key = cv2.waitKey(0) & 0xFF
                ch = chr(key).lower() if 0 < key < 128 else ""
                if ch in DEFECT_MAP or ch == "q":
                    choice = ch

            human_sec = time.perf_counter() - start_t
            if choice == "q":
                print("[INFO] Session paused.")
                break

            code, label, dtype = DEFECT_MAP[choice]
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
                writer.writerow({
                    "evaluator": evaluator,
                    "round": round_num,
                    "image": img_path.name,
                    "presentation_order": pos,
                    "decision_code": code,
                    "decision_label": label,
                    "defect_type": dtype,
                    "enhancement_time_sec": f"{enh_sec:.6f}",
                    "human_decision_time_sec": f"{human_sec:.4f}",
                    "total_time_sec": f"{(enh_sec + human_sec):.4f}",
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "notes": "",
                })
            print(f"  Saved {img_path.name}: {label} ({dtype}) | enh={enh_sec*1000:.1f}ms + human={human_sec:.2f}s")
    finally:
        cv2.destroyAllWindows()

    print_status(csv_path, cfg["manual_protocol"]["evaluators"], cfg["manual_protocol"]["rounds"], len(images))


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = load_config(root)
    csv_path = root / cfg["paths"]["manual_results_dir"] / "assisted_decisions.csv"
    images = list_strip_images(root / cfg["paths"]["dataset_dir"])

    parser = argparse.ArgumentParser(description="Approach B: Image-processing-assisted inspection")
    parser.add_argument("--enhance-only", action="store_true", help="Generate enhanced images & timing CSV only")
    parser.add_argument("--evaluator", choices=cfg["manual_protocol"]["evaluators"], help="Evaluator ID")
    parser.add_argument("--round", type=int, choices=cfg["manual_protocol"]["rounds"], help="Round (1 or 2)")
    parser.add_argument("--status", action="store_true", help="Show human grading progress")
    args = parser.parse_args()

    create_decision_template(csv_path)
    if args.status:
        print_status(csv_path, cfg["manual_protocol"]["evaluators"], cfg["manual_protocol"]["rounds"], len(images))
        return

    if args.enhance_only or (args.evaluator is None or args.round is None):
        run_batch_enhance(root)
        if args.evaluator is None or args.round is None:
            print_status(csv_path, cfg["manual_protocol"]["evaluators"], cfg["manual_protocol"]["rounds"], len(images))
        return

    run_interactive_session(root, args.evaluator, args.round)


if __name__ == "__main__":
    main()
