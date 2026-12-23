"""
automated_inspection.py  (Approach C – Rule-Based Automated Computer Vision)
----------------------------------------------------------------------------
Performs fully automated pharmaceutical tablet strip inspection using Python
and OpenCV, returning ACCEPT / REJECT + simulated reject-gate trigger signal
without human input.

Pipeline stages:
  1. Preprocessing      : Gaussian denoise + Grayscale + HSV conversion
  2. Strip localization : Otsu threshold + largest external contour bounding box
  3. Pocket grid map    : 2 rows x 5 columns blister cavity segmentation
  4. Rule-based checks  :
       - Presence rule  : tablet mask fill ratio inside inner pocket circle
       - Integrity rule : area ratio, contour circularity, convexity solidity
       - Colour rule    : HSV saturation & lighting-compensated BGR distance
  5. Metrology (mm)     : detected tablet width/height converted via pixels_per_mm
  6. Decision & Signal  : REJECT triggers reject_gate_signal = 1 (0 = ACCEPT)

Also executes:
  - Multi-pass repeatability benchmark (proves deterministic consistency)
  - Unseen-defect stress test on `unseen_defect_test/` (exposes rule blind spots)

Outputs:
  - automated_results/annotated_strip_XX.jpg
  - automated_results/automated_decisions.csv
  - automated_results/pocket_measurements.csv
  - automated_results/repeatability_log.csv
  - automated_results/unseen_defect_results.csv
  - automated_results/unseen_annotated_*.jpg
"""

import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


DECISION_FIELDS = [
    "image",
    "predicted_code",
    "predicted_label",
    "reject_gate_signal",
    "primary_defect",
    "defective_pockets",
    "total_pockets_checked",
    "missing_count",
    "broken_count",
    "wrong_colour_count",
    "strip_width_mm",
    "strip_height_mm",
    "mean_tablet_diam_mm",
    "processing_time_ms",
    "processing_time_sec",
    "meets_4sps_budget",
    "ground_truth",
    "gt_defect_type",
    "correct",
]

POCKET_FIELDS = [
    "image",
    "pocket",
    "status",
    "defect",
    "fill_ratio",
    "circularity",
    "solidity",
    "median_sat",
    "median_val",
    "chroma_dist",
    "edge_density",
    "diam_mm",
    "diam_error_mm",
]


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def list_strip_images(folder: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts), key=lambda p: p.name)


def load_labels(csv_path: Path, key_col: str = "image", cond_col: str = "condition", type_col: str = "defect_type") -> Dict[str, Tuple[str, str]]:
    if not csv_path.exists():
        return {}
    mapping: Dict[str, Tuple[str, str]] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row[key_col]] = (row.get(cond_col, ""), row.get(type_col, ""))
    return mapping


def localize_strip(gray: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Locate the blister foil card against the dark conveyor background using
    Otsu thresholding and largest external contour detection.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close small gaps caused by recessed dark empty pockets near the edge
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = gray.shape
        return 0, 0, w, h

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return x, y, w, h


def inspect_single_pocket(
    roi_bgr: np.ndarray,
    pocket_name: str,
    foil_v_ref: float,
    rules: Dict,
    px_per_mm: float,
) -> Dict:
    """Apply presence, integrity, colour, and mm-measurement rules to one pocket."""
    ph, pw = roi_bgr.shape[:2]
    cx, cy = pw // 2, ph // 2
    radius = int(min(pw, ph) * 0.42)

    # Circular mask strictly inside the pocket cavity (excludes outer raised foil rim)
    cavity_mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.circle(cavity_mask, (cx, cy), radius, 255, -1)
    cavity_area = float(np.count_nonzero(cavity_mask))

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    v_ch = hsv[:, :, 2]
    s_ch = hsv[:, :, 1]

    # Adaptive brightness threshold relative to this strip's foil brightness
    # Empty recessed cavity is much darker than both white and coloured tablets
    tab_thresh = max(112.0, min(168.0, foil_v_ref * 1.15))
    tab_mask = np.where((v_ch >= tab_thresh) & (cavity_mask > 0), 255, 0).astype(np.uint8)

    # Small morphological cleanup to remove isolated noise specks
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    tab_mask = cv2.morphologyEx(tab_mask, cv2.MORPH_OPEN, k_small)
    tab_mask = cv2.morphologyEx(tab_mask, cv2.MORPH_CLOSE, k_small)

    tab_pixels = float(np.count_nonzero(tab_mask))
    fill_ratio = tab_pixels / max(cavity_area, 1.0)

    # Default metrics
    circularity = 0.0
    solidity = 0.0
    median_sat = 0.0
    median_val = 0.0
    chroma_dist = 0.0
    edge_density = 0.0
    diam_mm = 0.0

    # --- RULE 1: Presence check (missing tablet) ---
    if fill_ratio < float(rules["min_presence_fill_ratio"]):
        return {
            "pocket": pocket_name,
            "status": "REJECT",
            "defect": "missing",
            "fill_ratio": fill_ratio,
            "circularity": circularity,
            "solidity": solidity,
            "median_sat": median_sat,
            "median_val": median_val,
            "chroma_dist": chroma_dist,
            "edge_density": edge_density,
            "diam_mm": 0.0,
            "diam_error_mm": -float(rules["expected_tablet_diameter_mm"]),
        }

    # --- Contour geometry for integrity & mm measurement ---
    contours, _ = cv2.findContours(tab_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    perim = float(cv2.arcLength(largest, True))
    if perim > 0:
        circularity = (4.0 * np.pi * area) / (perim * perim)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    if hull_area > 0:
        solidity = area / hull_area

    # Equivalent diameter in mm from measured contour area
    equiv_diam_px = 2.0 * np.sqrt(area / np.pi)
    diam_mm = equiv_diam_px / px_per_mm
    diam_err_mm = diam_mm - float(rules["expected_tablet_diameter_mm"])

    # --- Colour metrics on interior tablet pixels (eroded to avoid rim shadow) ---
    inner_tab = cv2.erode(tab_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    sample_mask = inner_tab > 0 if np.count_nonzero(inner_tab) > 50 else (tab_mask > 0)
    median_sat = float(np.median(s_ch[sample_mask]))
    median_val = float(np.median(v_ch[sample_mask]))

    # Lighting-normalized BGR chromaticity distance from ivory-white reference
    med_bgr = np.median(roi_bgr[sample_mask], axis=0).astype(np.float32)
    ref_bgr = np.array(rules["ref_tablet_bgr"], dtype=np.float32)
    med_norm = med_bgr / max(float(np.mean(med_bgr)), 1.0)
    ref_norm = ref_bgr / max(float(np.mean(ref_bgr)), 1.0)
    # Scaled into roughly 0..255 units for intuitive threshold interpretation
    chroma_dist = float(np.linalg.norm(med_norm - ref_norm) * 180.0)

    # Edge density inside tablet face (captures severe internal fractures)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(roi_gray, 55, 130)
    if np.count_nonzero(inner_tab) > 0:
        edge_density = float(np.count_nonzero(edges & inner_tab)) / float(np.count_nonzero(inner_tab))

    # --- RULE 2: Integrity check (broken / chipped tablet) ---
    # Note: circularity & solidity distinguish broken wedges/halves from intact circles.
    broken = (
        fill_ratio < float(rules["min_intact_area_ratio"])
        or circularity < float(rules["min_circularity"])
        or solidity < float(rules["min_solidity"])
        or edge_density > float(rules["max_internal_edge_density"])
    )

    # --- RULE 3: Colour check (wrong colour tablet) ---
    wrong_colour = (
        median_sat > float(rules["max_colour_saturation"])
        or chroma_dist > float(rules["max_ref_bgr_distance"])
    )

    if wrong_colour and broken:
        status, defect = "REJECT", "broken_and_colour"
    elif broken:
        status, defect = "REJECT", "broken"
    elif wrong_colour:
        status, defect = "REJECT", "wrong_colour"
    else:
        status, defect = "ACCEPT", "none"

    return {
        "pocket": pocket_name,
        "status": status,
        "defect": defect,
        "fill_ratio": fill_ratio,
        "circularity": circularity,
        "solidity": solidity,
        "median_sat": median_sat,
        "median_val": median_val,
        "chroma_dist": chroma_dist,
        "edge_density": edge_density,
        "diam_mm": diam_mm,
        "diam_error_mm": diam_err_mm,
    }


def inspect_strip_image(img: np.ndarray, cfg: Dict) -> Tuple[Dict, List[Dict], np.ndarray]:
    """
    Run the complete automated inspection pipeline on a loaded BGR image.
    Returns (summary_dict, pocket_results_list, annotated_bgr_image).
    """
    t0 = time.perf_counter()

    rows = int(cfg["inspection_target"]["expected_rows"])
    cols = int(cfg["inspection_target"]["expected_cols"])
    px_per_mm = float(cfg["inspection_target"]["pixels_per_mm"])
    rules = cfg["automated_rules"]

    # Stage 1: Preprocessing
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Stage 2: Strip localization
    sx, sy, sw, sh = localize_strip(gray)
    strip_roi = img[sy:sy + sh, sx:sx + sw]

    # Estimate median foil brightness from flat border strip of the card
    # (robust reference for lighting variations such as dim / bright / warm hall)
    hsv_strip = cv2.cvtColor(strip_roi, cv2.COLOR_BGR2HSV)
    border_pixels = np.concatenate([
        hsv_strip[:12, :, 2].ravel(),
        hsv_strip[-12:, :, 2].ravel(),
    ])
    foil_v_ref = float(np.median(border_pixels)) if border_pixels.size else 128.0

    # Stage 3: Pocket grid segmentation (mapped proportionally to strip card)
    margin_x = sw * (76.0 / 680.0)
    margin_y = sh * (66.0 / 260.0)
    step_x = (sw - 2.0 * margin_x) / max(cols - 1, 1)
    step_y = (sh - 2.0 * margin_y) / max(rows - 1, 1)
    box_half = int(round(min(step_x, step_y) * 0.36))

    pocket_results: List[Dict] = []
    annotated = img.copy()
    cv2.rectangle(annotated, (sx, sy), (sx + sw, sy + sh), (255, 200, 0), 2)

    missing_cnt = 0
    broken_cnt = 0
    colour_cnt = 0
    defective_names: List[str] = []
    valid_diams: List[float] = []

    # Stage 4: Rule-based check on every pocket
    for r in range(rows):
        for c in range(cols):
            pname = f"R{r+1}C{c+1}"
            cx = int(round(sx + margin_x + c * step_x))
            cy = int(round(sy + margin_y + r * step_y))
            x0 = max(0, cx - box_half)
            y0 = max(0, cy - box_half)
            x1 = min(img.shape[1], cx + box_half)
            y1 = min(img.shape[0], cy + box_half)

            p_res = inspect_single_pocket(img[y0:y1, x0:x1], pname, foil_v_ref, rules, px_per_mm)
            pocket_results.append(p_res)

            if p_res["status"] == "ACCEPT":
                col = (40, 210, 60)  # Green = OK
                tag = f"{pname}:OK"
                valid_diams.append(p_res["diam_mm"])
            else:
                col = (30, 30, 240)  # Red = DEFECT
                tag = f"{pname}:{p_res['defect']}"
                defective_names.append(f"{pname}:{p_res['defect']}")
                if "missing" in p_res["defect"]:
                    missing_cnt += 1
                if "broken" in p_res["defect"]:
                    broken_cnt += 1
                if "colour" in p_res["defect"]:
                    colour_cnt += 1

            cv2.rectangle(annotated, (x0, y0), (x1, y1), col, 2)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
            ly = max(th + 38, y0 - 3)
            cv2.rectangle(annotated, (x0, ly - th - 4), (x0 + tw + 6, ly + 2), col, -1)
            cv2.putText(annotated, tag, (x0 + 3, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 255, 255), 1, cv2.LINE_AA)

    elapsed_sec = time.perf_counter() - t0
    elapsed_ms = elapsed_sec * 1000.0

    # Stage 5: Strip-level decision & simulated reject gate output
    is_reject = len(defective_names) > 0
    pred_label = "REJECT" if is_reject else "ACCEPT"
    pred_code = 1 if is_reject else 0
    gate_signal = 1 if is_reject else 0

    if not is_reject:
        primary_defect = "none"
    elif missing_cnt and not broken_cnt and not colour_cnt:
        primary_defect = "missing"
    elif broken_cnt and not missing_cnt and not colour_cnt:
        primary_defect = "broken"
    elif colour_cnt and not missing_cnt and not broken_cnt:
        primary_defect = "wrong_colour"
    else:
        primary_defect = "multiple"

    banner_col = (25, 25, 200) if is_reject else (25, 145, 35)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 34), banner_col, -1)
    banner_text = (
        f"AUTO: {pred_label} | Gate={gate_signal} | "
        f"Defects={len(defective_names)} ({primary_defect}) | {elapsed_ms:.2f} ms"
    )
    cv2.putText(annotated, banner_text, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

    summary = {
        "predicted_code": pred_code,
        "predicted_label": pred_label,
        "reject_gate_signal": gate_signal,
        "primary_defect": primary_defect,
        "defective_pockets": ";".join(defective_names) if defective_names else "none",
        "total_pockets_checked": len(pocket_results),
        "missing_count": missing_cnt,
        "broken_count": broken_cnt,
        "wrong_colour_count": colour_cnt,
        "strip_width_mm": sw / px_per_mm,
        "strip_height_mm": sh / px_per_mm,
        "mean_tablet_diam_mm": float(np.mean(valid_diams)) if valid_diams else 0.0,
        "processing_time_ms": elapsed_ms,
        "processing_time_sec": elapsed_sec,
        "meets_4sps_budget": elapsed_sec <= float(cfg["inspection_target"]["max_time_per_strip_sec"]),
    }
    return summary, pocket_results, annotated


def run_automated_pipeline(root: Path) -> None:
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    unseen_dir = root / cfg["paths"]["unseen_dir"]
    out_dir = root / cfg["paths"]["automated_results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(root / cfg["paths"]["labels_csv"])
    images = list_strip_images(dataset_dir)
    if not images:
        raise FileNotFoundError(f"No strip images found in {dataset_dir}")

    # Pre-load warm-up call so one-time OpenCV allocation doesn't distort first latency
    first_img = cv2.imread(str(images[0]))
    if first_img is not None:
        inspect_strip_image(first_img, cfg)

    decision_rows = []
    pocket_rows = []
    loaded_images: List[Tuple[str, np.ndarray]] = []

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        loaded_images.append((img_path.name, img))
        summary, pockets, annotated = inspect_strip_image(img, cfg)
        gt_cond, gt_type = labels.get(img_path.name, ("", ""))
        is_correct = (summary["predicted_label"] == gt_cond) if gt_cond else ""

        cv2.imwrite(str(out_dir / f"annotated_{img_path.name}"), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        decision_rows.append({
            "image": img_path.name,
            "predicted_code": summary["predicted_code"],
            "predicted_label": summary["predicted_label"],
            "reject_gate_signal": summary["reject_gate_signal"],
            "primary_defect": summary["primary_defect"],
            "defective_pockets": summary["defective_pockets"],
            "total_pockets_checked": summary["total_pockets_checked"],
            "missing_count": summary["missing_count"],
            "broken_count": summary["broken_count"],
            "wrong_colour_count": summary["wrong_colour_count"],
            "strip_width_mm": f"{summary['strip_width_mm']:.2f}",
            "strip_height_mm": f"{summary['strip_height_mm']:.2f}",
            "mean_tablet_diam_mm": f"{summary['mean_tablet_diam_mm']:.2f}",
            "processing_time_ms": f"{summary['processing_time_ms']:.3f}",
            "processing_time_sec": f"{summary['processing_time_sec']:.6f}",
            "meets_4sps_budget": "YES" if summary["meets_4sps_budget"] else "NO",
            "ground_truth": gt_cond,
            "gt_defect_type": gt_type,
            "correct": "YES" if is_correct is True else ("NO" if is_correct is False else ""),
        })

        for p in pockets:
            pocket_rows.append({
                "image": img_path.name,
                "pocket": p["pocket"],
                "status": p["status"],
                "defect": p["defect"],
                "fill_ratio": f"{p['fill_ratio']:.4f}",
                "circularity": f"{p['circularity']:.4f}",
                "solidity": f"{p['solidity']:.4f}",
                "median_sat": f"{p['median_sat']:.2f}",
                "median_val": f"{p['median_val']:.2f}",
                "chroma_dist": f"{p['chroma_dist']:.2f}",
                "edge_density": f"{p['edge_density']:.4f}",
                "diam_mm": f"{p['diam_mm']:.2f}",
                "diam_error_mm": f"{p['diam_error_mm']:+.2f}",
            })

    with open(out_dir / "automated_decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
        w.writeheader()
        w.writerows(decision_rows)

    with open(out_dir / "pocket_measurements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=POCKET_FIELDS)
        w.writeheader()
        w.writerows(pocket_rows)

    # Multi-pass repeatability check (determinism & steady-state timing)
    n_passes = int(cfg["automated_rules"]["repeatability_passes"])
    pass_preds: Dict[int, Dict[str, int]] = {}
    rep_rows = []
    for p_idx in range(1, n_passes + 1):
        pass_preds[p_idx] = {}
        for fname, img in loaded_images:
            summary, _, _ = inspect_strip_image(img, cfg)
            pass_preds[p_idx][fname] = summary["predicted_code"]
            rep_rows.append({
                "pass": p_idx,
                "image": fname,
                "predicted_code": summary["predicted_code"],
                "predicted_label": summary["predicted_label"],
                "processing_time_ms": f"{summary['processing_time_ms']:.3f}",
            })

    with open(out_dir / "repeatability_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pass", "image", "predicted_code", "predicted_label", "processing_time_ms"])
        w.writeheader()
        w.writerows(rep_rows)

    # Check exact agreement across all passes
    base = pass_preds[1]
    identical = sum(
        1 for p_idx in range(2, n_passes + 1)
        for fname in base
        if pass_preds[p_idx][fname] == base[fname]
    )
    total_cmp = max(1, (n_passes - 1) * len(base))
    repeat_pct = (identical / total_cmp) * 100.0

    # Summary print
    ms_vals = [float(r["processing_time_ms"]) for r in decision_rows]
    correct_cnt = sum(1 for r in decision_rows if r["correct"] == "YES")
    graded_cnt = sum(1 for r in decision_rows if r["correct"] in ("YES", "NO"))
    acc_pct = (correct_cnt / graded_cnt * 100.0) if graded_cnt else 0.0
    max_sps = 1000.0 / float(np.mean(ms_vals)) if np.mean(ms_vals) > 0 else 0.0

    print(f"[OK] Inspected {len(decision_rows)} strips -> {out_dir}")
    print(f"     Accuracy vs labels.csv : {correct_cnt}/{graded_cnt} ({acc_pct:.1f}%)")
    print(f"     Repeatability ({n_passes} passes): {repeat_pct:.1f}% identical decisions")
    print(
        f"     Processing latency     : mean={np.mean(ms_vals):.2f} ms | "
        f"median={np.median(ms_vals):.2f} ms | max={np.max(ms_vals):.2f} ms "
        f"(~{max_sps:.1f} strips/s vs 4.0 strips/s target)"
    )

    # --- Unseen-defect stress test ---
    unseen_images = list_strip_images(unseen_dir) if unseen_dir.exists() else []
    if unseen_images:
        unseen_labels = load_labels(
            root / cfg["paths"]["unseen_labels_csv"],
            key_col="image",
            cond_col="expected_condition",
            type_col="unseen_defect_type",
        )
        unseen_rows = []
        for img_path in unseen_images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            summary, _, annotated = inspect_strip_image(img, cfg)
            exp_cond, u_type = unseen_labels.get(img_path.name, ("", ""))
            cv2.imwrite(str(out_dir / f"unseen_annotated_{img_path.name}"), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if summary["predicted_label"] == exp_cond:
                outcome = "CORRECT"
            elif exp_cond == "REJECT" and summary["predicted_label"] == "ACCEPT":
                outcome = "MISSED_DEFECT (FN)"
            else:
                outcome = "FALSE_ALARM (FP)"

            unseen_rows.append({
                "image": img_path.name,
                "unseen_defect_type": u_type,
                "expected_condition": exp_cond,
                "rule_prediction": summary["predicted_label"],
                "detected_label": summary["primary_defect"],
                "defective_pockets": summary["defective_pockets"],
                "processing_time_ms": f"{summary['processing_time_ms']:.3f}",
                "outcome": outcome,
            })

        with open(out_dir / "unseen_defect_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(unseen_rows[0].keys()))
            w.writeheader()
            w.writerows(unseen_rows)

        print("\n[Unseen Defect Stress Test]")
        for r in unseen_rows:
            print(
                f"  {r['image']:32s} | exp={r['expected_condition']:6s} | "
                f"pred={r['rule_prediction']:6s} | {r['outcome']}"
            )


if __name__ == "__main__":
    run_automated_pipeline(Path(__file__).resolve().parent)
