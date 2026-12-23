"""
analyze_metrics.py
------------------
Aggregates results across Approaches A (Manual), B (Image-Assisted),
C (Automated Rule-Based CV), and VLM validation to produce:
  - Inter-rater & intra-rater Cohen's kappa (exact formula, cross-checked
    with scikit-learn if installed)
  - Accuracy, Precision, Recall, F1, Confusion Matrix for Approach C
  - Repeatability & latency vs the 0.25 s/strip (4 strips/s) target
  - 8-hour shift manual capacity limits & staffing analysis
  - Unseen-defect stress-test breakdown
  - Matplotlib charts saved in `reports/`
  - Paste-ready markdown tables in `reports/results_summary.md`

HONESTY GUARANTEE:
  If human grading CSVs (Approach A/B) or live VLM outputs are not yet
  populated, this script reports `PENDING` clearly — it never fabricates
  evaluator scores, timings, or model predictions.
"""

import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def compute_cohens_kappa(y1: List[int], y2: List[int]) -> Optional[float]:
    """
    Compute Cohen's kappa:  kappa = (Po - Pe) / (1 - Pe)
    Cross-checks against sklearn.metrics.cohen_kappa_score when installed.
    """
    if len(y1) == 0 or len(y1) != len(y2):
        return None
    n = len(y1)
    labels = sorted(set(y1) | set(y2))
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    if len(labels) == 1:
        # Both raters assigned the exact same single class to every item
        kappa = 1.0
    else:
        pe = sum(
            (sum(1 for a in y1 if a == lbl) / n) * (sum(1 for b in y2 if b == lbl) / n)
            for lbl in labels
        )
        if abs(1.0 - pe) < 1e-12:
            kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
        else:
            kappa = (po - pe) / (1.0 - pe)

    try:
        from sklearn.metrics import cohen_kappa_score
        sk_k = float(cohen_kappa_score(y1, y2))
        if not math.isnan(sk_k) and abs(sk_k - kappa) > 1e-6:
            return sk_k
    except ImportError:
        pass
    return float(kappa)


def load_csv_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze_rater_csv(csv_path: Path, evaluators: List[str], time_col: str) -> Dict:
    """Compute inter-rater & intra-rater Cohen's kappa and timing for A or B."""
    rows = [r for r in load_csv_rows(csv_path) if r.get("decision_code", "").strip() in ("0", "1")]
    if not rows:
        return {"available": False, "row_count": 0}

    data: Dict[Tuple[str, int], Dict[str, int]] = {}
    times: List[float] = []
    for r in rows:
        key = (r["evaluator"], int(r["round"]))
        data.setdefault(key, {})[r["image"]] = int(r["decision_code"])
        try:
            times.append(float(r[time_col]))
        except (KeyError, ValueError):
            pass

    def pair_kappa(k1: Tuple[str, int], k2: Tuple[str, int]) -> Optional[float]:
        d1, d2 = data.get(k1, {}), data.get(k2, {})
        common = sorted(set(d1) & set(d2))
        if len(common) < 2:
            return None
        return compute_cohens_kappa([d1[i] for i in common], [d2[i] for i in common])

    inter_r1 = {
        f"{evaluators[i]} vs {evaluators[j]} (R1)": pair_kappa((evaluators[i], 1), (evaluators[j], 1))
        for i in range(len(evaluators))
        for j in range(i + 1, len(evaluators))
    }
    intra = {
        f"{ev} (R1 vs R2)": pair_kappa((ev, 1), (ev, 2))
        for ev in evaluators
    }
    return {
        "available": True,
        "row_count": len(rows),
        "inter_r1": inter_r1,
        "intra": intra,
        "mean_time_sec": float(np.mean(times)) if times else None,
        "median_time_sec": float(np.median(times)) if times else None,
        "strips_per_sec": (1.0 / float(np.mean(times))) if times and np.mean(times) > 0 else None,
    }


def analyze_automated(auto_csv: Path, rep_csv: Path, unseen_csv: Path) -> Dict:
    rows = load_csv_rows(auto_csv)
    if not rows:
        return {"available": False}

    tp = tn = fp = fn = 0
    ms_vals = []
    diams = []
    by_class: Dict[str, List[bool]] = {}
    for r in rows:
        gt = r["ground_truth"]
        pred = r["predicted_label"]
        ms_vals.append(float(r["processing_time_ms"]))
        if float(r["mean_tablet_diam_mm"]) > 0:
            diams.append(float(r["mean_tablet_diam_mm"]))
        dtype = r.get("gt_defect_type", "unknown")
        by_class.setdefault(dtype, []).append(pred == gt)
        if gt == "REJECT" and pred == "REJECT":
            tp += 1
        elif gt == "ACCEPT" and pred == "ACCEPT":
            tn += 1
        elif gt == "ACCEPT" and pred == "REJECT":
            fp += 1
        elif gt == "REJECT" and pred == "ACCEPT":
            fn += 1

    total = max(1, tp + tn + fp + fn)
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Repeatability check from multi-pass log
    rep_rows = load_csv_rows(rep_csv)
    repeat_pct = None
    repeat_kappa = None
    n_passes = 0
    if rep_rows:
        passes: Dict[int, Dict[str, int]] = {}
        for r in rep_rows:
            passes.setdefault(int(r["pass"]), {})[r["image"]] = int(r["predicted_code"])
        n_passes = len(passes)
        if n_passes >= 2:
            p_ids = sorted(passes)
            base = passes[p_ids[0]]
            common = sorted(base)
            matches = 0
            total_c = 0
            kappas = []
            for pid in p_ids[1:]:
                y1 = [base[i] for i in common]
                y2 = [passes[pid][i] for i in common]
                matches += sum(1 for a, b in zip(y1, y2) if a == b)
                total_c += len(common)
                k = compute_cohens_kappa(y1, y2)
                if k is not None:
                    kappas.append(k)
            repeat_pct = (matches / total_c) * 100.0 if total_c else None
            repeat_kappa = float(np.mean(kappas)) if kappas else None

    unseen_rows = load_csv_rows(unseen_csv)
    mean_ms = float(np.mean(ms_vals))
    return {
        "available": True,
        "count": len(rows),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "mean_ms": mean_ms,
        "median_ms": float(np.median(ms_vals)),
        "min_ms": float(np.min(ms_vals)),
        "max_ms": float(np.max(ms_vals)),
        "p95_ms": float(np.percentile(ms_vals, 95)),
        "std_ms": float(np.std(ms_vals)),
        "strips_per_sec": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
        "mean_diam_mm": float(np.mean(diams)) if diams else 0.0,
        "by_class": {k: (sum(v), len(v)) for k, v in by_class.items()},
        "repeat_passes": n_passes,
        "repeat_pct": repeat_pct,
        "repeat_kappa": repeat_kappa,
        "unseen_rows": unseen_rows,
    }


def analyze_vlm(vlm_csv: Path) -> Dict:
    rows = [r for r in load_csv_rows(vlm_csv) if r.get("parsed_decision", "").strip() != ""]
    if not rows:
        return {"available": False}
    run1 = {r["image"]: r for r in rows if int(r["run"]) == 1}
    run2 = {r["image"]: r for r in rows if int(r["run"]) == 2}
    common = sorted(set(run1) & set(run2))
    agree_pct = None
    rep_kappa = None
    if common:
        c1 = [int(run1[i]["decision_code"]) for i in common]
        c2 = [int(run2[i]["decision_code"]) for i in common]
        agree_pct = sum(1 for a, b in zip(c1, c2) if a == b) / len(common) * 100.0
        rep_kappa = compute_cohens_kappa(c1, c2)

    latencies = [float(r["latency_sec"]) for r in rows if r.get("latency_sec")]
    r1_correct = sum(1 for r in run1.values() if r.get("correct_vs_gt") == "YES")
    r1_mentions = sum(1 for r in run1.values() if r.get("mentions_defect_term") == "YES")
    return {
        "available": True,
        "model": rows[0].get("model", ""),
        "backend": rows[0].get("backend", ""),
        "images": len(run1),
        "accuracy_r1": r1_correct / max(1, len(run1)),
        "explain_rate_r1": r1_mentions / max(1, len(run1)),
        "mean_latency_sec": float(np.mean(latencies)) if latencies else None,
        "repeat_agree_pct": agree_pct,
        "repeat_kappa": rep_kappa,
    }


def plot_charts(reports_dir: Path, auto: Dict, enh_rows: List[Dict], shift_hours: float, target_sps: float) -> None:
    plt.rcParams.update({"font.size": 10, "figure.dpi": 140})

    # 1. Processing time per strip vs 250 ms budget (4 strips/s)
    if auto["available"] and enh_rows:
        enh_ms = [float(r["total_enhance_ms"]) for r in enh_rows]
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        labels = ["Approach B\n(OpenCV Enhance Only*)", "Approach C\n(Automated Full Check)", "Required Budget\n(4 strips/sec)"]
        values = [float(np.mean(enh_ms)), auto["mean_ms"], 1000.0 / target_sps]
        colors = ["#3b82f6", "#10b981", "#ef4444"]
        bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="#1f2937", linewidth=0.8)
        ax.axhline(1000.0 / target_sps, color="#ef4444", linestyle="--", linewidth=1.3, label="250 ms / strip limit (4 strips/s)")
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.2f} ms", ha="center", va="bottom", fontweight="bold")
        ax.set_ylabel("Time per Strip (ms)")
        ax.set_title("Per-Strip Processing Latency vs. 4 Strips/Second Target")
        ax.set_ylim(0, max(values) * 1.2)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.text(0.01, -0.17, "*Approach B excludes human viewing/decision time (typically seconds per strip).",
                transform=ax.transAxes, fontsize=8.5, color="#4b5563")
        fig.tight_layout()
        fig.savefig(reports_dir / "processing_time_vs_target.png")
        plt.close(fig)

    # 2. Confusion matrix for Approach C
    if auto["available"]:
        cm = np.array([[auto["tn"], auto["fp"]], [auto["fn"], auto["tp"]]])
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: ACCEPT", "Pred: REJECT"])
        ax.set_yticklabels(["Actual: ACCEPT", "Actual: REJECT"])
        ax.set_title(f"Approach C Confusion Matrix (N={auto['count']})")
        tag_map = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                txt_col = "white" if cm[r, c] > thresh else "#111827"
                ax.text(c, r, f"{tag_map[(r, c)]}\n{cm[r, c]}", ha="center", va="center", color=txt_col, fontsize=13, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(reports_dir / "automated_confusion_matrix.png")
        plt.close(fig)

    # 3. Accuracy breakdown by defect category + unseen stress test
    if auto["available"]:
        cats = []
        pcts = []
        bar_cols = []
        for k, nice in [("none", "Normal\n(ACCEPT)"), ("missing", "Missing\n(Programmed)"), ("broken", "Broken\n(Programmed)"), ("wrong_colour", "Wrong Colour\n(Programmed)")]:
            if k in auto["by_class"]:
                ok, tot = auto["by_class"][k]
                cats.append(f"{nice}\n({ok}/{tot})")
                pcts.append(ok / max(1, tot) * 100.0)
                bar_cols.append("#10b981")
        if auto["unseen_rows"]:
            ok_u = sum(1 for r in auto["unseen_rows"] if r["outcome"] == "CORRECT")
            tot_u = len(auto["unseen_rows"])
            cats.append(f"Unseen Defects\n(Not Programmed)\n({ok_u}/{tot_u})")
            pcts.append(ok_u / max(1, tot_u) * 100.0)
            bar_cols.append("#f59e0b")
        fig, ax = plt.subplots(figsize=(8.6, 4.7))
        bars = ax.bar(cats, pcts, color=bar_cols, width=0.58, edgecolor="#1f2937", linewidth=0.8)
        for b, v in zip(bars, pcts):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontweight="bold")
        ax.set_ylabel("Correct Classification Rate (%)")
        ax.set_ylim(0, 118)
        ax.set_title("Approach C: Programmed Defect Detection vs. Unseen Defect Stress Test")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        fig.tight_layout()
        fig.savefig(reports_dir / "defect_detection_breakdown.png")
        plt.close(fig)

    # 4. 8-hour shift manual capacity limits
    shift_sec = shift_hours * 3600.0
    required_strips = shift_sec * target_sps
    # Illustrative sustained human inspection times (sec/strip)
    rates = [("Target Line\n(0.25 s/strip)", 0.25), ("Fast Human\n(1.5 s/strip)", 1.5),
             ("Typical Human\n(2.5 s/strip)", 2.5), ("Careful Human\n(4.0 s/strip)", 4.0)]
    labels_s = [x[0] for x in rates]
    strips_shift = [shift_sec / x[1] for x in rates]
    cols_s = ["#ef4444", "#60a5fa", "#3b82f6", "#1d4ed8"]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bars = ax.bar(labels_s, strips_shift, color=cols_s, width=0.55, edgecolor="#1f2937", linewidth=0.8)
    ax.axhline(required_strips, color="#ef4444", linestyle="--", linewidth=1.3, label=f"Required: {int(required_strips):,} strips / {int(shift_hours)}h shift")
    for b, v in zip(bars, strips_shift):
        ax.text(b.get_x() + b.get_width() / 2, v + 2500, f"{int(v):,}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Strips Inspected by 1 Inspector / 8-h Shift")
    ax.set_title("8-Hour Shift Capacity: Required Throughput vs. Single Manual Inspector")
    ax.set_ylim(0, required_strips * 1.22)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(reports_dir / "shift_capacity_comparison.png")
    plt.close(fig)


def fmt_val(v: Optional[float], fmt: str = ".3f", fallback: str = "PENDING") -> str:
    return fallback if v is None else format(v, fmt)


def write_summary_markdown(
    reports_dir: Path,
    cfg: Dict,
    manual: Dict,
    assisted: Dict,
    enh_rows: List[Dict],
    auto: Dict,
    vlm: Dict,
) -> Path:
    shift_hours = float(cfg["inspection_target"]["shift_hours"])
    target_sps = float(cfg["inspection_target"]["required_strips_per_second"])
    budget_ms = 1000.0 / target_sps
    shift_sec = shift_hours * 3600.0
    required_strips = int(shift_sec * target_sps)
    enh_mean_ms = float(np.mean([float(r["total_enhance_ms"]) for r in enh_rows])) if enh_rows else None
    enh_sps = (1000.0 / enh_mean_ms) if enh_mean_ms and enh_mean_ms > 0 else None

    lines = [
        "# Executed Results Summary — Task 1 (Tablet Strip Inspection)",
        "",
        "> **Data Provenance Note:** The 30 baseline images (`dataset/strip_01.jpg`–`strip_30.jpg`) and 5 unseen-defect stress-test images (`unseen_defect_test/`) were generated synthetically (`synthetic_simulated`) for reproducible benchmarking. Human evaluator runs (Approaches A & B) and live VLM API/local inference remain marked `PENDING` until actually executed — no values are fabricated.",
        "",
        "## 1. Agreement & Timing Comparison Table",
        "",
        "| Approach | Processing Time / Strip | Throughput (strips/s) | Meets 4 strips/s (≤250 ms)? | Accuracy vs Labels | Repeatability / Agreement |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **A. Manual Inspection** | {fmt_val(manual.get('mean_time_sec'), '.2f', 'PENDING (human run)')}{'' if manual.get('mean_time_sec') is None else ' s'} | {fmt_val(manual.get('strips_per_sec'), '.2f', 'PENDING')} | PENDING (expected NO for 1 inspector) | PENDING | Cohen's κ: see Table 2 |",
        f"| **B. Image-Assisted (OpenCV + Human)** | OpenCV: {fmt_val(enh_mean_ms, '.2f')} ms + Human: {fmt_val(assisted.get('mean_time_sec'), '.2f', 'PENDING')}{'' if assisted.get('mean_time_sec') is None else ' s'} | OpenCV only: {fmt_val(enh_sps, '.1f')} | NO (bottlenecked by human decision) | PENDING | Cohen's κ: see Table 2 |",
        f"| **C. Automated Rule-Based CV** | **{auto['mean_ms']:.2f} ms** (median {auto['median_ms']:.2f} ms, max {auto['max_ms']:.2f} ms) | **{auto['strips_per_sec']:.1f} strips/s** | **{'YES' if auto['mean_ms'] <= budget_ms else 'NO'}** ({budget_ms/auto['mean_ms']:.1f}× faster than budget) | **{auto['accuracy']*100:.1f}%** ({auto['tp']+auto['tn']}/{auto['count']}) | **{auto['repeat_pct']:.1f}%** identical across {auto['repeat_passes']} passes (κ = {fmt_val(auto['repeat_kappa'], '.3f')}) |",
        "",
        "## 2. Cohen's Kappa Agreement Table (Manual & Image-Assisted)",
        "",
        "| Comparison Pair | Approach A (Manual) κ | Approach B (Image-Assisted) κ |",
        "| :--- | :--- | :--- |",
    ]
    evals = cfg["manual_protocol"]["evaluators"]
    for i in range(len(evals)):
        for j in range(i + 1, len(evals)):
            label = f"{evals[i]} vs {evals[j]} (R1)"
            ka = manual.get("inter_r1", {}).get(label) if manual["available"] else None
            kb = assisted.get("inter_r1", {}).get(label) if assisted["available"] else None
            lines.append(f"| Inter-rater: {label} | {fmt_val(ka)} | {fmt_val(kb)} |")
    for ev in evals:
        label = f"{ev} (R1 vs R2)"
        ka = manual.get("intra", {}).get(label) if manual["available"] else None
        kb = assisted.get("intra", {}).get(label) if assisted["available"] else None
        lines.append(f"| Intra-rater: {label} | {fmt_val(ka)} | {fmt_val(kb)} |")

    lines += [
        "",
        "## 3. Approach C (Automated Rule-Based) Detailed Metrics",
        "",
        f"- **Confusion Matrix (N = {auto['count']}):** TP = {auto['tp']}, TN = {auto['tn']}, FP = {auto['fp']}, FN = {auto['fn']}",
        f"- **Accuracy:** {auto['accuracy']*100:.1f}%",
        f"- **Precision (Reject):** {auto['precision']*100:.1f}%",
        f"- **Recall / Sensitivity (Defect Catch Rate):** {auto['recall']*100:.1f}%",
        f"- **Specificity (Normal Pass Rate):** {auto['specificity']*100:.1f}%",
        f"- **F1-Score:** {auto['f1']:.3f}",
        f"- **Timing Stats (ms/strip):** min = {auto['min_ms']:.2f}, mean = {auto['mean_ms']:.2f}, median = {auto['median_ms']:.2f}, p95 = {auto['p95_ms']:.2f}, max = {auto['max_ms']:.2f}, std = {auto['std_ms']:.2f}",
        f"- **Measured Intact Tablet Diameter:** {auto['mean_diam_mm']:.2f} mm (at {cfg['inspection_target']['pixels_per_mm']} px/mm calibration)",
        "",
        "### Programmed Class Accuracy",
        "",
        "| Class | Correct / Total | Rate |",
        "| :--- | :--- | :--- |",
    ]
    for k, (ok, tot) in auto["by_class"].items():
        lines.append(f"| `{k}` | {ok} / {tot} | {ok/max(1,tot)*100:.1f}% |")

    lines += [
        "",
        "## 4. Unseen-Defect Stress Test (Rule-Based Blind Spots)",
        "",
        "| Test Image | Unseen Defect | Expected | Rule Prediction | Outcome |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in auto.get("unseen_rows", []):
        lines.append(f"| `{r['image']}` | `{r['unseen_defect_type']}` | {r['expected_condition']} | {r['rule_prediction']} | **{r['outcome']}** |")

    lines += [
        "",
        "## 5. Manual Inspection Capacity Limits (8-Hour Shift at 4 strips/s)",
        "",
        f"- **Shift duration:** {int(shift_hours)} hours = **{int(shift_sec):,} seconds**",
        f"- **Required throughput:** {int(shift_sec):,} × {target_sps:.0f} strips/s = **{required_strips:,} strips/shift**",
        f"- **Available time per strip:** **0.25 s (250 ms)**",
        "",
        "| Inspection Rate Scenario | Time / Strip | Max Strips / 1 Inspector / 8h | Inspectors Needed (No Breaks) | Inspectors Needed (+15% Relief/Fatigue) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for name, sec in [("Fast sustained human", 1.5), ("Typical human", 2.5), ("Careful human", 4.0)]:
        max_one = int(shift_sec / sec)
        n_raw = math.ceil(required_strips / max_one)
        n_relief = math.ceil(n_raw * 1.15)
        lines.append(f"| {name} | {sec:.1f} s | {max_one:,} | {n_raw} | {n_relief} |")

    lines += [
        "",
        "## 6. Vision–Language Model (VLM) Validation Summary (10 Images)",
        "",
        "| Feature | Result |",
        "| :--- | :--- |",
        f"| Fixed prompt | `{cfg['vlm']['fixed_prompt']}` |",
    ]
    if vlm["available"]:
        rep_str = "PENDING (Run 2 not yet executed)"
        if vlm["repeat_agree_pct"] is not None:
            rep_str = f"{vlm['repeat_agree_pct']:.1f}% (κ = {fmt_val(vlm['repeat_kappa'])})"
        lat_str = "N/A (interactive multimodal review)"
        if vlm["mean_latency_sec"] is not None:
            lat_str = f"{vlm['mean_latency_sec']:.2f} s/image"
        lines += [
            f"| Model / Backend | `{vlm['model']}` (`{vlm['backend']}`) |",
            f"| Accuracy (Run 1 vs GT) | {vlm['accuracy_r1']*100:.1f}% ({int(round(vlm['accuracy_r1']*vlm['images']))}/{vlm['images']}) |",
            f"| Explainability (defect terms mentioned) | {vlm['explain_rate_r1']*100:.1f}% |",
            f"| Average Latency | {lat_str} |",
            f"| Repeatability (Run 1 vs Run 2) | {rep_str} |",
        ]
    else:
        lines += [
            "| Model / Backend | PENDING (10-image pack ready in `vlm_results/sample_10_images/`) |",
            "| Accuracy (Run 1 vs GT) | PENDING |",
            "| Explainability | PENDING |",
            "| Average Latency | PENDING |",
            "| Repeatability (Run 1 vs Run 2) | PENDING |",
        ]

    out_md = reports_dir / "results_summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def run_analysis(root: Path) -> None:
    cfg = load_config(root)
    manual_dir = root / cfg["paths"]["manual_results_dir"]
    auto_dir = root / cfg["paths"]["automated_results_dir"]
    enh_dir = root / cfg["paths"]["enhanced_dir"]
    vlm_dir = root / cfg["paths"]["vlm_results_dir"]
    reports_dir = root / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    evaluators = cfg["manual_protocol"]["evaluators"]
    manual = analyze_rater_csv(manual_dir / "manual_decisions.csv", evaluators, "decision_time_sec")
    assisted = analyze_rater_csv(manual_dir / "assisted_decisions.csv", evaluators, "total_time_sec")
    enh_rows = load_csv_rows(enh_dir / "enhancement_timing.csv")
    auto = analyze_automated(
        auto_dir / "automated_decisions.csv",
        auto_dir / "repeatability_log.csv",
        auto_dir / "unseen_defect_results.csv",
    )
    vlm = analyze_vlm(vlm_dir / "vlm_decisions.csv")

    if not auto["available"]:
        print("[WARN] automated_decisions.csv not found. Run automated_inspection.py first.")
        return

    plot_charts(
        reports_dir,
        auto,
        enh_rows,
        float(cfg["inspection_target"]["shift_hours"]),
        float(cfg["inspection_target"]["required_strips_per_second"]),
    )
    out_md = write_summary_markdown(reports_dir, cfg, manual, assisted, enh_rows, auto, vlm)

    print(f"[OK] Summary report written -> {out_md}")
    print(f"[OK] Charts generated in    -> {reports_dir}")
    print(f"     Approach A human rows  : {manual['row_count']}")
    print(f"     Approach B human rows  : {assisted['row_count']}")
    print(f"     Approach C accuracy    : {auto['accuracy']*100:.1f}% | mean={auto['mean_ms']:.2f} ms | {auto['strips_per_sec']:.1f} strips/s")
    print(f"     VLM live rows available: {'YES' if vlm['available'] else 'NO (template ready)'}")


if __name__ == "__main__":
    run_analysis(Path(__file__).resolve().parent)
