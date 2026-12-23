# Executed Results Summary — Task 1 (Tablet Strip Inspection)

> **Data Provenance Note:** The 30 baseline images (`dataset/strip_01.jpg`–`strip_30.jpg`) and 5 unseen-defect stress-test images (`unseen_defect_test/`) were generated synthetically (`synthetic_simulated`) for reproducible benchmarking. Human evaluator runs (Approaches A & B) and live VLM API/local inference remain marked `PENDING` until actually executed — no values are fabricated.

## 1. Agreement & Timing Comparison Table

| Approach | Processing Time / Strip | Throughput (strips/s) | Meets 4 strips/s (≤250 ms)? | Accuracy vs Labels | Repeatability / Agreement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Manual Inspection** | PENDING (human run) | PENDING | PENDING (expected NO for 1 inspector) | PENDING | Cohen's κ: see Table 2 |
| **B. Image-Assisted (OpenCV + Human)** | OpenCV: 18.35 ms + Human: PENDING | OpenCV only: 54.5 | NO (bottlenecked by human decision) | PENDING | Cohen's κ: see Table 2 |
| **C. Automated Rule-Based CV** | **64.69 ms** (median 63.71 ms, max 88.21 ms) | **15.5 strips/s** | **YES** (3.9× faster than budget) | **100.0%** (30/30) | **100.0%** identical across 5 passes (κ = 1.000) |

## 2. Cohen's Kappa Agreement Table (Manual & Image-Assisted)

| Comparison Pair | Approach A (Manual) κ | Approach B (Image-Assisted) κ |
| :--- | :--- | :--- |
| Inter-rater: E1 vs E2 (R1) | PENDING | PENDING |
| Inter-rater: E1 vs E3 (R1) | PENDING | PENDING |
| Inter-rater: E2 vs E3 (R1) | PENDING | PENDING |
| Intra-rater: E1 (R1 vs R2) | PENDING | PENDING |
| Intra-rater: E2 (R1 vs R2) | PENDING | PENDING |
| Intra-rater: E3 (R1 vs R2) | PENDING | PENDING |

## 3. Approach C (Automated Rule-Based) Detailed Metrics

- **Confusion Matrix (N = 30):** TP = 18, TN = 12, FP = 0, FN = 0
- **Accuracy:** 100.0%
- **Precision (Reject):** 100.0%
- **Recall / Sensitivity (Defect Catch Rate):** 100.0%
- **Specificity (Normal Pass Rate):** 100.0%
- **F1-Score:** 1.000
- **Timing Stats (ms/strip):** min = 52.61, mean = 64.69, median = 63.71, p95 = 82.76, max = 88.21, std = 9.03
- **Measured Intact Tablet Diameter:** 10.13 mm (at 7.0 px/mm calibration)

### Programmed Class Accuracy

| Class | Correct / Total | Rate |
| :--- | :--- | :--- |
| `missing` | 6 / 6 | 100.0% |
| `none` | 12 / 12 | 100.0% |
| `wrong_colour` | 6 / 6 | 100.0% |
| `broken` | 6 / 6 | 100.0% |

## 4. Unseen-Defect Stress Test (Rule-Based Blind Spots)

| Test Image | Unseen Defect | Expected | Rule Prediction | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| `unseen_01_hairline_crack.jpg` | `hairline_crack` | REJECT | ACCEPT | **MISSED_DEFECT (FN)** |
| `unseen_02_ink_smudge.jpg` | `ink_smudge` | REJECT | ACCEPT | **MISSED_DEFECT (FN)** |
| `unseen_03_foil_glare.jpg` | `foil_glare` | ACCEPT | REJECT | **FALSE_ALARM (FP)** |
| `unseen_04_foreign_speck.jpg` | `foreign_speck` | REJECT | ACCEPT | **MISSED_DEFECT (FN)** |
| `unseen_05_micro_chip.jpg` | `micro_chip` | REJECT | REJECT | **CORRECT** |

## 5. Manual Inspection Capacity Limits (8-Hour Shift at 4 strips/s)

- **Shift duration:** 8 hours = **28,800 seconds**
- **Required throughput:** 28,800 × 4 strips/s = **115,200 strips/shift**
- **Available time per strip:** **0.25 s (250 ms)**

| Inspection Rate Scenario | Time / Strip | Max Strips / 1 Inspector / 8h | Inspectors Needed (No Breaks) | Inspectors Needed (+15% Relief/Fatigue) |
| :--- | :--- | :--- | :--- | :--- |
| Fast sustained human | 1.5 s | 19,200 | 6 | 7 |
| Typical human | 2.5 s | 11,520 | 10 | 12 |
| Careful human | 4.0 s | 7,200 | 16 | 19 |

## 6. Vision–Language Model (VLM) Validation Summary (10 Images)

| Feature | Result |
| :--- | :--- |
| Fixed prompt | `Examine this tablet strip image. Identify whether any tablets are missing, broken or have an incorrect colour. Classify the strip as ACCEPT or REJECT and briefly explain the reason. If the image is unclear, state UNCERTAIN.` |
| Model / Backend | `Gemini-Multimodal-Interactive` (`assistant_vision_review`) |
| Accuracy (Run 1 vs GT) | 100.0% (10/10) |
| Explainability (defect terms mentioned) | 100.0% |
| Average Latency | N/A (interactive multimodal review) |
| Repeatability (Run 1 vs Run 2) | PENDING (Run 2 not yet executed) |
