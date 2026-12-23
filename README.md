# ITA0513 — Computer Vision

Course lab and assignment implementations for **ITA0513 – Computer Vision**.

## Tasks

### [Task 1 — Overview and Features of Computer Vision: Compare Inspection Approaches](./Task1_Inspection_Approaches/)
Compares three pharmaceutical tablet-strip inspection approaches against a **4 strips/second (≤ 250 ms/strip)** line target, plus a 10-image Vision–Language Model (VLM) review:

- **Approach A (`manual_inspection.py`)**: Manual grading tool (3 evaluators × 2 rounds, randomized order, Cohen's kappa ready; templates included, awaiting real human input).
- **Approach B (`image_assisted.py`)**: OpenCV image enhancement (`cv2.equalizeHist` grayscale & LAB luminance, `cv2.resize`, zoom ROI, 2×2 comparison panels) — **18.35 ms/strip** enhancement time.
- **Approach C (`automated_inspection.py`)**: Rule-based automated CV with reject-gate signal, mm metrology (`7.0 px/mm`), 5-pass repeatability (**100.0%**, κ = 1.000), **30/30 (100.0%)** accuracy, **64.69 ms/strip (15.5 strips/s)**, plus a 5-image unseen-defect stress test (**1/5** caught — demonstrating blind spots).
- **VLM Review (`vlm_validation.py`)**: 10 balanced strip images with fixed prompt (supports `ollama`, `florence2`, `gemini`, `openai`; Run 1 visual review logged).
- **Full Results & Charts**: [Task1_Inspection_Approaches/reports/results_summary.md](./Task1_Inspection_Approaches/reports/results_summary.md)

> **Data Provenance Note:** The 30 strip images and 5 unseen-defect images are tagged `synthetic_simulated` in `dataset/labels.csv`.
