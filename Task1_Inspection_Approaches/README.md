# Computer Vision — Task 1: Tablet Strip Inspection Comparison

Complete, commented Python / OpenCV implementation comparing three pharmaceutical tablet-strip inspection approaches plus a Vision–Language Model (VLM) validation harness for a **4 strips/second (≤ 250 ms/strip)** production line.

## Project Structure

```text
Computer_Vision_Task1/
├── config.json                     # Calibration (px/mm), rule thresholds, target speed, VLM prompt
├── requirements.txt                # Python dependencies
├── .gitignore
├── run_all.py                      # One-command runner for reproducible execution
├── generate_synthetic_dataset.py   # Generates 30 synthetic strips + 5 unseen-defect strips
├── manual_inspection.py            # Approach A: 3 evaluators × 2 rounds interactive logger
├── image_assisted.py               # Approach B: OpenCV enhance (equalizeHist, resize, zoom) + logger
├── automated_inspection.py         # Approach C: Rule-based CV, mm metrology, repeatability, unseen test
├── vlm_validation.py               # VLM validation on 10 balanced images with a fixed prompt
├── analyze_metrics.py              # Cohen's kappa, confusion matrix, 8-h shift capacity, charts & report
├── dataset/                        # strip_01.jpg ... strip_30.jpg + labels.csv
├── unseen_defect_test/             # 5 unprogrammed defect strips + unseen_labels.csv
├── enhanced_images/                # Approach B enhanced & 2×2 comparison images + timing CSV
├── manual_results/                 # manual_decisions.csv & assisted_decisions.csv
├── automated_results/              # Annotated strips, decisions, pocket measurements, repeatability & unseen CSVs
├── vlm_results/                    # Fixed prompt, selected 10-image pack & vlm_decisions.csv
└── reports/                        # results_summary.md + PNG charts for the report
```

> **Data Integrity Notice:** `generate_synthetic_dataset.py` tags every generated image as `synthetic_simulated` in `dataset/labels.csv`. Always disclose simulated images clearly in your report. To run on real photos, replace `dataset/strip_01.jpg`–`strip_30.jpg` and update `dataset/labels.csv`, then re-run `python run_all.py`.

---

## Step-by-Step Execution Guide

### 1. Install dependencies (optional if already installed)
```powershell
pip install -r requirements.txt
```

### 2. Run the automated pipeline (Dataset + B Enhancement + C Automated + VLM Pack + Metrics/Charts)
```powershell
python run_all.py
```
This automatically generates:
- `dataset/` (30 strips + `labels.csv`) and `unseen_defect_test/` (5 strips + `unseen_labels.csv`)
- `enhanced_images/` (enhanced images, 2×2 comparison panels, `enhancement_timing.csv`)
- `automated_results/` (annotated outputs, `automated_decisions.csv`, `pocket_measurements.csv`, `repeatability_log.csv`, `unseen_defect_results.csv`)
- `vlm_results/` (10 balanced strip images, fixed prompt, `vlm_decisions.csv` template)
- `reports/results_summary.md` and 4 PNG charts

### 3. Record REAL human grading — Approach A (3 evaluators × 2 rounds)
Each evaluator runs Round 1 and Round 2 independently (order is randomized per round, resume-safe):
```powershell
python manual_inspection.py --evaluator E1 --round 1
python manual_inspection.py --evaluator E1 --round 2
python manual_inspection.py --evaluator E2 --round 1
python manual_inspection.py --evaluator E2 --round 2
python manual_inspection.py --evaluator E3 --round 1
python manual_inspection.py --evaluator E3 --round 2
python manual_inspection.py --status
```
Add `--cli-only` if you prefer entering decisions purely in the terminal.

### 4. Record REAL human grading — Approach B (Image-Assisted)
```powershell
python image_assisted.py --evaluator E1 --round 1
python image_assisted.py --evaluator E1 --round 2
python image_assisted.py --evaluator E2 --round 1
python image_assisted.py --evaluator E2 --round 2
python image_assisted.py --evaluator E3 --round 1
python image_assisted.py --evaluator E3 --round 2
python image_assisted.py --status
```

### 5. Run live Vision–Language Model validation (10 images, fixed prompt, 2 passes)
Choose whichever backend is available on your machine:
```powershell
# Local Ollama (LLaVA / Llama Vision)
python vlm_validation.py --backend ollama --model llava

# Google Gemini API (requires $env:GEMINI_API_KEY)
python vlm_validation.py --backend gemini --model gemini-2.5-flash

# OpenAI Vision API (requires $env:OPENAI_API_KEY)
python vlm_validation.py --backend openai --model gpt-4o-mini

# Local HuggingFace Florence-2 (requires torch + transformers)
python vlm_validation.py --backend florence2 --model microsoft/Florence-2-base
```

### 6. Recompute Cohen's Kappa, all tables, and charts after human/VLM runs
```powershell
python analyze_metrics.py
```
Updated paste-ready tables will be written to `reports/results_summary.md`.

---

## Uploading to GitHub (when ready)
```powershell
git init
git add .
git commit -m "Implement Task 1 tablet strip CV inspection comparison"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```
