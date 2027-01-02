# Task 10 — Re-apply and Adapt the Imaging Front-End

Evaluates adapting **Task 9's Balanced front-end** (`2 MP`, `0.1 ms` strobe, reflected-only) to a tougher customer specification: **`0.1 mm` defects** (`4×` finer), **`0.8 m/s` belt speed** (`2×` faster), **variable daylight**, and **reflected + back-lit transmission** imaging.

- **A. Retain + ROI (`2 MP`, `25 µs`, no hood):** `1.33 px/defect` (`< 2 px` Nyquist), `46,340` daylight-clipped px, `0%` transmission-only (`40.6%` combined) — **FAIL**
- **B. Modify (`12 MP` + hood + `12-bit`, reflected):** `3.33 px/defect`, `100%` surface, **`0%` transmission-only** (`50.0%` combined), `160 MB/s` — **PARTIAL**
- **C. Redesign (Dual-side: `2 MP` refl. + `4k` back-lit line-scan @ `27.3 kHz`, hood):** `3.41 px/defect`, **`100%` surface + `100%` transmission-only**, `0` daylight clip, `184.8 MB/s` — **SELECTED (`REDESIGN`)**

## Files

| File | Description |
|---|---|
| `adaptation_comparison.py` | Commented Python/OpenCV simulation comparing T9 baseline, A, B, and C |
| `generate_screenshots.py` | Generates all 4 comparison screenshots |
| `reports/REPORT.md` | Full Task 10 report including invalidated assumptions, limit condition & few-shot audit analysis |
| `outputs/` | Simulated reflected & transmission views |
| `results/` | CSV tables (`constraints_comparison.csv`, `blur_calculations_0p8ms.csv`, `strategy_metrics.csv`, `console_output.txt`) |
| `screenshots/` | 4 visual comparison screenshots |

## Screenshots

### 1. Adaptation Comparison Dashboard
![Dashboard](./screenshots/01_task10_adaptation_dashboard.png)

### 2. Simulated Views (Task 9 vs A vs B vs C)
![Visual Comparison](./screenshots/02_strategy_visual_comparison.png)

### 3. RETAIN / MODIFY / REDESIGN Matrix & Dual-Side Architecture
![Architecture](./screenshots/03_decision_matrix_and_architecture.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python adaptation_comparison.py
python generate_screenshots.py
```
