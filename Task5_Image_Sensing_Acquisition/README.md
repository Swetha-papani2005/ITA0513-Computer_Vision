# Task 5 (PDF Task 4) — Image Sensing and Acquisition: Compare Sensor Arrangements

Compares three camera acquisition setups for the **SafeCure Pharma** tablet blister-pack line (`0.4 m/s`, `120 × 90 mm` FOV, `0.4 mm` smallest defect, `100 Hz` ambient flicker):

- **A. Area-scan rolling-shutter CMOS** (continuous lighting with `100 Hz` flicker, `T_read = 16.67 ms`)
- **B. Area-scan global-shutter CMOS with `0.1 ms` LED strobe** (**Recommended**)
- **C. Line-scan camera** (`4,000 lines/s` at `0.10 mm/px`, encoder-synced vs unsynced `±10%` belt speed)

## Key Outputs

| File | Description |
|---|---|
| `sensor_simulation.py` | Commented Python/OpenCV physics simulation & quantitative defect tests |
| `generate_screenshots.py` | Generates all 4 comparison screenshots from measured results |
| `reports/REPORT.md` | Complete engineering report answering all Task 5 requirements |
| `results/` | CSV metrics (`blur_skew_metrics.csv`, `defect_detectability.csv`, `line_rate_calculations.csv`, `speed_variation_analysis.csv`) |
| `outputs/` | Simulated PNG images for ground truth, A, B, C, and `±10%` belt speed tests |
| `screenshots/` | 4 presentation-ready screenshots |

## Screenshots

### 1. Sensor Comparison Dashboard
![Dashboard](./screenshots/01_sensor_comparison_dashboard.png)

### 2. Simulated Acquisition Output & Zoomed 0.4 mm Defects
![Visual Comparison](./screenshots/02_sensor_arrangements_visual.png)

### 3. Belt Speed ±10% Variation & CMOS Signal Chain
![Speed and Signal Chain](./screenshots/03_speed_variation_and_pipeline.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python sensor_simulation.py
python generate_screenshots.py
```

> **Data Provenance Note:** Blister-strip frames are synthetically simulated at `0.10 mm/px` (`1200 × 900 px`) to model exact motion blur, rolling-shutter skew, `100 Hz` flicker, and `±10%` line-scan speed distortion.
