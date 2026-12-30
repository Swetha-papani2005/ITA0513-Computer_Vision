# Task 8 — Image Formation Models: Compare Optics and Lighting Configurations

Compares three optics + lighting setups for the **SafeCure Pharma** line (`120 × 90 mm` FOV, `WD = 300 mm`, `6 mm` raised tablet, `±0.20 mm` tolerance) using geometric (`x = f · X / Z`) and photometric (`f = i · r`) models:

- **A. Ambient hall light + standard lens** — `+0.163 mm` perspective error, `51.6%` non-uniformity, `9.3%` glare, `5,623` FP foil pixels
- **B. Diffuse dome LED + `16 mm` calibrated lens + height-corr. mm/px** (**Selected**) — `1.2%` non-uniformity, `0.0%` glare, `RMS = 0.0414 px`, `+0.010 mm` error, `0` FP pixels (`~₹73,000`)
- **C. Diffuse dome + telecentric lens** — `0.000 mm` height error, `1.2%` non-uniformity, but `~₹6,35,000` (`8.7×` more expensive)

## Files

| File | Description |
|---|---|
| `optics_lighting_comparison.py` | Commented Python/OpenCV script: focal length, `cv2.calibrateCamera`, illumination maps, flat-field & homomorphic filtering |
| `generate_screenshots.py` | Generates all 4 visual screenshots |
| `reports/REPORT.md` | Full Task 8 engineering report including Depth Anything assessment |
| `outputs/` | Checkerboard calibration visual, raw/undistorted/corrected images, binary defect masks & illumination maps |
| `results/` | CSV tables (`focal_length_calculations.csv`, `optics_lighting_summary.csv`, `filtering_defect_detection.csv`, `console_output.txt`) |
| `screenshots/` | 4 presentation-ready screenshots |

## Screenshots

### 1. Optics & Lighting Dashboard
![Dashboard](./screenshots/01_optics_lighting_dashboard.png)

### 2. Illumination Maps, Flat-Field & Homomorphic Filtering
![Illumination and Filtering](./screenshots/02_illumination_and_filtering_visual.png)

### 3. Checkerboard Calibration & Perspective vs Telecentric Diagram
![Projection and Calibration](./screenshots/03_projection_calibration_visual.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python optics_lighting_comparison.py
python generate_screenshots.py
```
