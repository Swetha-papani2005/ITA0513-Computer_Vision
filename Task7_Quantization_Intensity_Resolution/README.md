# Task 7 — Quantization: Compare Intensity Resolutions

Compares **12-bit raw (`uint16`)**, **8-bit (`uint8`)**, and **reduced 6-, 5-, and 4-bit** (`cv2.LUT` / `img // step * step`) intensity resolutions on a **SafeCure Pharma** `2 MP` (`1600 × 1200`) blister-strip master and 30 cracked white tablets (`8–12 GL` darker cracks).

## Files

| File | Description |
|---|---|
| `quantization_comparison.py` | Commented Python/OpenCV script generating 12-bit raw master, LUT re-quantization, crack survival, false contouring, ΔE, and storage metrics |
| `generate_screenshots.py` | Generates all 4 comparison screenshots |
| `reports/REPORT.md` | Full Task 7 report covering 5-bit audit suitability, spatial vs intensity trade-off, and HDR vs INT8 distinction |
| `quantized_output/` | Full strip PNGs (`12bit_raw_uint16`, `12bit_display`, `8bit`, `6bit`, `5bit`, `4bit`) |
| `results/` | CSV tables (`quantization_metrics.csv`, `delta_e_colour_shifts.csv`, `spatial_vs_quantization_tradeoff.csv`, `console_output.txt`) |
| `screenshots/` | 4 visual comparison screenshots |

## Screenshots

### 1. Quantization Dashboard & Storage Summary
![Dashboard](./screenshots/01_quantization_dashboard.png)

### 2. Re-Quantized Blister-Strip Series (12-bit → 4-bit)
![Requantized Series](./screenshots/02_requantized_image_series.png)

### 3. False-Contouring Profiles, Trade-Off & HDR vs INT8
![Profiles and Tradeoff](./screenshots/03_false_contouring_and_tradeoff.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python quantization_comparison.py
python generate_screenshots.py
```

> **Data Provenance Note:** Blister-strip images and the 30-tablet crack test set are synthetically rendered in native 12-bit `uint16` (`0–4095`) to model smooth domed gradients, false contouring, and `8–12 GL` crack survival reproducibly.
