# Task 6 (PDF Task 4) — Sampling: Compare Spatial Resolutions

Compares three camera resolutions for the **SafeCure Pharma** tablet blister-pack line (`120 × 90 mm` FOV, `0.4 mm` smallest defect, `0.4 m/s`, `4.44 fps` min, `2 TB` / 30-day storage, `≤ 0.5%` escape rate):

- **A. `640 × 480` (0.3 MP)** — `0.1875 mm/px`, `2.13 px` per `0.4 mm` defect (marginal; **7.5% escape** under `INTER_AREA` at 72 GL threshold)
- **B. `1600 × 1200` (2 MP)** — `0.0750 mm/px`, `5.33 px` per `0.4 mm` defect (**Selected**: `0.0%` escape, `1.45 TB` JPG-92 fits `2 TB`!)
- **C. `3000 × 2000` (6 MP)** — `0.0400 mm/px`, `10.00 px` per `0.4 mm` defect (best detail, but `80 MB/s` GigE & `5.17 TB` JPG-92 exceeds `2 TB`)

## Files

| File | Description |
|---|---|
| `sampling_comparison.py` | Commented Python/OpenCV script comparing `INTER_NEAREST` & `INTER_AREA`, timing, data rates & 40-pinhole benchmark |
| `generate_screenshots.py` | Generates all 4 comparison screenshots |
| `reports/REPORT.md` | Complete Task 6 report including Nyquist & Real-ESRGAN audit critique |
| `sampling_output/` | Resized PNG outputs (`0.3MP`/`2MP`/`6MP` × `nearest`/`area`, blister strips & bicubic upscale demo) |
| `results/` | CSV tables (`resolution_comparison.csv`, `interpolation_detection_metrics.csv`, `file_sizes_and_compression.csv`, `console_output.txt`) |
| `screenshots/` | 4 visual comparison screenshots |

## Screenshots

### 1. Spatial Resolution Comparison Dashboard
![Dashboard](./screenshots/01_sampling_comparison_dashboard.png)

### 2. Down-Sampling: INTER_NEAREST vs INTER_AREA (0.4 mm Pin-Hole)
![Downsampling](./screenshots/02_downsampling_visual_comparison.png)

### 3. Super-Resolution Critique (Section 6)
![Super Resolution](./screenshots/03_super_resolution_and_nyquist.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python sampling_comparison.py
python generate_screenshots.py
```

> **Data Provenance Note:** Blister-strip images and the 40-pinhole test panel are synthetically generated at `3000 × 2000` (`6 MP`) to measure sampling, aliasing, and interpolation behaviour reproducibly.
