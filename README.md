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

---

### [Task 5 (PDF Task 4) — Image Sensing and Acquisition: Compare Sensor Arrangements](./Task5_Image_Sensing_Acquisition/)
Compares three sensor/acquisition setups for the **SafeCure Pharma** line (`0.4 m/s`, `120 × 90 mm` FOV, `0.4 mm` smallest defect, `100 Hz` flicker) using Python/OpenCV physics simulation:

- **A. Area-scan rolling-shutter CMOS**: `6.67 mm` full-frame skew (`4.45 mm` tilt across 60 mm strip), `100 Hz` flicker banding, and `1.60 mm` blur at `4 ms` (**fails** pin-hole, chip & 10-GL crack).
- **B. Area-scan global-shutter CMOS + `0.1 ms` LED strobe (Selected)**: `0.04 mm` blur (`0.1×` defect), zero skew, suppresses flicker, passes all 3 defects within the `₹2,00,000` budget.
- **C. Line-scan camera (`4,000 Hz` at `0.10 mm/px`)**: Sharp when encoder-synced; compresses to `81.8 mm` (`+10%`) or stretches to `100.0 mm` (`−10%`) without encoder sync.
- **Full Report & Screenshots**: [Task5_Image_Sensing_Acquisition/reports/REPORT.md](./Task5_Image_Sensing_Acquisition/reports/REPORT.md)

---

### [Task 6 (PDF Task 4) — Sampling: Compare Spatial Resolutions](./Task6_Spatial_Resolution_Sampling/)
Compares **`640 × 480` (0.3 MP)**, **`1600 × 1200` (2 MP)**, and **`3000 × 2000` (6 MP)** using `cv2.resize` (`INTER_NEAREST` vs `INTER_AREA`) on the **SafeCure Pharma** line (`120 × 90 mm` FOV, `0.4 mm` defect, `4.44 fps` min, `2 TB` / 30-day storage):

- **A. `640 × 480` (0.3 MP)**: `2.13 px` / defect (marginal; **7.5% escape rate** under `INTER_AREA` at 72 GL threshold, fails `≤ 0.5%`).
- **B. `1600 × 1200` (2 MP — Selected)**: `5.33 px` / defect, **0.0% escape**, `1.45 TB` compressed 30-day storage (fits `2 TB`), fast CPU processing.
- **C. `3000 × 2000` (6 MP)**: `10.00 px` / defect, lowest error, but `80 MB/s` GigE & `5.17 TB` compressed (`207.36 TB` uncompressed) exceeds `2 TB`.
- **Full Report & Screenshots**: [Task6_Spatial_Resolution_Sampling/reports/REPORT.md](./Task6_Spatial_Resolution_Sampling/reports/REPORT.md)

---

### [Task 7 — Quantization: Compare Intensity Resolutions](./Task7_Quantization_Intensity_Resolution/)
Compares **`12-bit raw (uint16)`**, **`8-bit (uint8)`**, and **reduced `6-, 5-, 4-bit`** (`cv2.LUT` / `img // step * step`) on **`2 MP` (`1600 × 1200`)** blister strips and 30 cracked white tablets (`8–12 GL` darker cracks):

- **12-bit raw (`4,096` lvls)**: `1,234` smooth tablet Green levels, `7.9%` vanished crack px, `100%` det — best HDR headroom against glare.
- **8-bit (`256` lvls — Selected)**: `80` Green levels, `9.3%` vanished px, `100%` det, `ΔE = 0.00` — keeps `8–12 GL` cracks intact.
- **5-bit (`step = 8 GL`)**: `13` Green levels (false contours), **`24.2%` vanished crack px**, Yellow `ΔE = 2.56`, `3.47 TB` PNG/30d (**not audit-suitable**).
- **4-bit (`step = 16 GL`)**: `8` Green levels, **`44.0%` vanished crack px**, **`53.3%` det rate**, Pink `ΔE = 5.79`.
- **Full Report & Screenshots**: [Task7_Quantization_Intensity_Resolution/reports/REPORT.md](./Task7_Quantization_Intensity_Resolution/reports/REPORT.md)

---

### [Task 8 — Image Formation Models: Compare Optics and Lighting Configurations](./Task8_Image_Formation_Models/)
Demonstrates pinhole projection (`x = f · X / Z`), real checkerboard calibration (`cv2.findChessboardCorners` + `cv2.calibrateCamera`), photometric illumination (`f = i · r`), **flat-field correction**, and **homomorphic filtering** (`log f = log i + log r`):

- **A. Ambient + standard lens**: `+0.163 mm` (`+2.04%`) height error, `51.6%` non-uniformity, `9.3%` glare, **`5,623` FP foil pixels**.
- **B. Diffuse dome LED + `16 mm` calibrated lens (Selected)**: `1.2%` non-uniformity, `0.0%` glare, **`RMS = 0.0414 px`**, **`+0.010 mm`** error, **`0` FP pixels** (`~₹73,000`).
- **C. Diffuse dome + telecentric lens**: `0.000 mm` height error, `~₹6,35,000` (`8.7×` higher cost).
- **Full Report & Screenshots**: [Task8_Image_Formation_Models/reports/REPORT.md](./Task8_Image_Formation_Models/reports/REPORT.md)

---

### [Task 9 — Applications and the Integrated System: Complete Front-End Configurations](./Task9_Integrated_System_Comparison/)
Integrates choices from Tasks 1–8 and compares **A (Budget — `₹12.5k`)**, **B (Balanced — `₹1.42L`)**, **C (Premium — `₹7.45L`)**, plus **Option D (Smart AI Camera — `~₹4.2L`)** with real vendor-cited pricing on 75 held-out test strips (`5 classes × 5 conditions`):

- **A. Budget**: `40.0%` overall accuracy (false-rejects nearly all `OK` strips → `0.00%` escape paradox).
- **B. Balanced (Selected)**: **`96.0%`** overall (`100%` on `clean`, `glare`, `shadow`, `touching_strips`; `80%` on unguided `±6%` height shift), **`468.2 ms`** latency (`≤ 600 ms`), **`₹1,42,000`** (`≤ ₹2L`), **`1.45 TB`** compressed (`≤ 2 TB`).
- **C. Premium**: `100.0%` accuracy, but `889.1 ms` (`> 600 ms`), `₹7,45,000` (`3.7×` over budget), and `119.44 TB` / 30 days.
- **Full Report, Block Diagram & Transfer Table**: [Task9_Integrated_System_Comparison/reports/REPORT.md](./Task9_Integrated_System_Comparison/reports/REPORT.md)

---

### [Task 10 — Re-apply and Adapt the Imaging Front-End](./Task10_Adapt_Imaging_FrontEnd/)
Adapts the Task 9 Balanced front-end to new constraints: **`0.1 mm` defects** (`4×` finer), **`0.8 m/s`** (`2×` faster, `8.89 fps`), **variable daylight**, and **reflected + back-lit transmission** imaging:

- **A. Retain + ROI (`2 MP`, `25 µs`)**: `1.33 px/defect`, `46,340` daylight-clipped px, `0%` transmission (**`40.6%`** combined).
- **B. Modify (`12 MP` + hood + `12-bit`)**: `3.33 px/defect`, `100%` surface, `0%` transmission (**`50.0%`** combined).
- **C. Redesign (Dual-side + `4k` line-scan @ `27.3 kHz` — Selected)**: `3.41 px/defect`, **`100%` surface + `100%` transmission**, `0` daylight clip, `184.8 MB/s` (requires `5GigE/10GigE`).
- **Full Report & Architecture**: [Task10_Adapt_Imaging_FrontEnd/reports/REPORT.md](./Task10_Adapt_Imaging_FrontEnd/reports/REPORT.md)
