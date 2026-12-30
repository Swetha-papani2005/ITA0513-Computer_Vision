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
