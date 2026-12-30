# Task 8 — Image Formation Models: Compare Optics and Lighting Configurations

**Course:** ITA0513 – Computer Vision  
**Student:** P Reddy Swetha (`192311206`)  
**Scenario:** SafeCure Pharma Tablet Blister-Pack Inspection Line

---

## 1. Image Formation Models

1. **Geometric model (pinhole projection):** `x = f · X / Z` (plus radial lens distortion `k1, k2`).
2. **Photometric model:** `f(x, y) = i(x, y) · r(x, y)` → in log domain: **`log f = log i + log r`**.

---

## 2. Focal Length Calculation (`FOV = 120 mm`, `WD = 300 mm`)

Formula: `f = WD × (sensor_width / FOV_width)`.

| Sensor Format | Sensor Width | Exact Focal Length | Nearest Standard C-Mount Lens |
|---|---:|---:|---:|
| `1/2"` (approx.) | `6.40 mm` | `16.00 mm` | `16 mm` |
| **`IMX392` (`1920 × 3.45 µm`)** | **`6.62 mm`** | **`16.55 mm`** | **`16 mm`** |
| `1/1.8"` | `7.20 mm` | `18.00 mm` | `16 mm` |
| `2/3"` | `8.80 mm` | `22.00 mm` | `20 mm` |

---

## 3. Optics & Lighting Comparison (`8.00 mm` Tablet Raised `+6 mm`: `Z = 294 vs 300 mm`)

| Configuration | Projection Model | Size @ +6 mm | Height Error | Distortion | Non-Unif. % | Glare % | Est. Cost |
|---|---|---:|---:|---|---:|---:|---:|
| **A. Ambient + Standard Lens** | Perspective (uncalib.) | `8.163 mm` | **`+0.163 mm` (`+2.04%`)** | Barrel `k1 = -0.18` | **`51.6%`** | **`9.3%`** | `₹10,000` |
| **B. Dome LED + Calibrated Lens ✓** | Perspective (height-corr.) | **`8.010 mm`** | **`+0.010 mm` (`+0.13%`)** | **RMS `0.0414 px`** | **`1.2%`** | **`0.0%`** | **`₹73,000`** |
| **C. Dome LED + Telecentric Lens** | Near-orthographic | `8.000 mm` | `0.000 mm` (`0.00%`) | `< 0.1%` | `1.2%` | `0.0%` | `₹6,35,000` |

- **Real OpenCV calibration:** Detected **`8 / 8`** tilted `9×6` checkerboards with `cv2.findChessboardCorners` + `cornerSubPix`; `cv2.calibrateCamera` recovered **`k1 = -0.1844`** (true `-0.1800`) and **`RMS = 0.0414 px`**!
- **Effect of ignoring perspective:** An `8.00 mm` tablet sitting `6 mm` closer to the lens reads **`+0.163 mm` oversized**—nearly exhausting the `±0.20 mm` tolerance before even adding barrel distortion or conveyor height jitter!

---

## 4. Photometric Correction: Before vs After Defect Detection (`6 × 0.4 mm` Pin-Holes)

| Method | Pin-Holes Found | Detection % | False-Positive Foil Px | FP Foil % |
|---|---:|---:|---:|---:|
| **Ambient raw (before)** | `6 / 6` | `100.0%` | **`5,623 px`** | **`1.89%`** |
| **Flat-field corrected** (`f / i_ref × mean(i_ref)`) | **`6 / 6`** | **`100.0%`** | **`0 px`** | **`0.00%`** |
| **Homomorphic FFT** (`log f = log i + log r`) | **`6 / 6`** | **`100.0%`** | **`0 px`** | **`0.00%`** |
| **Diffuse Dome LED (direct)** | **`6 / 6`** | **`100.0%`** | **`0 px`** | **`0.00%`** |

---

## 5. Assessment of Monocular Depth Networks (e.g., Depth Anything)

Monocular depth models predict **relative, scale-ambiguous depth** (typically centimetre-scale errors without metric calibration), demand heavy compute on SafeCure's CPU-only edge PC, and lack traceable geometric error bounds for pharma audits. They **cannot meet the `±0.20 mm` height/size tolerance** and are not a substitute for **calibrated pinhole geometry** or **telecentric optics**.

---

## 6. Justified Final Optics–Lighting Choice

**Selected: B. Diffuse Dome LED + `16 mm` Calibrated Standard Lens** (`~₹73,000` optics + lighting vs `~₹6,35,000` for telecentric C — **`8.7×` cheaper**!).
- Suppresses illumination non-uniformity from **`51.6%` → `1.2%`** and specular glare from **`9.3%` → `0.0%`**, cutting false-positive foil pixels from **`5,623` → `0`**.
- Checkerboard calibration (`RMS = 0.0414 px`) + height-corrected `mm/px` keeps size error at **`+0.010 mm`**, comfortably inside `±0.20 mm`.
- Pairs seamlessly with **Task 9's Balanced Configuration** within the `₹2,00,000` total budget.
