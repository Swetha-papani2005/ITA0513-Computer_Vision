# Task 7 — Quantization: Compare Intensity Resolutions

**Course:** ITA0513 – Computer Vision  
**Student:** P Reddy Swetha (`192311206`)  
**Scenario:** SafeCure Pharma Tablet Blister-Pack Inspection Line

---

## 1. Techniques Compared

| Technique | Bit Depth | Intensity Levels | Step Size (8-bit equiv.) | OpenCV Representation |
|---|---:|---:|---:|---|
| **B. 12-bit raw** | `12-bit` | `4,096` | `0.0625 GL` | `uint16`; display via `cv2.normalize` / `cv2.convertScaleAbs` |
| **A. 8-bit standard** | `8-bit` | `256` | `1 GL` | Standard `uint8` arrays |
| **C. Reduced 6-bit** | `6-bit` | `64` | `4 GL` | `cv2.LUT` (verified identical to `img // 4 * 4`) |
| **C. Reduced 5-bit** | `5-bit` | `32` | `8 GL` | `cv2.LUT` (verified identical to `img // 8 * 8`) |
| **C. Reduced 4-bit** | `4-bit` | `16` | `16 GL` | `cv2.LUT` (verified identical to `img // 16 * 16`) |

---

## 2. Measured Results (`1600 × 1200` 2 MP, 30 Cracked Tablets with 8–12 GL Cracks)

| Bit Depth | Mean Crack GL | Vanished Crack Px | Detection Rate | Unique G Levels (Smooth Tablet) | PSNR (dB) | Strip Mean ΔE | Raw / Day | Raw 30d | Lossless PNG 30d |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **12-bit raw** | `8.81 GL` | `7.9%` | `100.0%` | `1,234` | Ref | `0.00` | `3.98 TB` | `119.44 TB` | `59.43 TB` |
| **8-bit (`uint8`)** | **`8.77 GL`** | **`9.3%`** | **`100.0%`** | **`80`** | Ref | **`0.00`** | `1.99 TB` | `59.72 TB` | `16.75 TB` |
| **6-bit** | `9.20 GL` | `12.7%` | `100.0%` | `23` | `42.6` | `1.00` | `1.49 TB` | `44.79 TB` | `5.68 TB` |
| **5-bit** | `8.53 GL` | **`24.2%`** | `100.0%` | **`13`** | `38.0` | **`1.56`** | `1.24 TB` | `37.32 TB` | **`3.47 TB`** |
| **4-bit** | `8.53 GL` | **`44.0%`** | **`53.3%`** | **`8`** | `29.0` | **`4.34`** | `1.00 TB` | `29.86 TB` | `2.49 TB` |

### CIE L\*a\*b\* Colour Difference (ΔE) by Tablet Colour
- **6-bit:** White `0.96`, Yellow `1.24`, Pink `1.25`
- **5-bit:** White `1.97`, **Yellow `2.56`**, **Pink `2.16`** (already exceeds perceptible ΔE ≈ 2!)
- **4-bit:** White `3.53`, **Yellow `4.90`**, **Pink `5.79`** (severe batch-colour distortion)

---

## 3. Spatial Sampling vs Intensity Quantization (Fixed 2 TB Budget)

| Configuration | MB / Frame | Raw 30-Day | `px / 0.4 mm` | Crack Fidelity | Verdict |
|---|---:|---:|---:|---|---|
| `0.3 MP (640×480) × 8-bit` | `0.92 MB` | `9.56 TB` | `2.13 px` | Poor (marginal Nyquist) | Reject |
| **`2 MP (1600×1200) × 8-bit`** | **`5.76 MB`** | **`59.72 TB`** | **`5.33 px`** | **Best balance (+JPG/PNG)** | **SELECT** |
| `2 MP (1600×1200) × 5-bit` | `3.60 MB` | `37.32 TB` | `5.33 px` | False contours, 24.2% px lost | Reject (audit fail) |
| `6 MP (3000×2000) × 4-bit` | `9.00 MB` | `93.31 TB` | `10.00 px` | Severe (53.3% det, step=16 GL) | Reject |
| `2 MP (1600×1200) × 12-bit` | `8.64 MB` | `89.58 TB` | `5.33 px` | Highest HDR headroom | Capture / Defect ROI |

**Conclusion on trade-off:** Preserving **`2 MP × 8-bit`** with validated compression beats both dropping spatial resolution (`0.3 MP × 8-bit`) and slashing intensity bit depth (`6 MP × 4-bit` or `2 MP × 5-bit`).

---

## 4. Are 5-bit Images Suitable as 30-Day Audit Evidence?

**No.** At `5-bit`, the quantization step size (`8 GL`) equals the lower end of SafeCure's `8–12 GL` crack contrast:
1. **`24.2%`** of individual crack pixels vanish to `≤ 1 GL` contrast.
2. Smooth domed tablet faces collapse to just **`13` unique Green levels**, producing visible **false-contouring stair-steps** whose jump height (`8 GL`) mimics real hairline cracks.
3. Colour fidelity degrades past human perceptibility (**Yellow ΔE = `2.56`**, **Pink ΔE = `2.16`**).
4. Even lossless 5-bit PNG requires **`3.47 TB` over 30 days**, which still exceeds the **`2 TB`** edge PC budget.

---

## 5. Image Bit Depth vs Model Precision (HDR vs INT8)

| Concept | What It Controls | Effect on SafeCure Line |
|---|---|---|
| **Image Bit Depth** (`8-bit` / `12-bit` / HDR) | Sensor light quantization (256 vs 4,096+ levels) | Captures wider dynamic range so shiny foil glare does not clip while preserving subtle `8–12 GL` cracks |
| **Model Precision** (`FP32` → `INT8` quantization) | Neural network weights & activations during inference | Speeds up CPU inference & cuts RAM ~4× on the no-GPU edge PC without reducing raw camera bit depth |

---

## 6. Justified Final Bit-Depth Choice

**Selected: A. `8-bit (uint8)` for routine processing, display & 30-day storage** — optionally paired with **B. `12-bit raw (uint16)` capture** at the camera front-end (scaled via `cv2.convertScaleAbs` / `cv2.normalize`, or archived for rejected/defect ROIs) to give HDR headroom over bright PVC/foil glare. Never drop to `4–5 bit` for pharmaceutical inspection or regulatory audit evidence.
