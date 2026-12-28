# Task 5 (PDF Task 4) — Image Sensing and Acquisition: Compare Sensor Arrangements

**Course:** ITA0513 – Computer Vision  
**Student:** P Reddy Swetha (`192311206`)  
**Scenario:** SafeCure Pharma Tablet Blister-Pack Inspection Line

---

## 1. Operating Parameters & Sampling Assumptions

| Parameter | Value |
|---|---|
| Conveyor speed | `v = 0.4 m/s` (`400 mm/s`) |
| Field of view (FOV) | `120 mm × 90 mm` |
| Blister strip | `90 mm × 60 mm`, 10 round 8 mm tablets (`white`, `yellow`, `pink`) |
| Throughput | Up to `4 strips/s` (reject decision ≤ `0.6 s`; gate at `0.75 s`) |
| Smallest defect | `0.4 mm` chip or foil pin-hole |
| Low-contrast crack | `8–12` grey levels (8-bit) below healthy tablet |
| Ambient lighting | `500–800 lux` fluorescent on 50 Hz mains (`100 Hz` flicker, `10 ms` period) |
| **Chosen pixel pitch** | **`0.10 mm/pixel`** (`4 px` across `0.4 mm` defect — above `2 px` Nyquist min.) |
| **Sensor resolution** | **`1200 × 900 px` (`1.08 MP`)** |

---

## 2. Comparison of the Three Sensor Arrangements

| Factor | A. Area-scan rolling-shutter CMOS | B. Area-scan global-shutter CMOS + LED strobe | C. Line-scan camera + encoder |
|---|---|---|---|
| **Exposure method** | Sequential row-by-row (`T_read = 16.67 ms`) | All pixels simultaneously (`0.1 ms` strobe) | One line at a time (`4,000 lines/s`, `0.1 ms`) |
| **Motion blur (`0.4 m/s`)** | `0.04–1.60 mm` (high at continuous exp.) | **`0.04 mm`** (`0.1×` defect size) | **`0.04 mm`** (`0.1×` defect size) |
| **Rolling-shutter skew** | **`6.67 mm`** full frame (`4.45 mm` on 60 mm strip) | **Zero** | **Zero** (when encoder-synced) |
| **100 Hz flicker sensitivity** | **High** (horizontal bright/dark bands) | **Suppressed** by bright LED flash | **Suppressed** by high-intensity line LED |
| **Colour option** | Bayer CMOS (demosaicing reduces chroma edge sharpness) | Bayer CMOS (adequate for 8 mm tablets) or 3-CMOS prism (high cost) | Trilinear / 3-sensor prism (best colour accuracy, higher cost) |
| **Required rate** | `4 fps` (`10 fps` margin) | `4 fps` (`10 fps` margin) | **`4,000 lines/s`** (`4.80 MB/s` mono 8-bit) |
| **Belt ±10% speed risk** | Skew & blur increase by 10% | Minimal (strobe freezes frame) | **Severe distortion** if unsynced (`81.8` or `100.0 mm`) |
| **Cost & integration** | Low (~₹30k–₹60k) | **Moderate (~₹95k–₹1.45L total)** | High (~₹1.6L–₹2.5L+ with encoder & line LED) |
| **Verdict** | Reject | **SELECTED** | Strong alternative (higher cost/effort) |

---

## 3. Motion Blur, Skew & 0.4 mm Defect Detectability (Measured)

Formula: `blur = belt speed × exposure` (`v = 400 mm/s`).

| Exposure | Motion Blur | vs 0.4 mm Defect | Pin-Hole Drop (GL) | SNR | Blurred FWHM | Pin-Hole | Edge Chip | 10-GL Crack |
|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **`0.1 ms`** | **`0.04 mm`** | `0.10×` | **`169.0 GL`** | `65.9` | `0.40 mm` | **PASS** | **PASS** | **PASS** |
| `1.0 ms` | `0.40 mm` | `1.00×` | `165.0 GL` | `67.6` | `0.50 mm` | PASS | PASS | **FAIL** |
| `4.0 ms` | `1.60 mm` | `4.00×` | `44.0 GL` | `19.1` | `1.50 mm` | **FAIL** | **FAIL** | **FAIL** |

- **Rolling-shutter skew (`T_read = 16.67 ms`):** `400 mm/s × 0.01667 s = 6.67 mm` top-to-bottom shift across the 90 mm FOV (**`4.45 mm` diagonal tilt** across a 60 mm strip).
- **Line-scan required line rate (`C`):** `line_rate = v / pixel_pitch`:
  - `0.20 mm/px` (Nyquist min., `2 px/defect`): `2,000 Hz` (`1.20 MB/s` mono)
  - **`0.10 mm/px` (recommended, `4 px/defect`): `4,000 Hz` (`4.80 MB/s` mono)**
  - `0.05 mm/px` (high precision, `8 px/defect`): `8,000 Hz` (`19.20 MB/s` mono)

---

## 4. Bayer Filter vs Three-Sensor Colour

- **Single-sensor Bayer (RGGB):** Affordable, compact, fits comfortably inside the `₹2,00,000` budget; requires demosaicing which slightly blurs colour transitions across `0.4 mm` chips, but is sufficient for checking `8 mm` tablet colours (`white`, `yellow`, `pink`) when paired with uniform lighting and calibrated white balance.
- **Three-sensor (3-CMOS prism):** Measures full R, G, and B at every pixel with zero demosaicing artefacts and superior colour fidelity, but costs significantly more, requires custom alignment/larger optics, and pushes the total imaging station past the budget.

---

## 5. CCD vs CMOS & Acquisition Signal Chain

**Choice: CMOS** — modern industrial global-shutter CMOS offers lower cost, lower power consumption, integrated on-chip ADC, faster GigE readout, no blooming/smear on bright shiny foil glare spots, and easy encoder triggering compared to legacy CCD sensors.

```text
Photon → Charge / Voltage → Analogue Conditioning (CDS, gain, offset) → ADC (8/12-bit) → Digital Pixel Value
```

---

## 6. Effect of ±10% Belt Speed Variation

| Condition | Speed | A (`4 ms`) Blur | A Full Skew | C Unsynced Scale | C Unsynced Strip Length |
|---|---:|---:|---:|---:|---:|
| Nominal (0%) | `0.40 m/s` | `1.60 mm` | `6.67 mm` | `100.0%` | `90.00 mm` |
| Slow (−10%) | `0.36 m/s` | `1.44 mm` | `6.00 mm` | `111.1%` | **`100.00 mm` (stretched)** |
| Fast (+10%) | `0.44 m/s` | **`1.76 mm`** | **`7.33 mm`** | `90.9%` | **`81.82 mm` (compressed)** |

**Corrective measures:**
1. Replace continuous ambient exposure with a **hardware-triggered short LED strobe (`≤ 0.1 ms`)** synced to a rotary **belt encoder** (or photoelectric trigger for area-scan B).
2. For line-scan (`C`), **always drive line triggers from the rotary encoder** (never an internal fixed clock).
3. Add mechanical side-guides + optical trigger gating to keep strip placement within `±1 mm`.
4. Use cross-polarised dome/diffused LED lighting to suppress specular foil/PVC glare and overwhelm `100 Hz` fluorescent flicker.

---

## 7. Advanced Sensor Assessment

| Sensor Type | Principle | Possible Pharma Use | Temporal / Spectral Advantage | Integration & Cost |
|---|---|---|---|---|
| **Event Camera** | Each pixel asynchronously fires only on log-brightness change | High-speed missing-tablet counting / fast edge tracking | µs latency, no motion blur, low data rate | High effort; **poor static colour fidelity** (no absolute RGB/Lab for tablet colour checks) — not ideal here |
| **Multispectral / Hyperspectral** | Captures tens–hundreds of narrow wavelength bands (VIS–NIR) | API/chemical counterfeiting, subtle coating/moisture defects | Rich spectral fingerprint beyond human RGB vision | Very high cost (well **above ₹2,00,000**), high CPU/bandwidth load (exceeds no-GPU edge PC) |

---

## 8. Justified Final Sensor Choice

**Recommended: Arrangement B — Area-scan global-shutter CMOS camera (`≥ 1.3 MP`, `10+ fps`, GigE) with encoder/photo-triggered diffused `0.1 ms` LED strobe.**

- Eliminates rolling-shutter skew (`0 mm`) and suppresses `100 Hz` fluorescent flicker.
- Achieves **`0.04 mm` motion blur** (`10×` sharper than the `0.4 mm` defect), keeping pin-hole, chip, and low-contrast crack all detectable (**3/3 PASS**).
- Handles `4 strips/s` effortlessly (`4 fps` required) and easily meets the `0.6 s` decision deadline on a 4-core CPU with no GPU.
- Fits comfortably inside SafeCure Pharma's **₹2,00,000** imaging budget (camera + lens + strobe controller + polarised LED light) with lower calibration/integration complexity than line-scan.
