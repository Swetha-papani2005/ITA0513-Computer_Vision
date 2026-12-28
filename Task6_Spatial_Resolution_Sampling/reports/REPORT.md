# Task 6 (PDF Task 4) — Sampling: Compare Spatial Resolutions

**Course:** ITA0513 – Computer Vision  
**Student:** P Reddy Swetha (`192311206`)  
**Scenario:** SafeCure Pharma Tablet Blister-Pack Inspection Line

---

## 1. Operating Parameters

| Parameter | Value |
|---|---|
| Field of view (FOV) | `120 mm` across belt × `90 mm` along belt |
| Conveyor speed | `v = 0.4 m/s` (`400 mm/s`) |
| Blister strip | `90 mm × 60 mm`, 10 round 8 mm tablets (`white`, `yellow`, `pink`) |
| Smallest defect | `0.4 mm` chip or foil pin-hole |
| Throughput & decision limit | Up to `4 strips/s`; decision ≤ `0.6 s`; escape rate **≤ `0.5%`** |
| Minimum frame rate | `400 mm/s ÷ 90 mm = 4.44 fps` (plus margin / encoder trigger since FOV = strip length) |
| Storage & hardware | `2 TB` storage (`30` days retention); 4-core CPU, 16 GB RAM, no GPU, GigE |

---

## 2. Spatial Resolution, Data Rate, 30-Day Storage & CPU Load

| Resolution | MP | Horiz. `mm/px` | Vert. `mm/px` | `px / 0.4 mm` | Approx. ±½ px Error | RGB Frame | Rate @ `4.44 fps` | 30-Day Uncomp. | 30-Day JPG-92 (`4/s`) | Fits `2 TB`? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`640 × 480`** | `0.3` | `0.1875` | `0.1875` | `2.13 px` | `±0.094 mm` | `0.92 MB` | `4.10 MB/s` | `10.62 TB` | `0.30 TB` | Yes (JPG) |
| **`1600 × 1200`** | **`2.0`** | **`0.0750`** | **`0.0750`** | **`5.33 px`** | **`±0.038 mm`** | **`5.76 MB`** | **`25.60 MB/s`** | **`66.36 TB`** | **`1.45 TB`** | **Yes (JPG)** |
| **`3000 × 2000`** | `6.0` | `0.0400` | `0.0450` | `10.00 px` | `±0.020 mm` | `18.00 MB` | `80.00 MB/s` | `207.36 TB` | `5.17 TB` | **No** |

> Exact CPU timing (`BGR→Gray → GaussianBlur → threshold → morphology → findContours`) and file sizes are recorded in [results/resolution_comparison.csv](../results/resolution_comparison.csv) and [results/file_sizes_and_compression.csv](../results/file_sizes_and_compression.csv).

---

## 3. Nyquist Criterion, Aliasing & 40-Pinhole Benchmark

The Nyquist criterion requires **≥ 2 pixels** across the smallest feature, with **3–4 pixels** preferred for reliable defect inspection under real lighting and noise:
- **`0.3 MP` (`2.13 px`)**: Marginal. Down-sampling with `cv2.INTER_AREA` diluted contrast down to **`64.0 GL`**, causing **37/40 detections (`7.5%` escape rate — FAILS the `≤ 0.5%` limit!)**. `cv2.INTER_NEAREST` preserved peak darkness on flat foil (`40/40`) but produced blocky aliasing and the highest mean size error (**`0.035 mm`**).
- **`2 MP` (`5.33 px`)**: Safely above the preferred 3–4 px guideline — **40/40 detected (`0.0%` escape rate — PASS)** with both `INTER_AREA` (`0.027 mm` error) and `INTER_NEAREST` (`0.029 mm` error), retaining full **`76.0 GL`** minimum contrast.
- **`6 MP` (`10.00 px`)**: Highest spatial fidelity — **40/40 detected (`0.0%` escape rate — PASS)** and lowest mean error (**`0.024 mm`**), but uses `80.00 MB/s` on GigE, `~2.5×`–`2.9×` more CPU time than `2 MP`, and **`5.17 TB`** even with JPEG-92 compression over 30 days.

---

## 4. Critique of Deep Super-Resolution (e.g., Real-ESRGAN)

Super-resolution models hallucinate plausible high-frequency textures from learned priors—they **cannot faithfully reconstruct** a `0.4 mm` pin-hole or chip that was missed or aliased away by the sensor at capture time.
- **Generated detail ≠ genuine sensor evidence.**
- For pharmaceutical regulator audits, **always retain the original captured image** and make pass/reject decisions strictly from native sensor pixels. Any enhanced/upscaled view must be labelled as processed visualization only.

---

## 5. Minimum Frame Rate & Storage Engineering Note

- Nominal minimum frame rate = `400 mm/s ÷ 90 mm = 4.44 fps`. Because the `90 mm` strip length equals the `90 mm` FOV length, continuous capture only fits the whole strip on exact alignment. In production, SafeCure should use a slightly wider FOV (or **encoder/photo-triggered capture** of 1 image per strip) plus validated compression so `2 MP` fits inside **`2 TB`** (`~1.45 TB` at JPEG-92 over 30 days).

---

## 6. Justified Final Recommendation

**Selected: B. `1600 × 1200` (`2 MP`)**
- Delivers **`5.33 px`** across a `0.4 mm` defect (comfortably exceeds Nyquist minimum and preferred 3–4 px range).
- Meets the **`≤ 0.5%` escape limit** (`0.0%` missed in the 40-pinhole test vs `7.5%` missed at `0.3 MP` under `INTER_AREA`).
- Runs comfortably in real time on the 4-core CPU edge PC (`~25.6 MB/s` raw, ~`1.45 TB` compressed over 30 days — fitting the `2 TB` disk).
- Avoids the unnecessary GigE bandwidth (`80 MB/s`), compute load, and `5.17 TB` compressed storage overrun of `6 MP`.
