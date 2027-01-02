# Task 10 — Re-apply and Adapt the Imaging Front-End

**Course:** ITA0513 – Computer Vision  
**Student:** P Reddy Swetha (`192311206`)  
**Baseline:** Task 9 Balanced Configuration (`2 MP` global-shutter GigE, `0.1 ms` LED dome strobe, `16 mm` calibrated lens, `8-bit` lossless, three-level CV, `₹1,42,000`)

---

## 1. Invalidated Assumptions (Task 9 → Task 10)

| Parameter | Old (Task 9) | New (Task 10) | Status & Engineering Impact |
|---|---|---|---|
| **Smallest defect** | `0.4 mm` | **`0.1 mm`** | **INVALID (`4×` finer)** — old `2 MP` gives only `1.33 px` (`< 2 px` Nyquist!) |
| **Belt speed** | `0.4 m/s` | **`0.8 m/s`** | **INVALID (`2×` faster)** — old `0.1 ms` strobe gives `0.080 mm` blur (`0.8×` defect!) |
| **Min. frame rate (`90 mm` FOV)** | `4.44 fps` | **`8.89 fps`** | **MODIFY (`2×` higher)** — `112.5 ms` cycle between consecutive FOVs |
| **Decision time budget** | `≤ 600 ms` | **`≤ 300 ms`** *(assumed)* | **MODIFY (`2×` tighter)** — halved proportionally to `2×` belt speed |
| **Ambient lighting** | `500–800 lux` FL | **Variable daylight** | **INVALID** — causes **`46,340` clipped pixels** without a light-tight hood |
| **Imaging mode** | Reflected only | **Reflected + transmission** | **REDESIGN** — internal/transmission-only defects are invisible (`0%`) from front |
| **Bit depth** | `8-bit` | **`10/12-bit`** | **MODIFY** — wider DR preserves subtle low-contrast internal voids |
| **Data volume / interface** | `25.6 MB/s` (1GigE) | **`160–185 MB/s`** | **REDESIGN** — exceeds `1 Gbps` GigE (~`110 MB/s` usable) → needs `5GigE/10GigE` |

---

## 2. Motion Blur Calculations at `0.8 m/s` (`800 mm/s`)

| Exposure | Blur @ `0.4 m/s` | Blur @ `0.8 m/s` | Ratio vs `0.1 mm` Defect | Status |
|---:|---:|---:|---:|:---:|
| `100 µs` (`0.10 ms`) | `0.040 mm` | **`0.080 mm`** | `0.80×` | **FAIL (smears)** |
| `50 µs` (`0.05 ms`) | `0.020 mm` | `0.040 mm` | `0.40×` | Marginal |
| **`25 µs` (`0.025 ms`)** | `0.010 mm` | **`0.020 mm`** | **`0.20×`** | **PASS (`≤ 0.25×`)** |
| `15 µs` (`0.015 ms`) | `0.006 mm` | `0.012 mm` | `0.12×` | PASS (`≤ 0.25×`) |

- **Line-scan C required line rate:** `4096 px` across `120 mm` = **`0.0293 mm/px`** (`3.41 px` per `0.1 mm` defect) → `800 mm/s ÷ 0.0293 mm/px =` **`27,307 lines/s (~27.3 kHz)`** (`36.6 µs` line period fits a `25 µs` exposure!).

---

## 3. Measured Comparison: Task 9 Baseline vs Strategies A, B, and C

*(16 surface `0.1 mm` defects + 16 transmission-only `0.1 mm` defects, threshold = `60 GL`)*

| Strategy | Decision | `px / 0.1 mm` | Blur | Surface % | Trans-Only % | Combined % | Daylight Clip | Data Rate | Est. Latency | Est. Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Task 9 Unchanged** | Baseline | `1.33` | `0.080 mm` | `93.8%` | **`0.0%`** | `46.9%` | `46,147 px` | `51.2 MB/s` | `64.0 ms` | `₹1,42,000` |
| **A. Retain + ROI** | `RETAIN` | `1.33` | `0.020 mm` | `81.2%` | **`0.0%`** | `40.6%` | `46,340 px` | `8.5 MB/s` | `48.6 ms` | `₹1,42,000` |
| **B. Modify (`12 MP`+Hood)** | `MODIFY` | `3.33` | `0.020 mm` | `100.0%` | **`0.0%`** | `50.0%` | **`0 px`** | **`160.0 MB/s`** | `121.3 ms` | `₹2,85,000` |
| **C. Redesign (Dual+`4k`) ✓** | **`REDESIGN`** | **`3.41`** | **`0.020 mm`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0 px`** | **`184.8 MB/s`** | **`123.4 ms`** | `₹5,40,000` |

> **Why A (`81.2%`) scored slightly below T9 (`93.8%`) on surface:** Classic **sub-Nyquist (`1.33 px`) sampling instability**! With only ~1 pixel across the `0.1 mm` defect, tiny shifts in blur/phase randomly push peak contrast above or below threshold. Cropping an ROI reduces pixels processed but **cannot improve `mm/px`**.

---

## 4. RETAIN / MODIFY / REDESIGN Decision & Operating Limit

**Final Decision: `REDESIGN` (Strategy C — Dual-Side Sensing Inside Enclosed Hood)**
- **Retain:** Existing reflected `2 MP` GigE camera + dome geometry for macro front-side layout, text & colour checks.
- **Modify:** Shorten strobe to **`≤ 25 µs`**, upgrade transmission quantization to **`10/12-bit`**, re-calibrate both cameras with rotary encoder sync, and fuse both streams inside the `≤ 300 ms` budget.
- **Redesign:** Add a **light-tight enclosure hood** (eliminating `46,340` daylight-clipped pixels), add a **back-lit transmission `4096 px` line-scan camera (`27.3 kHz`)**, and upgrade the network/PC link to **`5GigE/10GigE`** + expanded NVMe/RAID storage (`184.8 MB/s` exceeds `1 Gbps` GigE).
- **One Operating Condition Where Strategy C Would NO Longer Be Suitable:** If the customer switches to **100% opaque double-sided aluminium foil or solid printed cardboard blister backing**, back-lit transmission light is completely blocked—reducing C to a reflected-only system while paying for unused transmission hardware.

---

## 5. Few-Shot Learning with a Pretrained Foundation Model (New Defect Types)

When rare, previously unseen defect types appear (e.g., unusual delamination or novel coating streaks), **few-shot learning** with a pretrained vision backbone (e.g., DINOv2 / CLIP / ResNet embeddings) can rapidly prototype detectors from `5–20` labelled examples.

| Risk / Factor | Assessment for SafeCure Pharma | Audit-Ready Mitigation |
|---|---|---|
| **Limited samples** | `5–20` shots capture only narrow variation; high variance on unseen lighting/orientation | Treat as **flagged anomaly review**, not sole automated release gate, until ≥ `100+` validated samples exist |
| **Domain shift** | Natural-image pretraining (ImageNet/web) differs sharply from metallic foil & back-lit PVC | Adapt with site-specific controlled hood images; monitor embedding drift per shift |
| **False accept / reject** | High false-reject wastes good strips; even 1 false-accept risks violating `≤ 0.5%` escape | Run in **shadow mode** first; keep deterministic CV rules as hard safety guardrails |
| **Traceability & reproducibility** | Foundation-model embeddings are less intuitive to explain to pharma regulators | Pin exact **model version + weight hash + threshold + raw image + timestamp** for every strip; retain human QA sign-off |

**Recommendation:** Use few-shot foundation models only as a **secondary advisory / rapid-triage layer** during new-defect onboarding, then graduate validated defects into traceable, audited inspection rules or calibrated classifiers.
