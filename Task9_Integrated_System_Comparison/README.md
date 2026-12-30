# Task 9 — Applications and the Integrated System: Compare Complete Front-End Configurations

Combines design choices across **Tasks 1–8** for the **SafeCure Pharma** tablet blister-pack inspection line, comparing **A (Budget)**, **B (Balanced)**, and **C (Premium)** on the same 75 held-out test strips (`5 classes × 5 conditions`), plus **Option D (Smart AI Camera)** vendor pricing.

> **Note:** Requested alongside "task 8", matching the uploaded sheet titled **TASK 9 – Applications and the Integrated System**.

## Key Files

| File | Description |
|---|---|
| `integrated_comparison.py` | End-to-end simulation & evaluation of A (Budget), B (Balanced), and C (Premium) on 75 test strips |
| `generate_screenshots.py` | Generates dashboard, original block diagram, visual comparison & console screenshots |
| `reports/REPORT.md` | Complete report with cited real vendor BOM, Design Decision Table, Applications Transfer Table & defended choice |
| `results/` | CSV tables (`system_comparison_summary.csv`, `condition_accuracy.csv`, `per_image_predictions.csv`, `console_output.txt`) |
| `sample_captures/` | Representative simulated captures through A, B, and C |
| `screenshots/` | 4 visual screenshots |

## Screenshots

### 1. Integrated System Comparison Dashboard
![Dashboard](./screenshots/01_system_comparison_dashboard.png)

### 2. End-to-End Block Diagram & Time Budget
![Block Diagram](./screenshots/02_end_to_end_block_diagram.png)

### 3. Simulated Front-End Captures (A vs B vs C)
![Captures](./screenshots/03_simulated_configurations_visual.png)

### 4. Console Output
![Console Output](./screenshots/04_console_output_screenshot.png)

## How to Run

```powershell
python integrated_comparison.py
python generate_screenshots.py
```

> **Data Provenance Note:** Blister-strip frames are synthetically simulated to test front-end physics (rolling skew, `100 Hz` flicker, JPEG-70 loss, strobe suppression, `±6%` height shift, and touching strips) fairly across all three configurations.
