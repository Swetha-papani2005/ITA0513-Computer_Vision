"""
run_all.py
----------
One-command runner for the reproducible non-interactive execution pipeline:
  1. Generate 30 synthetic strip images + 5 unseen-defect test images (if missing)
  2. Initialize empty human grading templates (Approaches A & B)
  3. Run Approach B OpenCV enhancement batch & timing benchmark
  4. Run Approach C automated inspection + repeatability + unseen-defect test
  5. Prepare 10-image VLM validation pack (template mode; live via vlm_validation.py)
  6. Compute metrics, Cohen's kappa, capacity limits, charts & results_summary.md
"""

import argparse
from pathlib import Path

from analyze_metrics import run_analysis
from automated_inspection import run_automated_pipeline
from generate_synthetic_dataset import generate_all
from image_assisted import create_decision_template, run_batch_enhance
from manual_inspection import create_template_if_missing
from vlm_validation import run_vlm_validation


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run full Task 1 CV inspection pipeline")
    parser.add_argument("--regen-dataset", action="store_true", help="Force regeneration of synthetic 30-strip dataset")
    args = parser.parse_args()

    dataset_dir = root / "dataset"
    existing_imgs = list(dataset_dir.glob("strip_*.jpg")) + list(dataset_dir.glob("strip_*.png"))
    if args.regen_dataset or len(existing_imgs) < 30:
        print("\n=== Step 1: Generating 30 synthetic strip images + 5 unseen defect images ===")
        generate_all(root)
    else:
        print(f"\n=== Step 1: Using existing {len(existing_imgs)} strip images in dataset/ ===")

    print("\n=== Step 2: Ensuring human grading CSV templates exist (Approaches A & B) ===")
    create_template_if_missing(root / "manual_results" / "manual_decisions.csv")
    create_decision_template(root / "manual_results" / "assisted_decisions.csv")

    print("\n=== Step 3: Running Approach B (OpenCV enhancement & timing) ===")
    run_batch_enhance(root)

    print("\n=== Step 4: Running Approach C (Automated inspection, repeatability & unseen test) ===")
    run_automated_pipeline(root)

    print("\n=== Step 5: Preparing VLM 10-image validation pack ===")
    run_vlm_validation(root, backend="template", model="TO_BE_SELECTED")

    print("\n=== Step 6: Computing metrics, capacity analysis, charts & markdown summary ===")
    run_analysis(root)
    print("\n[DONE] Pipeline complete! Check reports/results_summary.md and reports/*.png")


if __name__ == "__main__":
    main()
