"""
manual_inspection.py  (Approach A – Manual Visual Inspection)
-------------------------------------------------------------
Interactive tool for recording manual inspection decisions by 3 evaluators
across 2 independent rounds on all 30 tablet strip images.

Design principles:
- Randomizes image presentation order per (evaluator, round) with a fixed seed
  so evaluators cannot memorize the sequence from Round 1 to Round 2.
- Records every single decision (0 = ACCEPT, 1 = REJECT), defect type, notes,
  timestamp, and exact inspection/decision time in seconds.
- Supports resuming interrupted sessions (already-saved rows are skipped).
- NEVER fabricates evaluator decisions; human input is required.

Usage:
    python manual_inspection.py --evaluator E1 --round 1
    python manual_inspection.py --evaluator E1 --round 2
    python manual_inspection.py --status
    python manual_inspection.py --evaluator E2 --round 1 --cli-only
"""

import argparse
import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2


FIELDNAMES = [
    "evaluator",
    "round",
    "image",
    "presentation_order",
    "decision_code",       # 0 = ACCEPT, 1 = REJECT
    "decision_label",      # ACCEPT / REJECT
    "defect_type",         # none / missing / broken / wrong_colour / uncertain / other
    "decision_time_sec",
    "timestamp",
    "notes",
]

DEFECT_MAP = {
    "0": ("0", "ACCEPT", "none"),
    "a": ("0", "ACCEPT", "none"),
    "1": ("1", "REJECT", "unspecified"),
    "m": ("1", "REJECT", "missing"),
    "b": ("1", "REJECT", "broken"),
    "c": ("1", "REJECT", "wrong_colour"),
    "o": ("1", "REJECT", "other"),
}


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def list_strip_images(dataset_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return sorted(images, key=lambda p: p.name)


def load_existing_keys(csv_path: Path) -> Set[Tuple[str, int, str]]:
    """Return set of (evaluator, round, image) already recorded."""
    if not csv_path.exists():
        return set()
    keys: Set[Tuple[str, int, str]] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                keys.add((row["evaluator"], int(row["round"]), row["image"]))
            except (KeyError, ValueError):
                continue
    return keys


def append_row(csv_path: Path, row: Dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def print_status(csv_path: Path, evaluators: List[str], rounds: List[int], total_images: int) -> None:
    existing = load_existing_keys(csv_path)
    expected = len(evaluators) * len(rounds) * total_images
    print("=" * 58)
    print("Approach A (Manual Inspection) – Recording Progress")
    print("=" * 58)
    print(f"CSV path : {csv_path}")
    print(f"Progress : {len(existing)} / {expected} decisions recorded")
    print("-" * 58)
    for ev in evaluators:
        for rd in rounds:
            done = sum(1 for (e, r, _) in existing if e == ev and r == rd)
            status = "DONE" if done == total_images else "PENDING"
            print(f"  {ev} | Round {rd}: {done:2d} / {total_images:2d}  [{status}]")
    print("=" * 58)


def create_template_if_missing(csv_path: Path) -> None:
    """Create empty CSV with headers so downstream tools see the schema."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


def run_session(
    root: Path,
    evaluator: str,
    round_num: int,
    cli_only: bool = False,
) -> None:
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    csv_path = root / cfg["paths"]["manual_results_dir"] / "manual_decisions.csv"
    create_template_if_missing(csv_path)

    images = list_strip_images(dataset_dir)
    if not images:
        raise FileNotFoundError(f"No strip images found in {dataset_dir}")

    # Reproducible randomized presentation order per evaluator & round
    seed = int(cfg["manual_protocol"]["random_seed"]) + hash((evaluator, round_num)) % 10000
    order = images[:]
    random.Random(seed).shuffle(order)

    existing = load_existing_keys(csv_path)
    remaining = [(idx + 1, p) for idx, p in enumerate(order) if (evaluator, round_num, p.name) not in existing]
    if not remaining:
        print(f"[OK] {evaluator} Round {round_num} is already complete ({len(images)}/{len(images)} images).")
        return

    print("\n" + "=" * 62)
    print(f"MANUAL INSPECTION SESSION | Evaluator: {evaluator} | Round: {round_num}")
    print("=" * 62)
    print("Controls (type in window or terminal):")
    print("  0 or A = ACCEPT (no defect)")
    print("  M      = REJECT (missing tablet)")
    print("  B      = REJECT (broken/damaged tablet)")
    print("  C      = REJECT (wrong colour tablet)")
    print("  O      = REJECT (other defect)")
    print("  1      = REJECT (unspecified defect)")
    print("  Q      = Save & quit session (resume later)")
    print("=" * 62 + "\n")

    win_name = "Approach A - Manual Strip Inspection"
    if not cli_only:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 960, 440)

    try:
        for pos, img_path in remaining:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Could not read {img_path.name}, skipping.")
                continue

            if not cli_only:
                overlay = img.copy()
                banner = f"Manual | {evaluator} R{round_num} | {pos}/{len(images)} | Keys: [0]Accept [M]Missing [B]Broken [C]Colour [O]Other [Q]Quit"
                cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 32), (25, 25, 25), -1)
                cv2.putText(overlay, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(win_name, overlay)

            start_t = time.perf_counter()
            choice = ""
            while choice not in DEFECT_MAP and choice != "q":
                if not cli_only:
                    key = cv2.waitKey(0) & 0xFF
                    ch = chr(key).lower() if 0 < key < 128 else ""
                    if ch in DEFECT_MAP or ch == "q":
                        choice = ch
                    else:
                        print("  Invalid key. Use 0/A, M, B, C, O, 1, or Q.")
                else:
                    choice = input(f"[{pos:2d}/{len(images)}] {img_path.name} -> [0/M/B/C/O/1/Q]: ").strip().lower()

            elapsed = time.perf_counter() - start_t
            if choice == "q":
                print("\n[INFO] Session paused and progress saved.")
                break

            code, label, dtype = DEFECT_MAP[choice]
            notes = ""
            if cli_only and label == "REJECT":
                notes = input("  Optional note (Enter to skip): ").strip()

            append_row(csv_path, {
                "evaluator": evaluator,
                "round": round_num,
                "image": img_path.name,
                "presentation_order": pos,
                "decision_code": code,
                "decision_label": label,
                "defect_type": dtype,
                "decision_time_sec": f"{elapsed:.4f}",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "notes": notes,
            })
            print(f"  Saved {img_path.name}: {label} ({dtype}) in {elapsed:.2f}s")
    finally:
        if not cli_only:
            cv2.destroyAllWindows()

    print_status(csv_path, cfg["manual_protocol"]["evaluators"], cfg["manual_protocol"]["rounds"], len(images))


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = load_config(root)
    csv_path = root / cfg["paths"]["manual_results_dir"] / "manual_decisions.csv"
    images = list_strip_images(root / cfg["paths"]["dataset_dir"])

    parser = argparse.ArgumentParser(description="Approach A: Manual visual inspection logger")
    parser.add_argument("--evaluator", choices=cfg["manual_protocol"]["evaluators"], help="Evaluator ID (E1/E2/E3)")
    parser.add_argument("--round", type=int, choices=cfg["manual_protocol"]["rounds"], help="Inspection round (1 or 2)")
    parser.add_argument("--cli-only", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--status", action="store_true", help="Show recording progress without starting a session")
    parser.add_argument("--init-template", action="store_true", help="Create empty manual_decisions.csv template")
    args = parser.parse_args()

    if args.init_template:
        create_template_if_missing(csv_path)
        print(f"[OK] Template ready at: {csv_path}")
        return

    if args.status or (args.evaluator is None or args.round is None):
        create_template_if_missing(csv_path)
        print_status(csv_path, cfg["manual_protocol"]["evaluators"], cfg["manual_protocol"]["rounds"], len(images))
        if args.evaluator is None or args.round is None:
            print("To start a session: python manual_inspection.py --evaluator E1 --round 1")
        return

    run_session(root, args.evaluator, args.round, cli_only=args.cli_only)


if __name__ == "__main__":
    main()
