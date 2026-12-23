"""
generate_synthetic_dataset.py
-----------------------------
Generates a clearly labelled SYNTHETIC (simulated) dataset of 30 pharmaceutical
tablet blister-pack strip images for demonstrating and benchmarking the three
inspection approaches when real factory photos are not yet available.

NOTE ON DATA INTEGRITY:
- Every image created by this script is tagged `synthetic_simulated` in
  `dataset/labels.csv`. It must be clearly disclosed as simulated in any
  academic report, and can be replaced anytime by dropping 30 real images
  (`strip_01.jpg` ... `strip_30.jpg`) into `dataset/` with an updated
  `dataset/labels.csv`.

Also generates 5 images in `unseen_defect_test/` containing defect types that
the rule-based automated inspector was NOT explicitly programmed to detect,
so we can empirically evaluate its blind spots and motivate corrective measures.
"""

import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


# Image & blister geometry (calibrated at 7.0 px/mm)
IMG_W, IMG_H = 800, 360
STRIP_W, STRIP_H = 680, 260
ROWS, COLS = 2, 5
PIXELS_PER_MM = 7.0
TABLET_RADIUS = 36  # ~10.3 mm diameter

# Colour palette (BGR)
NORMAL_TABLET_BGR = (232, 236, 240)  # Clean ivory-white tablet
WRONG_COLOURS: List[Tuple[str, Tuple[int, int, int]]] = [
    ("yellow", (75, 225, 245)),
    ("orange", (45, 140, 245)),
    ("pink", (165, 120, 240)),
    ("mint_green", (135, 215, 125)),
    ("sky_blue", (240, 180, 95)),
]


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def make_conveyor_background(rng: np.random.Generator) -> np.ndarray:
    """Create a dark matte conveyor belt background with subtle texture."""
    base = np.full((IMG_H, IMG_W, 3), (42, 45, 48), dtype=np.float32)
    # Subtle horizontal belt grain
    row_noise = rng.normal(0, 2.2, (IMG_H, 1, 1))
    pixel_noise = rng.normal(0, 3.0, (IMG_H, IMG_W, 3))
    bg = base + row_noise + pixel_noise
    return np.clip(bg, 0, 255).astype(np.uint8)


def create_foil_card(rng: np.random.Generator) -> np.ndarray:
    """Create a brushed dark-silver aluminum blister foil texture."""
    yy, xx = np.mgrid[0:STRIP_H, 0:STRIP_W]
    # Soft diagonal metallic sheen
    sheen = 128 + 18 * np.sin((xx * 0.008) + (yy * 0.012)) + 6 * np.cos(xx * 0.03)
    brush = rng.normal(0, 3.5, (STRIP_H, 1))
    grain = rng.normal(0, 2.0, (STRIP_H, STRIP_W))
    gray = np.clip(sheen + brush + grain, 75, 175)
    card = np.stack([gray * 0.99, gray * 1.0, gray * 1.01], axis=-1)
    card = np.clip(card, 0, 255).astype(np.uint8)

    # Subtle outer embossed border
    cv2.rectangle(card, (6, 6), (STRIP_W - 7, STRIP_H - 7), (158, 160, 164), 2)
    cv2.rectangle(card, (2, 2), (STRIP_W - 3, STRIP_H - 3), (88, 90, 94), 2)

    # Subtle stamped vertical crimp lines at edges
    for x in range(18, STRIP_W - 18, 22):
        cv2.line(card, (x, 10), (x, 16), (112, 114, 118), 1)
        cv2.line(card, (x, STRIP_H - 17), (x, STRIP_H - 11), (112, 114, 118), 1)
    return card


def get_pocket_centers() -> List[Tuple[int, int, int, int]]:
    """Return list of (row, col, cx, cy) inside strip-card coordinates."""
    centers = []
    margin_x = 76
    margin_y = 66
    step_x = (STRIP_W - 2 * margin_x) / (COLS - 1)
    step_y = (STRIP_H - 2 * margin_y) / (ROWS - 1)
    for r in range(ROWS):
        for c in range(COLS):
            cx = int(round(margin_x + c * step_x))
            cy = int(round(margin_y + r * step_y))
            centers.append((r, c, cx, cy))
    return centers


def draw_empty_pocket(card: np.ndarray, cx: int, cy: int, radius: int) -> None:
    """Draw a recessed empty metallic blister cavity."""
    # Outer raised rim
    cv2.circle(card, (cx, cy), radius + 12, (152, 155, 160), -1, cv2.LINE_AA)
    cv2.circle(card, (cx, cy), radius + 10, (98, 101, 106), 2, cv2.LINE_AA)
    # Recessed dark cavity with inner highlight
    cv2.circle(card, (cx, cy), radius + 7, (62, 65, 70), -1, cv2.LINE_AA)
    cv2.ellipse(
        card,
        (cx - 3, cy - 3),
        (radius + 2, radius + 2),
        0,
        200,
        340,
        (86, 89, 95),
        2,
        cv2.LINE_AA,
    )
    # Faint foil crease inside empty pocket
    cv2.ellipse(
        card,
        (cx + 4, cy + 5),
        (radius - 6, radius - 10),
        25,
        20,
        140,
        (78, 81, 86),
        1,
        cv2.LINE_AA,
    )


def build_tablet_sprite(
    radius: int,
    bgr: Tuple[int, int, int],
    rng: np.random.Generator,
    draw_score: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a shaded circular tablet RGBA-style (BGR + mask) sprite."""
    size = radius * 2 + 6
    c = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    dx = (xx - c) / float(radius)
    dy = (yy - c) / float(radius)
    dist = np.sqrt(dx * dx + dy * dy)

    mask = (dist <= 1.0).astype(np.uint8) * 255
    # Spherical dome shading from top-left light source
    light = np.clip(1.0 - 0.16 * (dx + 0.35) ** 2 - 0.16 * (dy + 0.35) ** 2, 0.78, 1.06)
    noise = rng.normal(0, 1.5, (size, size, 3))
    tablet = np.zeros((size, size, 3), dtype=np.float32)
    for ch in range(3):
        tablet[:, :, ch] = bgr[ch] * light + noise[:, :, ch]
    tablet = np.clip(tablet, 0, 255).astype(np.uint8)

    # Subtle bevel rim
    cv2.circle(tablet, (c, c), radius, (int(bgr[0] * 0.72), int(bgr[1] * 0.72), int(bgr[2] * 0.72)), 2, cv2.LINE_AA)
    # Optional subtle pharmaceutical score line
    if draw_score:
        line_col = (int(bgr[0] * 0.86), int(bgr[1] * 0.86), int(bgr[2] * 0.86))
        cv2.line(tablet, (c - radius + 10, c), (c + radius - 10, c), line_col, 1, cv2.LINE_AA)

    return tablet, mask


def paste_sprite(card: np.ndarray, sprite: np.ndarray, mask: np.ndarray, cx: int, cy: int) -> None:
    """Alpha-blend a sprite onto the strip card centered at (cx, cy)."""
    h, w = sprite.shape[:2]
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = x0 + w, y0 + h
    roi = card[y0:y1, x0:x1]
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    blended = sprite.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
    card[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def apply_broken_mask(mask: np.ndarray, defect_variant: str, rng: np.random.Generator) -> np.ndarray:
    """Carve a broken/chipped fracture out of a tablet mask."""
    h, w = mask.shape
    c = w // 2
    out = mask.copy()
    if defect_variant == "half":
        angle = rng.uniform(0, 180)
        rad = np.deg2rad(angle)
        nx, ny = np.cos(rad), np.sin(rad)
        yy, xx = np.mgrid[0:h, 0:w]
        # Jagged fracture line passing near center
        jitter = 3.5 * np.sin((xx + yy) * 0.32)
        side = (xx - c) * nx + (yy - c) * ny + jitter
        out[side > rng.uniform(2, 8)] = 0
    else:
        # Large wedge chip missing (~28-40% of tablet area)
        angle = rng.uniform(0, 360)
        rad = np.deg2rad(angle)
        px = int(c + np.cos(rad) * (w * 0.30))
        py = int(c + np.sin(rad) * (h * 0.30))
        pts = np.array([
            [px, py],
            [int(px + np.cos(rad - 0.95) * w * 0.7), int(py + np.sin(rad - 0.95) * h * 0.7)],
            [int(px + np.cos(rad + 0.95) * w * 0.7), int(py + np.sin(rad + 0.95) * h * 0.7)],
        ], dtype=np.int32)
        cv2.fillPoly(out, [pts], 0)
    return out


def apply_lighting(img: np.ndarray, lighting: str, rng: np.random.Generator) -> np.ndarray:
    """Simulate realistic hall lighting conditions."""
    out = img.astype(np.float32)
    h, w = out.shape[:2]
    if lighting == "dim":
        out *= 0.84
    elif lighting == "bright":
        out = out * 1.07 + 8
    elif lighting == "side_gradient":
        grad = np.linspace(0.86, 1.08, w, dtype=np.float32)[None, :, None]
        out *= grad
    elif lighting == "warm_hall":
        out[:, :, 0] *= 0.94  # slightly less blue
        out[:, :, 2] *= 1.05  # slightly warmer red
    # Light sensor noise
    out += rng.normal(0, 1.2, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def place_strip_on_canvas(
    card: np.ndarray,
    rng: np.random.Generator,
    lighting: str,
    jitter: bool = True,
) -> np.ndarray:
    """Place the blister strip onto the conveyor background with slight jitter."""
    canvas = make_conveyor_background(rng)
    dx = int(rng.integers(-12, 13)) if jitter else 0
    dy = int(rng.integers(-10, 11)) if jitter else 0
    x0 = (IMG_W - STRIP_W) // 2 + dx
    y0 = (IMG_H - STRIP_H) // 2 + dy
    # Drop shadow
    cv2.rectangle(canvas, (x0 + 6, y0 + 8), (x0 + STRIP_W + 6, y0 + STRIP_H + 8), (22, 24, 26), -1)
    canvas[y0:y0 + STRIP_H, x0:x0 + STRIP_W] = card
    return apply_lighting(canvas, lighting, rng)


def render_strip(
    defect_type: str,
    rng: np.random.Generator,
    py_rng: random.Random,
    lighting: str,
    unseen_mode: str = "",
) -> Tuple[np.ndarray, int, str]:
    """Render one complete tablet strip image and return (image, defect_count, details)."""
    card = create_foil_card(rng)
    centers = get_pocket_centers()
    defect_indices: List[int] = []
    details_parts: List[str] = []

    if defect_type in ("missing", "broken", "wrong_colour"):
        defect_count = py_rng.choice([1, 1, 2])
        defect_indices = sorted(py_rng.sample(range(ROWS * COLS), defect_count))
    elif unseen_mode:
        defect_indices = [py_rng.choice([2, 3, 6, 7])]
        defect_count = 1
    else:
        defect_count = 0

    for idx, (r, c, cx, cy) in enumerate(centers):
        draw_empty_pocket(card, cx, cy, TABLET_RADIUS)
        pos_label = f"R{r+1}C{c+1}"

        if idx in defect_indices and defect_type == "missing":
            details_parts.append(f"{pos_label}:missing")
            continue

        if idx in defect_indices and defect_type == "broken":
            variant = py_rng.choice(["half", "chip"])
            sprite, mask = build_tablet_sprite(TABLET_RADIUS, NORMAL_TABLET_BGR, rng)
            broken_mask = apply_broken_mask(mask, variant, rng)
            paste_sprite(card, sprite, broken_mask, cx, cy)
            details_parts.append(f"{pos_label}:broken_{variant}")
            continue

        if idx in defect_indices and defect_type == "wrong_colour":
            cname, cbgr = py_rng.choice(WRONG_COLOURS)
            sprite, mask = build_tablet_sprite(TABLET_RADIUS, cbgr, rng)
            paste_sprite(card, sprite, mask, cx, cy)
            details_parts.append(f"{pos_label}:wrong_colour_{cname}")
            continue

        # Default intact white tablet
        sprite, mask = build_tablet_sprite(TABLET_RADIUS, NORMAL_TABLET_BGR, rng)

        if idx in defect_indices and unseen_mode == "hairline_crack":
            # Very faint hairline fracture (1 px wide) — hard for area/circularity rules
            sc = sprite.shape[0] // 2
            cv2.line(sprite, (sc - 28, sc - 12), (sc - 4, sc + 4), (175, 178, 182), 1, cv2.LINE_AA)
            cv2.line(sprite, (sc - 4, sc + 4), (sc + 26, sc + 18), (175, 178, 182), 1, cv2.LINE_AA)
            details_parts.append(f"{pos_label}:hairline_crack")

        elif idx in defect_indices and unseen_mode == "ink_smudge":
            # Faint grey printer ink smudge on tablet face
            sc = sprite.shape[0] // 2
            overlay = sprite.copy()
            cv2.ellipse(overlay, (sc + 8, sc - 10), (10, 5), 32, 0, 360, (145, 148, 152), -1, cv2.LINE_AA)
            sprite = cv2.addWeighted(overlay, 0.55, sprite, 0.45, 0)
            details_parts.append(f"{pos_label}:ink_smudge")

        elif idx in defect_indices and unseen_mode == "foreign_speck":
            # Tiny dark particle embedded on intact tablet
            sc = sprite.shape[0] // 2
            cv2.circle(sprite, (sc + 10, sc + 7), 3, (95, 90, 88), -1, cv2.LINE_AA)
            details_parts.append(f"{pos_label}:foreign_speck")

        elif idx in defect_indices and unseen_mode == "micro_chip":
            # Tiny edge nick (~3% area) below programmed area/circularity threshold
            sc = sprite.shape[0] // 2
            cv2.circle(mask, (sc + TABLET_RADIUS - 1, sc - 6), 8, 0, -1)
            details_parts.append(f"{pos_label}:micro_chip")

        paste_sprite(card, sprite, mask, cx, cy)

    if unseen_mode == "foil_glare":
        # Strong diagonal glare streak across an otherwise ACCEPT strip
        overlay = card.copy()
        pts = np.array([[180, 0], [310, 0], [490, STRIP_H], [350, STRIP_H]], dtype=np.int32)
        cv2.fillPoly(overlay, [pts], (250, 252, 255))
        card = cv2.addWeighted(overlay, 0.48, card, 0.52, 0)
        details_parts.append("strip:specular_foil_glare")
        defect_count = 0

    img = place_strip_on_canvas(card, rng, lighting, jitter=True)
    details = ";".join(details_parts) if details_parts else "all_10_tablets_ok"
    return img, defect_count, details


def generate_all(root: Path, seed: int = 2026) -> None:
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    unseen_dir = root / cfg["paths"]["unseen_dir"]
    dataset_dir.mkdir(parents=True, exist_ok=True)
    unseen_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    # 30 balanced strips: 12 normal (ACCEPT), 6 missing, 6 broken, 6 wrong_colour
    plan = (
        ["none"] * 12
        + ["missing"] * 6
        + ["broken"] * 6
        + ["wrong_colour"] * 6
    )
    py_rng.shuffle(plan)
    lightings = ["normal", "normal", "dim", "bright", "side_gradient", "warm_hall"]

    labels_rows = []
    for i, dtype in enumerate(plan, start=1):
        fname = f"strip_{i:02d}.jpg"
        lighting = py_rng.choice(lightings)
        img, dcount, details = render_strip(dtype, rng, py_rng, lighting)
        cv2.imwrite(str(dataset_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        labels_rows.append({
            "image": fname,
            "condition": "ACCEPT" if dtype == "none" else "REJECT",
            "defect_type": dtype,
            "defect_count": dcount,
            "pocket_details": details,
            "lighting": lighting,
            "source": "synthetic_simulated",
        })

    labels_csv = root / cfg["paths"]["labels_csv"]
    with open(labels_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels_rows[0].keys()))
        writer.writeheader()
        writer.writerows(labels_rows)

    # 5 unseen-defect stress test strips (not covered by basic rules)
    unseen_specs = [
        ("unseen_01_hairline_crack.jpg", "REJECT", "hairline_crack", "Hairline crack across tablet face"),
        ("unseen_02_ink_smudge.jpg", "REJECT", "ink_smudge", "Printer ink smudge on tablet surface"),
        ("unseen_03_foil_glare.jpg", "ACCEPT", "foil_glare", "Strong specular glare streak over intact strip"),
        ("unseen_04_foreign_speck.jpg", "REJECT", "foreign_speck", "Tiny dark foreign particle on tablet"),
        ("unseen_05_micro_chip.jpg", "REJECT", "micro_chip", "Micro edge chip below rule threshold"),
    ]
    unseen_rows = []
    for fname, expected_cond, umode, desc in unseen_specs:
        img, dcount, details = render_strip("none", rng, py_rng, "normal", unseen_mode=umode)
        cv2.imwrite(str(unseen_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        unseen_rows.append({
            "image": fname,
            "expected_condition": expected_cond,
            "unseen_defect_type": umode,
            "description": desc,
            "pocket_details": details,
            "source": "synthetic_simulated",
        })

    unseen_csv = root / cfg["paths"]["unseen_labels_csv"]
    with open(unseen_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(unseen_rows[0].keys()))
        writer.writeheader()
        writer.writerows(unseen_rows)

    print(f"[OK] Generated {len(labels_rows)} strip images in: {dataset_dir}")
    print(f"[OK] Ground-truth CSV written to: {labels_csv}")
    print(f"[OK] Generated {len(unseen_rows)} unseen-defect test images in: {unseen_dir}")
    counts = {k: plan.count(k) for k in ("none", "missing", "broken", "wrong_colour")}
    print(f"     Class distribution: {counts}")


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parent)
