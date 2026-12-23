"""
vlm_validation.py  (Vision–Language Model Validation on 10 Strip Images)
------------------------------------------------------------------------
Validates a Vision–Language Model (e.g., Florence-2, LLaVA via Ollama,
Gemini, or OpenAI Vision) on a balanced 10-image subset using one fixed prompt.

Metrics captured:
  - Repeatability (Run 1 vs Run 2 decision agreement & Cohen's kappa)
  - Explainability (whether model gives a concise, defect-specific reason)
  - Latency (seconds per image)
  - Defect-detection reliability (accuracy vs ground-truth labels.csv)

Backends supported:
  - template  (DEFAULT, safe offline): selects 10 balanced images, copies them
              to `vlm_results/sample_10_images/`, exports fixed prompt & empty
              results CSV schema ready for live VLM evaluation.
  - ollama    : local Ollama server (e.g. `--model llava` or `llama3.2-vision`)
  - florence2 : local HuggingFace model (e.g. `--model microsoft/Florence-2-base`)
  - gemini    : Google Gemini REST API (reads GEMINI_API_KEY from environment)
  - openai    : OpenAI Vision REST API (reads OPENAI_API_KEY from environment)

Usage:
    python vlm_validation.py --backend template
    python vlm_validation.py --backend ollama --model llava
    python vlm_validation.py --backend gemini --model gemini-2.5-flash
    python vlm_validation.py --backend florence2 --model microsoft/Florence-2-base
"""

import argparse
import base64
import csv
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests


DECISION_FIELDS = [
    "image",
    "ground_truth",
    "gt_defect_type",
    "run",
    "model",
    "backend",
    "parsed_decision",      # ACCEPT / REJECT / UNCERTAIN
    "decision_code",        # 0 / 1 / -1
    "latency_sec",
    "explanation",
    "mentions_defect_term", # YES / NO (proxy for explainability completeness)
    "correct_vs_gt",        # YES / NO / UNCERTAIN
    "raw_response",
]


def load_config(root: Path) -> Dict:
    with open(root / "config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def select_balanced_10(labels_csv: Path, num_images: int = 10) -> List[Dict]:
    """
    Pick a balanced stratified subset across classes:
      4 normal (ACCEPT), 2 missing, 2 broken, 2 wrong_colour (for N=10).
    """
    with open(labels_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_type: Dict[str, List[Dict]] = {}
    for r in rows:
        by_type.setdefault(r["defect_type"], []).append(r)

    quotas = [("none", 4), ("missing", 2), ("broken", 2), ("wrong_colour", 2)]
    selected: List[Dict] = []
    used = set()
    for dtype, q in quotas:
        for r in by_type.get(dtype, [])[:q]:
            selected.append(r)
            used.add(r["image"])

    # Fill up if dataset uses custom defect labels or smaller classes
    if len(selected) < num_images:
        for r in rows:
            if r["image"] not in used:
                selected.append(r)
                used.add(r["image"])
            if len(selected) >= num_images:
                break
    return sorted(selected[:num_images], key=lambda r: r["image"])


def parse_vlm_output(raw_text: str) -> Tuple[str, int, str]:
    """Extract ACCEPT / REJECT / UNCERTAIN decision and defect-term check."""
    text = (raw_text or "").strip()
    upper = text.upper()
    if re.search(r"\bREJECT\b", upper) and not re.search(r"\bACCEPT\b", upper):
        decision, code = "REJECT", 1
    elif re.search(r"\bACCEPT\b", upper) and not re.search(r"\bREJECT\b", upper):
        decision, code = "ACCEPT", 0
    elif re.search(r"\bUNCERTAIN\b", upper):
        decision, code = "UNCERTAIN", -1
    else:
        # Tie-breaker: inspect which keyword appears first
        m = re.search(r"\b(REJECT|ACCEPT|UNCERTAIN)\b", upper)
        if m:
            decision = m.group(1)
            code = {"ACCEPT": 0, "REJECT": 1, "UNCERTAIN": -1}[decision]
        else:
            decision, code = "UNCERTAIN", -1

    mentions = "YES" if re.search(r"(missing|empty|broken|chip|crack|damage|colou?r|yellow|orange|pink|green|blue|intact|normal|all\s+10)", text, re.I) else "NO"
    return decision, code, mentions


def encode_image_b64(img_path: Path) -> str:
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


def call_ollama(img_path: Path, prompt: str, model: str) -> Tuple[str, float]:
    url = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [encode_image_b64(img_path)],
        "stream": False,
        "options": {"temperature": 0.0},
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=180)
    resp.raise_for_status()
    latency = time.perf_counter() - t0
    return resp.json().get("response", "").strip(), latency


def call_gemini(img_path: Path, prompt: str, model: str) -> Tuple[str, float]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": encode_image_b64(img_path)}},
            ]
        }],
        "generationConfig": {"temperature": 0.0},
    }
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    latency = time.perf_counter() - t0
    candidates = resp.json().get("candidates", [])
    text = candidates[0]["content"]["parts"][0]["text"].strip() if candidates else ""
    return text, latency


def call_openai(img_path: Path, prompt: str, model: str) -> Tuple[str, float]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    b64 = encode_image_b64(img_path)
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
    }
    t0 = time.perf_counter()
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    latency = time.perf_counter() - t0
    text = resp.json()["choices"][0]["message"]["content"].strip()
    return text, latency


def load_florence2(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True).to(device)
    model.eval()
    return model, processor, device, dtype


def call_florence2(img_path: Path, prompt: str, loaded_bundle) -> Tuple[str, float]:
    import torch
    from PIL import Image
    model, processor, device, dtype = loaded_bundle
    image = Image.open(img_path).convert("RGB")
    task_prompt = "<MORE_DETAILED_CAPTION>"
    t0 = time.perf_counter()
    inputs = processor(text=task_prompt, images=image, return_tensors="pt").to(device, dtype)
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            do_sample=False,
        )
    raw = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(raw, task=task_prompt, image_size=(image.width, image.height))
    latency = time.perf_counter() - t0
    caption = str(parsed.get(task_prompt, raw))
    # Florence-2 is caption/grounding oriented; flag manual classification note transparently
    return f"UNCERTAIN (Florence-2 caption only): {caption}", latency


def run_vlm_validation(root: Path, backend: str, model: str) -> None:
    cfg = load_config(root)
    dataset_dir = root / cfg["paths"]["dataset_dir"]
    labels_csv = root / cfg["paths"]["labels_csv"]
    vlm_dir = root / cfg["paths"]["vlm_results_dir"]
    sample_dir = vlm_dir / "sample_10_images"
    sample_dir.mkdir(parents=True, exist_ok=True)

    num_images = int(cfg["vlm"]["num_images"])
    repeat_runs = int(cfg["vlm"]["repeat_runs"])
    prompt = str(cfg["vlm"]["fixed_prompt"])

    selected = select_balanced_10(labels_csv, num_images)

    # Save fixed prompt & selected image manifest + copy 10 images for convenience
    (vlm_dir / "vlm_prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    with open(vlm_dir / "vlm_selected_10.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0].keys()))
        w.writeheader()
        w.writerows(selected)

    for old in sample_dir.glob("*"):
        if old.is_file():
            old.unlink()
    for r in selected:
        src = dataset_dir / r["image"]
        if src.exists():
            shutil.copy2(src, sample_dir / r["image"])

    out_csv = vlm_dir / "vlm_decisions.csv"
    if backend == "template":
        rows = []
        for r in selected:
            for run_idx in range(1, repeat_runs + 1):
                rows.append({
                    "image": r["image"],
                    "ground_truth": r["condition"],
                    "gt_defect_type": r["defect_type"],
                    "run": run_idx,
                    "model": model or "TO_BE_SELECTED",
                    "backend": "PENDING",
                    "parsed_decision": "",
                    "decision_code": "",
                    "latency_sec": "",
                    "explanation": "",
                    "mentions_defect_term": "",
                    "correct_vs_gt": "",
                    "raw_response": "",
                })
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"[OK] Prepared VLM validation pack ({len(selected)} balanced images, {repeat_runs} runs each)")
        print(f"     Images copied to : {sample_dir}")
        print(f"     Fixed prompt     : {vlm_dir / 'vlm_prompt.txt'}")
        print(f"     Results template : {out_csv}")
        print("     Run live later with: python vlm_validation.py --backend ollama --model llava")
        return

    florence_bundle = load_florence2(model) if backend == "florence2" else None
    rows = []
    for run_idx in range(1, repeat_runs + 1):
        print(f"\n--- VLM Run {run_idx}/{repeat_runs} | backend={backend} | model={model} ---")
        for r in selected:
            img_path = dataset_dir / r["image"]
            if backend == "ollama":
                raw, latency = call_ollama(img_path, prompt, model)
            elif backend == "gemini":
                raw, latency = call_gemini(img_path, prompt, model)
            elif backend == "openai":
                raw, latency = call_openai(img_path, prompt, model)
            elif backend == "florence2":
                raw, latency = call_florence2(img_path, prompt, florence_bundle)
            else:
                raise ValueError(f"Unsupported backend: {backend}")

            decision, code, mentions = parse_vlm_output(raw)
            if decision == "UNCERTAIN":
                correct = "UNCERTAIN"
            else:
                correct = "YES" if decision == r["condition"] else "NO"
            short_expl = " ".join(raw.split())[:280]
            print(f"  {r['image']}: GT={r['condition']:6s} | VLM={decision:9s} | {latency:.2f}s | {correct}")

            rows.append({
                "image": r["image"],
                "ground_truth": r["condition"],
                "gt_defect_type": r["defect_type"],
                "run": run_idx,
                "model": model,
                "backend": backend,
                "parsed_decision": decision,
                "decision_code": code,
                "latency_sec": f"{latency:.4f}",
                "explanation": short_expl,
                "mentions_defect_term": mentions,
                "correct_vs_gt": correct,
                "raw_response": raw,
            })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n[OK] Saved VLM validation results -> {out_csv}")


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Validate a Vision-Language Model on 10 strip images")
    parser.add_argument(
        "--backend",
        choices=["template", "ollama", "florence2", "gemini", "openai"],
        default="template",
        help="Inference backend (default: template dry-run)",
    )
    parser.add_argument("--model", default="", help="Model name/ID for selected backend")
    args = parser.parse_args()

    default_models = {
        "template": "TO_BE_SELECTED",
        "ollama": "llava",
        "florence2": "microsoft/Florence-2-base",
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
    }
    model = args.model or default_models[args.backend]
    run_vlm_validation(root, args.backend, model)


if __name__ == "__main__":
    main()
