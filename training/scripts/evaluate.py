"""
Evaluation script for the OCR system.

Metrics computed:
  CER (Character Error Rate):
    How many character insertions/deletions/substitutions are needed
    to convert prediction to ground truth, divided by total ground-truth chars.
    Formula: CER = (S + D + I) / N   [Levenshtein distance / length]
    Target: < 8% on IAM test set, < 15% on real-world photos.

  WER (Word Error Rate):
    Same as CER but at word granularity.
    Typically WER ≈ 3–4× CER for English text.

  Field-level Accuracy:
    For structured forms: percentage of fields where extracted value
    EXACTLY matches ground truth (after normalization).
    This is the metric that matters most for downstream DB insertion.

  Partial Match Rate:
    Percentage of fields where Levenshtein distance ≤ 2.
    Useful for "close enough" acceptance in soft validation.

Usage:
    # Evaluate on FUNSD test set
    python training/scripts/evaluate.py --mode funsd --checkpoint training/checkpoints/trocr-finetuned

    # Evaluate on a custom annotation CSV
    python training/scripts/evaluate.py --mode csv --data_path my_annotations.csv
"""

import csv
import json
from pathlib import Path
from typing import List, Dict, Tuple
import argparse

import numpy as np
import cv2
from loguru import logger


# ── Metric implementations ───────────────────────────────────

def levenshtein(s1: str, s2: str) -> int:
    """Compute edit distance between two strings."""
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,    # deletion
                dp[i][j-1] + 1,    # insertion
                dp[i-1][j-1] + cost  # substitution
            )
    return dp[m][n]


def cer(pred: str, ref: str) -> float:
    """Character Error Rate."""
    if not ref:
        return 0.0 if not pred else 1.0
    return levenshtein(pred, ref) / len(ref)


def wer(pred: str, ref: str) -> float:
    """Word Error Rate."""
    pred_words = pred.split()
    ref_words  = ref.split()
    if not ref_words:
        return 0.0 if not pred_words else 1.0
    return levenshtein(pred_words, ref_words) / len(ref_words)


def field_accuracy(pred: str, ref: str) -> bool:
    """Exact match after lowercasing and stripping whitespace."""
    return pred.strip().lower() == ref.strip().lower()


def partial_match(pred: str, ref: str, max_dist: int = 2) -> bool:
    return levenshtein(pred.strip().lower(), ref.strip().lower()) <= max_dist


# ── Bulk evaluation ──────────────────────────────────────────

def evaluate_predictions(
    predictions: List[str],
    references:  List[str]
) -> Dict[str, float]:
    """
    Compute all metrics over lists of predictions and references.
    """
    assert len(predictions) == len(references), "Length mismatch"

    cer_scores = [cer(p, r) for p, r in zip(predictions, references)]
    wer_scores = [wer(p, r) for p, r in zip(predictions, references)]
    exact      = [field_accuracy(p, r) for p, r in zip(predictions, references)]
    partial    = [partial_match(p, r, max_dist=2) for p, r in zip(predictions, references)]

    return {
        "num_samples":      len(predictions),
        "mean_CER":         float(np.mean(cer_scores)),
        "median_CER":       float(np.median(cer_scores)),
        "mean_WER":         float(np.mean(wer_scores)),
        "exact_match":      float(np.mean(exact)),
        "partial_match_d2": float(np.mean(partial)),
    }


# ── FUNSD evaluation ─────────────────────────────────────────

def evaluate_on_funsd(checkpoint: str, data_path: str = "data/raw/funsd"):
    """
    Evaluate the pipeline on the FUNSD form understanding dataset.

    FUNSD: Form Understanding in Noisy Scanned Documents
    Download: https://guillaumejaume.github.io/FUNSD/
    Structure:
        funsd/
          dataset/
            training_data/annotations/  ← JSON files
            testing_data/annotations/   ← JSON files
            training_data/images/       ← PNG form images
            testing_data/images/        ← PNG form images
    """
    import sys, os
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from app.core.pipeline import FormOCRPipeline

    pipeline = FormOCRPipeline()
    ann_dir  = Path(data_path) / "dataset" / "testing_data" / "annotations"
    img_dir  = Path(data_path) / "dataset" / "testing_data" / "images"

    if not ann_dir.exists():
        logger.error(f"FUNSD annotations not found at {ann_dir}")
        logger.info("Download FUNSD from: https://guillaumejaume.github.io/FUNSD/")
        return

    all_preds, all_refs = [], []
    form_results = []

    for ann_file in sorted(ann_dir.glob("*.json")):
        img_file = img_dir / ann_file.with_suffix(".png").name

        with open(ann_file) as f:
            ann = json.load(f)

        img = cv2.imread(str(img_file))
        if img is None:
            logger.warning(f"Image not found: {img_file}")
            continue

        result = pipeline.run(img, ocr_backend="easyocr", layout_mode="heuristic")

        # Ground truth: collect all answer text
        gt_answers = [
            item["text"]
            for item in ann.get("form", [])
            if item["label"] == "answer"
        ]
        pred_values = list(result["fields"].values())

        # Align by position (simplified: compare sorted lists)
        for gt, pred in zip(gt_answers, pred_values):
            all_refs.append(gt)
            all_preds.append(pred)

        form_results.append({
            "file": ann_file.name,
            "gt_fields": len(gt_answers),
            "pred_fields": len(pred_values),
        })

    if all_preds:
        metrics = evaluate_predictions(all_preds, all_refs)
        logger.info("FUNSD Evaluation Results:")
        for k, v in metrics.items():
            logger.info(f"  {k:<25} {v:.4f}" if isinstance(v, float) else f"  {k:<25} {v}")
        return metrics


# ── CSV-based evaluation ─────────────────────────────────────

def evaluate_on_csv(data_path: str):
    """
    Evaluate on a custom annotation CSV.

    CSV format:
        image_path,field_name,ground_truth_value

    Example:
        data/samples/form1.jpg,Name,Ramesh Kumar
        data/samples/form1.jpg,Phone,9876543210
    """
    import sys
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from app.core.pipeline import FormOCRPipeline

    pipeline = FormOCRPipeline()
    rows     = []

    with open(data_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    # Group by image
    from itertools import groupby
    rows.sort(key=lambda r: r["image_path"])

    all_preds, all_refs = [], []

    for image_path, group in groupby(rows, key=lambda r: r["image_path"]):
        img = cv2.imread(image_path)
        if img is None:
            logger.warning(f"Skipping missing image: {image_path}")
            continue

        result = pipeline.run(img)
        fields = result["fields"]

        for item in group:
            field  = item["field_name"]
            gt_val = item["ground_truth_value"]
            pred_val = fields.get(field, "")
            all_refs.append(gt_val)
            all_preds.append(pred_val)

    if all_preds:
        metrics = evaluate_predictions(all_preds, all_refs)
        logger.info("Custom CSV Evaluation Results:")
        for k, v in metrics.items():
            logger.info(f"  {k:<25} {v:.4f}" if isinstance(v, float) else f"  {k:<25} {v}")
        return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode",       choices=["funsd", "csv"], default="funsd")
    p.add_argument("--data_path",  default="data/raw/funsd")
    p.add_argument("--checkpoint", default="microsoft/trocr-base-handwritten")
    args = p.parse_args()

    if args.mode == "funsd":
        evaluate_on_funsd(args.checkpoint, args.data_path)
    elif args.mode == "csv":
        evaluate_on_csv(args.data_path)
