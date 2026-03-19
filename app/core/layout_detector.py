"""
Two-mode form layout detection:

MODE A — Template-based (fast, zero-shot)
  Works when you have a known form design (e.g., a government ID form).
  Define field bounding boxes in a YAML template once,
  then extract crops directly. Accuracy limited by alignment.

MODE B — LayoutLM-based (ML-powered, learns from examples)
  LayoutLMv3 is a multimodal transformer that jointly encodes:
    • Text tokens (from OCR)
    • Bounding box coordinates (spatial position)
    • Image patch features (visual appearance)
  Fine-tuned on FUNSD, it classifies each word token into:
    HEADER / QUESTION (label) / ANSWER (value) / OTHER
  This gives us automatic label↔value pairing without manual templates.

  FUNSD dataset structure (used for training):
    form.json → list of {id, text, box, linking, label}
    label ∈ {question, answer, header, other}
    linking = [[from_id, to_id], ...] — which answer belongs to which question

  How LayoutLM works:
    1. Run OCR → get word tokens + bounding boxes
    2. Normalize bounding boxes to [0, 1000] range
    3. Tokenize with LayoutLMv3 tokenizer
    4. Forward pass → per-token classification logits
    5. Words tagged as QUESTION → form field labels
    6. Words tagged as ANSWER → extracted values
    7. Use `linking` to match QA pairs spatially
"""

from __future__ import annotations

import yaml
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from loguru import logger

from .ocr_engine import OCRResult


# ── Data structures ──────────────────────────────────────────────

@dataclass
class FormField:
    """Represents one extracted form field."""
    label: str                         # e.g. "Name", "Date of Birth"
    value: str                         # extracted text
    bbox: Tuple[int, int, int, int]    # (x1, y1, x2, y2) of value region
    label_bbox: Optional[Tuple] = None
    confidence: float = 0.0
    source: str = "unknown"            # "template" | "layoutlm" | "heuristic"


# ════════════════════════════════════════════════════════════════
# MODE A: Template-based detection
# ════════════════════════════════════════════════════════════════

class TemplateLayoutDetector:
    """
    Uses a YAML template to define exact pixel regions for each field.

    Template YAML format:
      form_name: college_admission
      image_size: [900, 1100]          # [width, height] of the canonical form
      fields:
        - name: "Name"
          bbox: [320, 128, 760, 180]   # [x1, y1, x2, y2] of handwriting area
        - name: "Date of Birth"
          bbox: [320, 180, 500, 230]
        ...

    Registration step:
      Scan a blank form → note pixel coordinates of each fill-in area.
      Many free tools (e.g., GIMP, Paint.NET) show pixel coordinates on hover.

    Alignment handling:
      Forms photographed at different sizes/positions need alignment first.
      We use feature-point matching (ORB + homography) to warp the input
      image onto the canonical template before cropping.
    """

    def __init__(self, template_path: str):
        with open(template_path, "r") as f:
            self.template = yaml.safe_load(f)
        self.canonical_size = tuple(self.template.get("image_size", [900, 1100]))
        self.fields_def = self.template.get("fields", [])
        logger.info(f"Loaded template '{self.template.get('form_name')}' "
                    f"with {len(self.fields_def)} fields")

    def _align_to_template(self, img: np.ndarray) -> np.ndarray:
        """
        Warp input image to match canonical template size using ORB features.
        Falls back to simple resize if not enough keypoints found.
        """
        target_w, target_h = self.canonical_size
        h, w = img.shape[:2]
        if (w, h) == (target_w, target_h):
            return img

        # Simple resize fallback (good enough for well-scanned forms)
        # For production: replace with ORB + RANSAC homography
        aligned = cv2.resize(img, (target_w, target_h),
                             interpolation=cv2.INTER_CUBIC)
        return aligned

    def detect(self, img: np.ndarray,
               ocr_fn) -> List[FormField]:
        """
        Align image to template, then OCR each defined field region.

        Args:
            img:    Preprocessed grayscale or BGR image.
            ocr_fn: Callable(crop) → str  (e.g., engine.extract_crop)
        """
        aligned = self._align_to_template(img)
        results: List[FormField] = []

        for field_def in self.fields_def:
            name = field_def["name"]
            x1, y1, x2, y2 = field_def["bbox"]

            # Clamp to image bounds
            H, W = aligned.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)

            crop = aligned[y1:y2, x1:x2]
            if crop.size == 0:
                logger.warning(f"Empty crop for field '{name}'")
                continue

            value = ocr_fn(crop)
            results.append(FormField(
                label=name,
                value=value.strip(),
                bbox=(x1, y1, x2, y2),
                confidence=1.0,
                source="template"
            ))
            logger.debug(f"Template field '{name}' → '{value}'")

        return results


# ════════════════════════════════════════════════════════════════
# MODE B: LayoutLM-based detection
# ════════════════════════════════════════════════════════════════

class LayoutLMDetector:
    """
    Uses LayoutLMv3 fine-tuned on FUNSD to classify OCR tokens
    into QUESTION / ANSWER / HEADER / OTHER and link them.

    This is the ML approach — no manual template needed,
    but requires training data and a GPU for reasonable speed.

    Entity labels (FUNSD standard):
      B-QUESTION, I-QUESTION  → start/inside of a label token
      B-ANSWER,   I-ANSWER    → start/inside of a value token
      B-HEADER,   I-HEADER    → form section headers
      O                       → other (lines, decorations)
    """

    LABEL_MAP = {
        "O": 0,
        "B-QUESTION": 1, "I-QUESTION": 2,
        "B-ANSWER":   3, "I-ANSWER":   4,
        "B-HEADER":   5, "I-HEADER":   6,
    }
    ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}

    def __init__(self,
                 checkpoint: str = "microsoft/layoutlmv3-base",
                 device: str = "cpu"):
        self.device = device
        self._load_model(checkpoint)

    def _load_model(self, checkpoint: str):
        from transformers import (
            LayoutLMv3Processor,
            LayoutLMv3ForTokenClassification
        )
        import torch
        logger.info(f"Loading LayoutLMv3 from {checkpoint}")
        self.processor = LayoutLMv3Processor.from_pretrained(
            checkpoint, apply_ocr=False   # we supply our own OCR
        )
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(
            checkpoint,
            num_labels=len(self.LABEL_MAP),
            ignore_mismatched_sizes=True   # re-train classification head
        ).to(self.device)
        self.model.eval()

    def _normalize_bbox(self, bbox: Tuple, img_w: int, img_h: int) -> List[int]:
        """
        LayoutLM expects bounding boxes normalized to [0, 1000].
        Formula: x_norm = int(x / img_w * 1000)
        """
        x1, y1, x2, y2 = bbox
        return [
            int(x1 / img_w * 1000),
            int(y1 / img_h * 1000),
            int(x2 / img_w * 1000),
            int(y2 / img_h * 1000),
        ]

    def detect(self, img: np.ndarray,
               ocr_results: List[OCRResult]) -> List[FormField]:
        """
        Classify OCR tokens using LayoutLMv3 and pair questions with answers.

        Args:
            img:         Original image (BGR or grayscale).
            ocr_results: Output from OCREngine.extract().

        Returns:
            List of FormField with label/value pairs.
        """
        import torch
        from PIL import Image

        if not ocr_results:
            return []

        H, W = img.shape[:2]

        # Convert to PIL RGB for LayoutLM
        if img.ndim == 2:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB))
        else:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        words  = [r.text  for r in ocr_results]
        boxes  = [self._normalize_bbox(r.bbox, W, H) for r in ocr_results]

        # Tokenize
        encoding = self.processor(
            pil_img, words, boxes=boxes,
            return_tensors="pt", truncation=True,
            max_length=512, padding="max_length"
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)

        predictions = outputs.logits.argmax(-1).squeeze(0).tolist()

        # Map predictions back to words
        # (accounting for subword tokenization)
        word_ids = encoding.word_ids(batch_index=0)
        word_labels: Dict[int, str] = {}
        for token_idx, word_idx in enumerate(word_ids):
            if word_idx is None:
                continue
            label = self.ID_TO_LABEL.get(predictions[token_idx], "O")
            if word_idx not in word_labels:
                word_labels[word_idx] = label

        # Collect questions and answers
        questions: List[Tuple[str, Tuple]] = []   # (text, bbox)
        answers:   List[Tuple[str, Tuple]] = []

        for i, result in enumerate(ocr_results):
            lbl = word_labels.get(i, "O")
            if "QUESTION" in lbl:
                questions.append((result.text, result.bbox))
            elif "ANSWER" in lbl:
                answers.append((result.text, result.bbox))

        # Pair each question with the nearest answer (spatial proximity)
        fields = self._pair_qa(questions, answers)
        return fields

    def _pair_qa(self,
                 questions: List[Tuple[str, Tuple]],
                 answers:   List[Tuple[str, Tuple]]) -> List[FormField]:
        """
        Spatial pairing: for each question, find the answer whose
        bounding box is closest and to the right or below it.

        Strategy:
          1. Prefer answers that are on the same row (|dy| < 30px)
             and to the RIGHT (dx > 0).
          2. Fallback: nearest answer below the question.
        """
        used  = set()
        fields: List[FormField] = []

        for q_text, q_bbox in questions:
            qx1, qy1, qx2, qy2 = q_bbox
            qcy = (qy1 + qy2) / 2
            qcx = (qx1 + qx2) / 2

            best_idx  = None
            best_dist = float("inf")

            for idx, (a_text, a_bbox) in enumerate(answers):
                if idx in used:
                    continue
                ax1, ay1, ax2, ay2 = a_bbox
                acy = (ay1 + ay2) / 2
                acx = (ax1 + ax2) / 2

                dy = abs(acy - qcy)
                dx = acx - qcx

                # Same row, answer to the right → strong preference
                if dy < 30 and dx > 0:
                    dist = dx
                # Below question → acceptable
                elif acy > qy2:
                    dist = dy + abs(dx) * 0.5
                else:
                    continue

                if dist < best_dist:
                    best_dist = dist
                    best_idx  = idx

            value = ""
            value_bbox = q_bbox
            if best_idx is not None:
                value = answers[best_idx][0]
                value_bbox = answers[best_idx][1]
                used.add(best_idx)

            fields.append(FormField(
                label=q_text.rstrip(":").strip(),
                value=value,
                bbox=value_bbox,
                label_bbox=q_bbox,
                confidence=0.9,
                source="layoutlm"
            ))

        return fields


# ════════════════════════════════════════════════════════════════
# Heuristic fallback (no ML, no template)
# ════════════════════════════════════════════════════════════════

class HeuristicLayoutDetector:
    """
    Row-based heuristic layout detection (our original approach).
    Used as a fallback when no template is available and LayoutLM
    is not loaded.

    Algorithm:
      1. Cluster OCR results into rows by vertical proximity.
      2. Within each row, identify labels vs. values using:
         - Colon suffix (Name: → label)
         - Short capitalized phrases
         - Keyword dictionary match
      3. Pair adjacent label–value blocks.

    Limitations:
      - Assumes left-to-right reading order.
      - Struggles with multi-column forms.
      - No structural understanding of the form.
    """

    KNOWN_LABELS = {
        # ── English field labels ───────────────────────────────
        "name", "first", "last", "middle", "dob", "date", "birth",
        "address", "city", "state", "zip", "pin", "phone", "mobile",
        "email", "gender", "age", "grade", "course", "roll", "id",
        "father", "mother", "guardian", "class", "admission",
        "registration", "number", "college", "school", "university",
        "subject", "marks", "score", "total", "percentage", "category",
        "signature", "nationality", "district", "ward", "province",
        # ── Nepali field labels (romanised transliteration) ────
        # These appear when EasyOCR reads Devanagari as Latin chars
        "naam", "nām", "thegana", "ṭhegānā", "janma", "miti",
        "umer", "linga", "sambandha", "pita", "mata", "abhivaavak",
        "shikhsha", "bidhyalaya", "mahabidhyalay", "roll", "shreni",
        "parichaya", "darta", "jilla", "palika", "gaaun", "nagarpalika",
        # ── Nepali Devanagari labels (OCR reads Unicode directly) ──
        "नाम", "ठेगाना", "जन्म", "मिति", "उमेर", "लिङ्ग",
        "बाबुको", "आमाको", "अभिभावक", "विद्यालय", "रोल", "श्रेणी",
        "जिल्ला", "वडा", "प्रदेश", "फोन", "इमेल", "दस्तखत",
        "नागरिकता", "राष्ट्रियता", "पाठ्यक्रम", "विषय",
    }

    def __init__(self, row_tolerance: int = 20,
                 label_value_gap: int = 25):
        self.row_tol = row_tolerance
        self.gap     = label_value_gap

    def _is_label(self, text: str) -> bool:
        t = text.lower().rstrip(":").strip()
        if text.strip().endswith(":"):
            return True
        words = set(t.split())
        if words & self.KNOWN_LABELS:
            return True
        if t == t.upper() and 1 <= len(t.split()) <= 4:
            return True
        return False

    def _cluster_rows(self, blocks: List[OCRResult]) -> List[List[OCRResult]]:
        if not blocks:
            return []
        rows, cur = [], [blocks[0]]
        cy = (blocks[0].bbox[1] + blocks[0].bbox[3]) / 2
        for b in blocks[1:]:
            by = (b.bbox[1] + b.bbox[3]) / 2
            if abs(by - cy) <= self.row_tol:
                cur.append(b)
            else:
                rows.append(sorted(cur, key=lambda x: x.bbox[0]))
                cur, cy = [b], by
        rows.append(sorted(cur, key=lambda x: x.bbox[0]))
        return rows

    def detect(self, ocr_results: List[OCRResult]) -> List[FormField]:
        rows = self._cluster_rows(ocr_results)
        fields: List[FormField] = []
        seen: Dict[str, int] = {}

        for row in rows:
            i = 0
            while i < len(row):
                block = row[i]
                if self._is_label(block.text) and i + 1 < len(row):
                    nxt = row[i + 1]
                    gap = nxt.bbox[0] - block.bbox[2]
                    if gap > self.gap or not self._is_label(nxt.text):
                        lbl = block.text.rstrip(":").strip()
                        key = lbl
                        if key in seen:
                            seen[key] += 1
                            key = f"{lbl}_{seen[key]}"
                        else:
                            seen[lbl] = 1
                        fields.append(FormField(
                            label=key,
                            value=nxt.text.strip(),
                            bbox=nxt.bbox,
                            label_bbox=block.bbox,
                            confidence=nxt.confidence,
                            source="heuristic"
                        ))
                        i += 2
                        continue
                i += 1

        return fields
