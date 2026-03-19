"""
Multi-model OCR engine with three backends:

  Backend 1 — EasyOCR   (best out-of-the-box; recommended for baseline)
  Backend 2 — Tesseract (fast; lower handwriting accuracy)
  Backend 3 — TrOCR     (Microsoft transformer; best accuracy when fine-tuned)

Architecture decision:
  Use EasyOCR for full-page detection (returns bounding boxes + text).
  Optionally re-run crop regions through TrOCR for higher confidence.
  This hybrid strategy ('detect with EasyOCR, refine with TrOCR') is a
  common production trick that boosts accuracy without retraining a
  full detection model.

Key concept — CRNN (used internally by EasyOCR):
  CNN → feature maps from the image strip
  BiLSTM → captures left-right context
  CTC loss → aligns variable-length sequences without explicit segmentation

TrOCR concept:
  ViT image encoder → patch embeddings from the text image crop
  GPT-2-style decoder → auto-regressive character sequence generation
  Pre-trained on IAM + printed text; fine-tune on your domain data.
"""

from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from loguru import logger

# ── Lazy imports (heavy deps; only loaded when backend is used) ──
_easyocr_reader  = None
_trocr_processor = None
_trocr_model     = None


@dataclass
class OCRResult:
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    backend: str = "unknown"

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


# ════════════════════════════════════════════════════════════════
# Backend 1: EasyOCR
# ════════════════════════════════════════════════════════════════

class EasyOCRBackend:
    """
    Wraps EasyOCR for full-page text detection + recognition.

    EasyOCR pipeline internally:
      CRAFT detector → text region proposals
      CRNN recognizer → transcribes each region

    Tip: set paragraph=False so you get per-word bounding boxes,
    which gives finer layout control in the downstream parser.
    """

    def __init__(self, languages: List[str] = None, gpu: bool = False,
                 min_confidence: float = 0.30):
        global _easyocr_reader
        self.min_confidence = min_confidence
        if _easyocr_reader is None:
            import easyocr
            langs = languages or ["en", "ne"]
            logger.info(f"Loading EasyOCR (lang={langs}, gpu={gpu})")
            _easyocr_reader = easyocr.Reader(
                langs, gpu=gpu,
                # Disable download bar in production
                verbose=False
            )
        self.reader = _easyocr_reader

    def run(self, img: np.ndarray) -> List[OCRResult]:
        """img: BGR or grayscale numpy array."""
        raw = self.reader.readtext(
            img,
            detail=True,
            paragraph=False,
            # Tune these for dense vs. sparse forms:
            width_ths=0.7,     # merge boxes horizontally if closer than 70% of avg width
            ycenter_ths=0.5,   # merge boxes vertically if centers within 50% of height
            add_margin=0.1,    # add 10% margin around each box
        )
        results = []
        for (pts, text, conf) in raw:
            if conf < self.min_confidence or not text.strip():
                continue
            pts = np.array(pts)
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
            results.append(OCRResult(
                text=text.strip(),
                confidence=conf,
                bbox=(x1, y1, x2, y2),
                backend="easyocr"
            ))
        return sorted(results, key=lambda r: (r.bbox[1], r.bbox[0]))


# ════════════════════════════════════════════════════════════════
# Backend 2: Tesseract
# ════════════════════════════════════════════════════════════════

class TesseractBackend:
    """
    Tesseract OCR via pytesseract.

    Good for: printed text on clean scans.
    Weak for: handwriting (use only as a fallback or comparison).

    PSM modes you need to know:
      --psm 6   → Assume a single uniform block of text (default for forms)
      --psm 7   → Single text line (use when passing a field crop)
      --psm 11  → Sparse text — good for forms with scattered labels

    OEM modes:
      --oem 3   → Default (LSTM engine) — best accuracy
      --oem 1   → LSTM only (slightly faster)
    """

    def __init__(self, lang: str = "eng", min_confidence: float = 30.0):
        self.lang = lang
        self.min_confidence = min_confidence

    def run(self, img: np.ndarray,
            psm: int = 6) -> List[OCRResult]:
        import pytesseract
        config = f"--oem 3 --psm {psm}"
        # Use image_to_data for per-word confidence + bbox
        data = pytesseract.image_to_data(
            img, lang=self.lang, config=config,
            output_type=pytesseract.Output.DICT
        )
        results = []
        n = len(data["text"])
        for i in range(n):
            text = data["text"][i].strip()
            conf = float(data["conf"][i])
            if not text or conf < self.min_confidence:
                continue
            x = data["left"][i]
            y = data["top"][i]
            w = data["width"][i]
            h = data["height"][i]
            results.append(OCRResult(
                text=text,
                confidence=conf / 100.0,
                bbox=(x, y, x + w, y + h),
                backend="tesseract"
            ))
        return results

    def run_single_line(self, crop: np.ndarray) -> str:
        """Fastest way to read a single field crop."""
        import pytesseract
        return pytesseract.image_to_string(
            crop, lang=self.lang,
            config="--oem 3 --psm 7"
        ).strip()


# ════════════════════════════════════════════════════════════════
# Backend 3: TrOCR (Microsoft — best for handwriting)
# ════════════════════════════════════════════════════════════════

class TrOCRBackend:
    """
    TrOCR: Transformer-based OCR from Microsoft.

    Architecture:
      Encoder: BEiT (Vision Transformer) — encodes 384×384 image patches
      Decoder: RoBERTa-style autoregressive decoder

    Pretrained weights (HuggingFace):
      microsoft/trocr-base-handwritten   ← start here (190MB)
      microsoft/trocr-large-handwritten  ← better accuracy, 760MB

    How it works:
      1. Crop each text region (from EasyOCR bounding boxes)
      2. Resize crop to 384×384
      3. Feed through ViT encoder → patch embeddings
      4. Decoder generates character sequence token by token
      5. Beam search (num_beams=4) improves output quality

    Fine-tuning tip:
      Fine-tune on IAM words dataset for handwriting OR FUNSD for forms.
      See training/scripts/train_trocr.py for the full fine-tuning script.
    """

    def __init__(self,
                 checkpoint: str = "microsoft/trocr-base-handwritten",
                 device: str = "cpu"):
        global _trocr_processor, _trocr_model
        self.device = device

        if _trocr_processor is None:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            logger.info(f"Loading TrOCR from {checkpoint} on {device}")
            _trocr_processor = TrOCRProcessor.from_pretrained(checkpoint)
            _trocr_model = VisionEncoderDecoderModel.from_pretrained(checkpoint)
            _trocr_model.to(device)
            _trocr_model.eval()

        self.processor = _trocr_processor
        self.model = _trocr_model

    def recognize_crop(self, crop: np.ndarray) -> str:
        """
        Transcribe a single pre-cropped text region.
        crop: BGR or grayscale image of a single word/line.
        """
        import torch
        from PIL import Image

        if crop.ndim == 2:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        else:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(crop_rgb)
        pixel_values = self.processor(
            images=pil_img, return_tensors="pt"
        ).pixel_values.to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                pixel_values,
                num_beams=4,
                max_new_tokens=64,
            )
        text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return text.strip()

    def run(self, img: np.ndarray,
            bboxes: List[Tuple[int,int,int,int]]) -> List[OCRResult]:
        """
        Run TrOCR on a list of bounding boxes from a full-page image.
        Typically called after EasyOCR provides the bounding boxes.
        """
        results = []
        for (x1, y1, x2, y2) in bboxes:
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            text = self.recognize_crop(crop)
            if text:
                # TrOCR doesn't provide per-character confidence
                results.append(OCRResult(
                    text=text,
                    confidence=1.0,   # placeholder
                    bbox=(x1, y1, x2, y2),
                    backend="trocr"
                ))
        return results


# ════════════════════════════════════════════════════════════════
# Unified OCR Engine (selects backend, optionally refines with TrOCR)
# ════════════════════════════════════════════════════════════════

class OCREngine:
    """
    High-level OCR engine.

    Modes:
      "easyocr"  — EasyOCR only  (recommended default)
      "tesseract" — Tesseract only
      "hybrid"   — EasyOCR detection + TrOCR per-crop refinement
                   (best accuracy, slower)
    """

    def __init__(self,
                 backend: str = "easyocr",
                 languages: List[str] = None,
                 gpu: bool = False,
                 min_confidence: float = 0.30,
                 trocr_checkpoint: str = "microsoft/trocr-base-handwritten"):
        self.backend_name   = backend
        self.min_confidence = min_confidence

        # Default to English + Nepali for all backends
        resolved_langs = languages or ["en", "ne"]

        if backend in ("easyocr", "hybrid"):
            self.easyocr = EasyOCRBackend(resolved_langs, gpu, min_confidence)

        if backend == "tesseract":
            # Tesseract language codes: eng + nep (Nepali)
            tess_lang = "+".join(
                {"en": "eng", "ne": "nep"}.get(l, l)
                for l in resolved_langs
            )
            self.tesseract = TesseractBackend(
                lang=tess_lang,
                min_confidence=min_confidence * 100
            )

        if backend == "hybrid":
            import torch
            device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
            self.trocr = TrOCRBackend(trocr_checkpoint, device=device)

    def extract(self, img: np.ndarray) -> List[OCRResult]:
        """
        Run OCR on a preprocessed image.
        Returns OCRResult list sorted top→bottom, left→right.
        """
        if self.backend_name == "easyocr":
            return self.easyocr.run(img)

        if self.backend_name == "tesseract":
            return self.tesseract.run(img)

        if self.backend_name == "hybrid":
            # Step 1: EasyOCR gives us bounding boxes
            easy_results = self.easyocr.run(img)
            if not easy_results:
                return []
            # Step 2: Re-read each crop with TrOCR for better accuracy
            bboxes = [r.bbox for r in easy_results]
            trocr_results = self.trocr.run(img, bboxes)
            # Merge: keep EasyOCR bbox, use TrOCR text
            merged = []
            for easy, trocr in zip(easy_results, trocr_results):
                merged.append(OCRResult(
                    text=trocr.text or easy.text,
                    confidence=easy.confidence,
                    bbox=easy.bbox,
                    backend="hybrid"
                ))
            return merged

        raise ValueError(f"Unknown backend: {self.backend_name}")

    def extract_crop(self, img: np.ndarray,
                     bbox: Tuple[int,int,int,int]) -> str:
        """
        OCR a single pre-defined region crop.
        Used by template-based field extraction.
        """
        x1, y1, x2, y2 = bbox
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return ""

        if self.backend_name == "tesseract":
            return self.tesseract.run_single_line(crop)

        if self.backend_name in ("easyocr", "hybrid"):
            results = self.easyocr.run(crop)
            return " ".join(r.text for r in results)

        return ""
