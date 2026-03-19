"""
FormOCRPipeline: the central orchestrator.
Wires Preprocessor → OCREngine → LayoutDetector → PostProcessor.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional
from loguru import logger

from .preprocessor import FormPreprocessor
from .ocr_engine import OCREngine
from .layout_detector import (
    HeuristicLayoutDetector,
    TemplateLayoutDetector,
    LayoutLMDetector,
    FormField,
)
from .postprocessor import FormPostProcessor


class FormOCRPipeline:
    """
    Usage:
        pipeline = FormOCRPipeline()
        result = pipeline.run(img_array, ocr_backend="easyocr", layout_mode="heuristic")
        print(result["fields"])
    """

    def __init__(self):
        self.preprocessor = FormPreprocessor()

    def run(self,
            img: np.ndarray,
            ocr_backend:   str = "easyocr",
            layout_mode:   str = "heuristic",
            template_path: Optional[str] = None,
            spell_check:   bool = True,
            debug_dir:     Optional[str] = None) -> Dict[str, Any]:
        """
        Full pipeline execution.

        Returns dict:
            fields          — {label: cleaned_value}
            validation      — {label: bool}
            num_blocks      — int
            avg_confidence  — float
            deskew_angle    — float
        """
        # ── 1. Preprocess ──────────────────────────────────────
        prep = self.preprocessor.process(img, debug_dir=debug_dir)

        # ── 2. OCR ─────────────────────────────────────────────
        engine = OCREngine(
            backend=ocr_backend,
            gpu=False,
            min_confidence=0.30,
        )
        # Use enhanced grayscale for OCR (better contrast)
        ocr_results = engine.extract(prep.enhanced)

        num_blocks     = len(ocr_results)
        avg_confidence = (sum(r.confidence for r in ocr_results) / num_blocks
                          if num_blocks else 0.0)

        logger.info(f"OCR: {num_blocks} blocks, avg_conf={avg_confidence:.3f}")

        # ── 3. Layout detection ────────────────────────────────
        if layout_mode == "template":
            if not template_path:
                raise ValueError("template_path required for layout_mode='template'")
            detector = TemplateLayoutDetector(template_path)
            fields_objs: List[FormField] = detector.detect(
                prep.enhanced,
                ocr_fn=lambda crop: engine.extract_crop(crop, (0, 0, *crop.shape[1::-1]))
            )

        elif layout_mode == "layoutlm":
            detector = LayoutLMDetector()
            fields_objs = detector.detect(prep.enhanced, ocr_results)

        else:  # heuristic (default)
            detector = HeuristicLayoutDetector()
            fields_objs = detector.detect(ocr_results)

        # Convert to plain dict
        raw_fields: Dict[str, str] = {
            f.label: f.value for f in fields_objs
        }

        # ── 4. Post-process ────────────────────────────────────
        pp = FormPostProcessor(spell_check=spell_check)
        clean_fields = pp.process(raw_fields)
        validation   = pp.validate(clean_fields)

        return {
            "fields":         clean_fields,
            "validation":     validation,
            "num_blocks":     num_blocks,
            "avg_confidence": round(avg_confidence, 4),
            "deskew_angle":   round(prep.deskew_angle, 2),
        }
