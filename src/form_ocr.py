"""
FormOCR: high-level pipeline that wires together preprocessing,
OCR, layout parsing, and export into a single easy-to-use class.
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any

from .preprocessor import FormPreprocessor
from .ocr_engine import OCREngine, TextBlock
from .layout_parser import LayoutParser
from .exporter import FormExporter
from .postprocessor import FormPostProcessor


class FormOCR:
    """
    End-to-end handwritten form OCR pipeline (English + Nepali).

    Usage:
        ocr = FormOCR()
        result = ocr.process("form.jpg", output_dir="output/")
        print(result["fields"])
    """

    def __init__(self,
                 languages: List[str] = None,
                 gpu: bool = False,
                 min_confidence: float = 0.3,
                 spell_check: bool = True):
        # Default: English + Nepali
        self.preprocessor  = FormPreprocessor()
        self.engine        = OCREngine(
            languages=languages or ["en", "ne"],
            gpu=gpu,
            min_confidence=min_confidence,
        )
        self.layout        = LayoutParser()
        self.exporter      = FormExporter()
        self.postprocessor = FormPostProcessor(spell_check=spell_check)

    def process(self,
                image_path: str,
                output_dir: str = "output",
                export_json: bool = True,
                export_csv: bool = True,
                debug: bool = False) -> Dict[str, Any]:
        """
        Process a single form image end-to-end.

        Returns a result dict with keys:
            - fields: Dict[str, str]  — extracted field-value pairs
            - blocks: List[TextBlock] — raw OCR detections
            - json_path: str | None
            - csv_path: str | None
        """
        print(f"\n[FormOCR] Processing: {image_path}")

        # 1. Preprocess
        img = self.preprocessor.process(image_path, debug=debug)

        # 2. OCR
        blocks = self.engine.extract(img)
        print(f"[FormOCR] Detected {len(blocks)} text blocks.")

        # 3. Layout parsing
        raw_fields = self.layout.parse(img, blocks)
        print(f"[FormOCR] Extracted {len(raw_fields)} fields.")

        if debug:
            self.layout.visualize(img, blocks, raw_fields,
                                  out_path=os.path.join(output_dir, "debug_layout.png"))

        # 4. Post-process (clean, normalise, validate)
        fields     = self.postprocessor.process(raw_fields)
        validation = self.postprocessor.validate(fields)
        invalid    = [k for k, v in validation.items() if not v]
        if invalid:
            print(f"[FormOCR] ⚠ Low-confidence fields: {invalid}")

        # 6. Build metadata
        avg_conf = (sum(b.confidence for b in blocks) / len(blocks)
                    if blocks else 0.0)
        metadata = {
            "source": image_path,
            "num_blocks": len(blocks),
            "avg_confidence": round(avg_conf, 3),
            "languages": self.engine.languages,
        }

        # 7. Export
        stem = Path(image_path).stem
        os.makedirs(output_dir, exist_ok=True)

        json_path = None
        csv_path = None

        if export_json:
            json_path = os.path.join(output_dir, f"{stem}.json")
            self.exporter.to_json(fields, json_path, metadata=metadata)

        if export_csv:
            csv_path = os.path.join(output_dir, f"{stem}.csv")
            self.exporter.to_csv(fields, csv_path)

        return {
            "fields": fields,
            "blocks": blocks,
            "metadata": metadata,
            "json_path": json_path,
            "csv_path": csv_path,
        }

    def process_batch(self,
                      image_paths: List[str],
                      output_dir: str = "output",
                      debug: bool = False) -> Dict[str, Any]:
        """
        Process multiple form images and save a combined batch export.
        """
        records = []
        all_results = []

        for path in image_paths:
            try:
                result = self.process(path, output_dir=output_dir,
                                      export_json=True, export_csv=True,
                                      debug=debug)
                record = {"_source": path}
                record.update(result["fields"])
                records.append(record)
                all_results.append(result)
            except Exception as e:
                print(f"[FormOCR] ERROR on {path}: {e}")

        batch_csv = os.path.join(output_dir, "batch_results.csv")
        batch_json = os.path.join(output_dir, "batch_results.json")
        self.exporter.batch_to_csv(records, batch_csv)
        self.exporter.batch_to_json(records, batch_json)

        return {
            "results": all_results,
            "batch_csv": batch_csv,
            "batch_json": batch_json,
            "total": len(records),
        }
