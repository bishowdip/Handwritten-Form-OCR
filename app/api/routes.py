"""
FastAPI routes for the Form OCR API.

Endpoints:
  GET  /health              — health check + backend status
  POST /extract             — extract fields from a single form image
  POST /extract/batch       — process multiple forms, returns batch CSV/JSON
  GET  /download/{filename} — download exported batch files

Authentication:
  Production: add OAuth2 / API-key middleware here.
  For now: open (no auth) — suitable for internal / demo use.
"""

import io
import time
import tempfile
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2
from fastapi import APIRouter, File, Form, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse
from loguru import logger

from ..schemas.schemas import (
    ExtractionResponse, ExtractionMetadata,
    ValidationResult, BatchExtractionResponse,
    HealthResponse,
)
from ..core.pipeline import FormOCRPipeline

router = APIRouter()

# Module-level pipeline (loaded once on startup, reused for all requests)
_pipeline: Optional[FormOCRPipeline] = None
EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)


def get_pipeline() -> FormOCRPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = FormOCRPipeline()
    return _pipeline


# ──────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
def health():
    """Returns API health and available OCR backends."""
    backends = {}
    try:
        import easyocr; backends["easyocr"] = True
    except ImportError:
        backends["easyocr"] = False
    try:
        import pytesseract; pytesseract.get_tesseract_version()
        backends["tesseract"] = True
    except Exception:
        backends["tesseract"] = False
    try:
        from transformers import TrOCRProcessor
        backends["trocr"] = True
    except ImportError:
        backends["trocr"] = False

    return HealthResponse(
        status="ok",
        version="1.0.0",
        backends=backends
    )


# ──────────────────────────────────────────────────────────────
# Single form extraction
# ──────────────────────────────────────────────────────────────

@router.post("/extract", response_model=ExtractionResponse)
async def extract_form(
    file: UploadFile = File(..., description="Form image (JPG/PNG/BMP)"),
    ocr_backend: str = Form("easyocr",
                            description="easyocr | tesseract | hybrid"),
    layout_mode: str = Form("heuristic",
                            description="heuristic | layoutlm | template"),
    template_path: Optional[str] = Form(None,
                            description="Path to YAML template (layout_mode=template)"),
    spell_check: bool = Form(True,
                            description="Enable spell correction on names"),
    debug: bool = Form(False,
                       description="Save debug images to exports/"),
):
    """
    Extract structured fields from a handwritten form image.

    Returns JSON with field-value pairs, validation status, and metadata.

    Example curl:
        curl -X POST http://localhost:8000/extract \\
          -F "file=@form.jpg" \\
          -F "ocr_backend=easyocr" \\
          -F "layout_mode=heuristic"
    """
    # Validate file extension
    allowed = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    # Read image bytes → numpy array
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image too large (max 10 MB)")

    arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image — corrupted file?")

    # Run pipeline
    t0 = time.perf_counter()
    pipeline = get_pipeline()

    debug_dir = str(EXPORT_DIR / "debug") if debug else None

    try:
        result = pipeline.run(
            img,
            ocr_backend=ocr_backend,
            layout_mode=layout_mode,
            template_path=template_path,
            spell_check=spell_check,
            debug_dir=debug_dir,
        )
    except Exception as e:
        logger.exception(f"Pipeline error on {file.filename}: {e}")
        raise HTTPException(500, f"OCR pipeline failed: {str(e)}")

    elapsed_ms = (time.perf_counter() - t0) * 1000

    # Build response
    validation = [
        ValidationResult(field=k, value=v, is_valid=result["validation"].get(k, True))
        for k, v in result["fields"].items()
    ]

    from datetime import datetime
    metadata = ExtractionMetadata(
        source_filename=file.filename,
        num_text_blocks=result["num_blocks"],
        avg_confidence=result["avg_confidence"],
        deskew_angle=result["deskew_angle"],
        ocr_backend=ocr_backend,
        layout_mode=layout_mode,
        processing_time_ms=round(elapsed_ms, 1),
        extracted_at=datetime.utcnow(),
    )

    return ExtractionResponse(
        success=True,
        fields=result["fields"],
        validation=validation,
        metadata=metadata,
    )


# ──────────────────────────────────────────────────────────────
# Batch extraction
# ──────────────────────────────────────────────────────────────

@router.post("/extract/batch", response_model=BatchExtractionResponse)
async def extract_batch(
    files: List[UploadFile] = File(...),
    ocr_backend: str = Form("easyocr"),
    layout_mode: str = Form("heuristic"),
    spell_check: bool = Form(True),
):
    """
    Process multiple form images in one request.
    Returns per-form results plus combined CSV/JSON download links.
    """
    if len(files) > 50:
        raise HTTPException(400, "Max 50 files per batch request")

    pipeline = get_pipeline()
    results   = []
    records   = []
    ok, fail  = 0, 0

    for file in files:
        contents = await file.read()
        arr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            fail += 1
            continue

        try:
            result = pipeline.run(img, ocr_backend=ocr_backend,
                                  layout_mode=layout_mode,
                                  spell_check=spell_check)
            from datetime import datetime
            validation = [
                ValidationResult(field=k, value=v,
                                 is_valid=result["validation"].get(k, True))
                for k, v in result["fields"].items()
            ]
            resp = ExtractionResponse(
                success=True,
                fields=result["fields"],
                validation=validation,
                metadata=ExtractionMetadata(
                    source_filename=file.filename,
                    num_text_blocks=result["num_blocks"],
                    avg_confidence=result["avg_confidence"],
                    deskew_angle=result["deskew_angle"],
                    ocr_backend=ocr_backend,
                    layout_mode=layout_mode,
                    processing_time_ms=0,
                    extracted_at=datetime.utcnow(),
                )
            )
            results.append(resp)
            record = {"_source": file.filename}
            record.update(result["fields"])
            records.append(record)
            ok += 1
        except Exception as e:
            logger.error(f"Batch error on {file.filename}: {e}")
            fail += 1

    # Save batch exports
    import pandas as pd
    batch_id = int(time.time())
    csv_path  = EXPORT_DIR / f"batch_{batch_id}.csv"
    json_path = EXPORT_DIR / f"batch_{batch_id}.json"

    if records:
        df = pd.DataFrame(records)
        df.to_csv(csv_path, index=False)
        df.to_json(json_path, orient="records", indent=2)

    return BatchExtractionResponse(
        total_forms=ok + fail,
        successful=ok,
        failed=fail,
        results=results,
        batch_csv_url=f"/download/{csv_path.name}" if records else None,
        batch_json_url=f"/download/{json_path.name}" if records else None,
    )


# ──────────────────────────────────────────────────────────────
# File download
# ──────────────────────────────────────────────────────────────

@router.get("/download/{filename}")
def download_file(filename: str):
    """Download a previously generated batch export file."""
    file_path = EXPORT_DIR / filename
    if not file_path.exists():
        raise HTTPException(404, "File not found")
    return FileResponse(str(file_path), filename=filename)
