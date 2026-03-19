"""
Pydantic v2 request/response schemas for the FastAPI API.
"""

from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
from datetime import datetime


class ExtractionMetadata(BaseModel):
    source_filename:  str
    num_text_blocks:  int
    avg_confidence:   float
    deskew_angle:     float
    ocr_backend:      str
    layout_mode:      str
    processing_time_ms: float
    extracted_at:     datetime


class ValidationResult(BaseModel):
    field:     str
    value:     str
    is_valid:  bool


class ExtractionResponse(BaseModel):
    """Response for a single form extraction."""
    success:    bool
    fields:     Dict[str, str]
    validation: List[ValidationResult]
    metadata:   ExtractionMetadata
    message:    Optional[str] = None


class BatchExtractionResponse(BaseModel):
    """Response for batch form extraction."""
    total_forms:    int
    successful:     int
    failed:         int
    results:        List[ExtractionResponse]
    batch_csv_url:  Optional[str] = None
    batch_json_url: Optional[str] = None


class HealthResponse(BaseModel):
    status:   str
    version:  str
    backends: Dict[str, bool]
