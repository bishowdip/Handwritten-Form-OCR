"""
OCR engine wrapping EasyOCR with confidence filtering and
bounding-box aware text extraction.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import easyocr


@dataclass
class TextBlock:
    """A single detected text region with its position and confidence."""
    text: str
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2)
    confidence: float
    row: int = -1    # assigned by layout parser
    col: int = -1


class OCREngine:
    """
    Wraps EasyOCR for handwriting recognition.
    Supports English + Nepali (Devanagari) by default.
    """

    def __init__(self, languages: List[str] = None, gpu: bool = False,
                 min_confidence: float = 0.3):
        self.languages = languages or ["en", "ne"]
        self.min_confidence = min_confidence
        print(f"[OCREngine] Loading EasyOCR (languages={self.languages}, gpu={gpu})...")
        self.reader = easyocr.Reader(self.languages, gpu=gpu)
        print("[OCREngine] Ready.")

    def _normalize_bbox(self, raw_bbox) -> Tuple[int, int, int, int]:
        """Convert EasyOCR polygon bbox to (x1, y1, x2, y2) rectangle."""
        pts = np.array(raw_bbox)
        x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
        return (x1, y1, x2, y2)

    def extract(self, img: np.ndarray, detail: bool = True) -> List[TextBlock]:
        """
        Run OCR on a preprocessed BGR image.
        Returns a list of TextBlock objects sorted top-to-bottom, left-to-right.
        """
        results = self.reader.readtext(img, detail=True,
                                       paragraph=False,
                                       width_ths=0.7,
                                       ycenter_ths=0.5)
        blocks: List[TextBlock] = []
        for (raw_bbox, text, conf) in results:
            if conf < self.min_confidence:
                continue
            text = text.strip()
            if not text:
                continue
            bbox = self._normalize_bbox(raw_bbox)
            blocks.append(TextBlock(text=text, bbox=bbox, confidence=conf))

        # Sort: top-to-bottom first, then left-to-right within same row
        blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
        return blocks
