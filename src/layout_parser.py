"""
Layout parser: groups raw text blocks into form fields by detecting
horizontal lines, label-value pairs, and tabular regions.

Strategy:
  1. Detect printed lines/boxes using contour analysis (form structure).
  2. Cluster text blocks into rows using vertical proximity.
  3. Within each row, heuristically split into label vs. value.
  4. Build a field dictionary {label: value}.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from .ocr_engine import TextBlock


class LayoutParser:
    """
    Parses form layout from image + detected text blocks to produce
    structured key-value field pairs.
    """

    def __init__(self, row_tolerance: int = 20, label_value_gap: int = 30):
        # px vertical tolerance to group blocks into the same row
        self.row_tolerance = row_tolerance
        # min horizontal gap (px) between a label and its value
        self.label_value_gap = label_value_gap

    # ------------------------------------------------------------------
    # Line / box detection (printed form structure)
    # ------------------------------------------------------------------

    def detect_lines(self, img: np.ndarray) -> Dict[str, List]:
        """
        Find horizontal and vertical lines in the form template
        (ruling lines, boxes, separators).
        Returns {'horizontal': [...], 'vertical': [...]} lists of line segments.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

        h, w = binary.shape

        # Horizontal lines
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 10, 1))
        h_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        h_contours, _ = cv2.findContours(h_lines_img, cv2.RETR_EXTERNAL,
                                          cv2.CHAIN_APPROX_SIMPLE)
        h_lines = [cv2.boundingRect(c) for c in h_contours if cv2.boundingRect(c)[2] > w * 0.1]

        # Vertical lines
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 10))
        v_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        v_contours, _ = cv2.findContours(v_lines_img, cv2.RETR_EXTERNAL,
                                          cv2.CHAIN_APPROX_SIMPLE)
        v_lines = [cv2.boundingRect(c) for c in v_contours if cv2.boundingRect(c)[3] > h * 0.05]

        return {"horizontal": h_lines, "vertical": v_lines}

    def detect_form_cells(self, img: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect rectangular cells in table-style forms.
        Returns list of (x, y, w, h) bounding boxes.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

        h, w = binary.shape
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 12, 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 12))

        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        grid = cv2.add(h_lines, v_lines)

        contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        cells = []
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw > 40 and ch > 15:
                cells.append((x, y, cw, ch))
        return sorted(cells, key=lambda c: (c[1], c[0]))

    # ------------------------------------------------------------------
    # Text block clustering into rows
    # ------------------------------------------------------------------

    def cluster_into_rows(self, blocks: List[TextBlock]) -> List[List[TextBlock]]:
        """Group text blocks into rows by vertical proximity."""
        if not blocks:
            return []

        rows: List[List[TextBlock]] = []
        current_row: List[TextBlock] = [blocks[0]]
        current_y = (blocks[0].bbox[1] + blocks[0].bbox[3]) / 2

        for block in blocks[1:]:
            block_y = (block.bbox[1] + block.bbox[3]) / 2
            if abs(block_y - current_y) <= self.row_tolerance:
                current_row.append(block)
            else:
                rows.append(sorted(current_row, key=lambda b: b.bbox[0]))
                current_row = [block]
                current_y = block_y

        if current_row:
            rows.append(sorted(current_row, key=lambda b: b.bbox[0]))

        return rows

    # ------------------------------------------------------------------
    # Label / value heuristics
    # ------------------------------------------------------------------

    LABEL_KEYWORDS = {
        "name", "first", "last", "middle", "date", "dob", "birth",
        "address", "city", "state", "zip", "phone", "mobile", "email",
        "gender", "age", "grade", "course", "department", "roll", "id",
        "signature", "sign", "father", "mother", "guardian", "class",
        "admission", "registration", "number", "college", "school",
        "university", "subject", "marks", "score", "total", "percentage",
    }

    def _is_label(self, text: str) -> bool:
        t = text.lower().rstrip(":").strip()
        # Ends with colon → almost certainly a label
        if text.strip().endswith(":"):
            return True
        # Short phrase matching known keywords
        words = set(t.split())
        if words & self.LABEL_KEYWORDS:
            return True
        # All-caps short text
        if t == t.upper() and len(t.split()) <= 4:
            return True
        return False

    def _row_to_fields(self, row: List[TextBlock]) -> List[Tuple[str, str]]:
        """
        Convert a single row of blocks into (label, value) pairs.
        If a row has alternating label-value structure, split accordingly.
        """
        if not row:
            return []

        pairs = []
        i = 0
        while i < len(row):
            block = row[i]
            if self._is_label(block.text) and i + 1 < len(row):
                next_block = row[i + 1]
                gap = next_block.bbox[0] - block.bbox[2]
                if gap > self.label_value_gap or not self._is_label(next_block.text):
                    label = block.text.rstrip(":").strip()
                    value = next_block.text.strip()
                    pairs.append((label, value))
                    i += 2
                    continue
            # Fallback: treat whole block as a standalone entry
            pairs.append((block.text.rstrip(":").strip(), ""))
            i += 1

        return pairs

    # ------------------------------------------------------------------
    # Main parse entry point
    # ------------------------------------------------------------------

    def parse(self, img: np.ndarray,
              blocks: List[TextBlock]) -> Dict[str, str]:
        """
        Parse image + OCR blocks into a structured field dictionary.
        Returns {field_label: extracted_value}.
        """
        rows = self.cluster_into_rows(blocks)

        fields: Dict[str, str] = {}
        seen_labels: Dict[str, int] = {}  # handle duplicate labels

        for row in rows:
            pairs = self._row_to_fields(row)
            for label, value in pairs:
                if not label:
                    continue
                # Deduplicate: "Name", "Name_2", etc.
                key = label
                if key in fields:
                    seen_labels[key] = seen_labels.get(key, 1) + 1
                    key = f"{label}_{seen_labels[key]}"
                fields[key] = value

        return fields

    def visualize(self, img: np.ndarray, blocks: List[TextBlock],
                  fields: Dict[str, str], out_path: str = "debug_layout.png"):
        """Draw detected bounding boxes and labels on image for debugging."""
        vis = img.copy()
        for block in blocks:
            x1, y1, x2, y2 = block.bbox
            color = (0, 200, 0) if self._is_label(block.text) else (200, 0, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"{block.text[:20]} ({block.confidence:.2f})",
                        (x1, max(y1 - 5, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        cv2.imwrite(out_path, vis)
        print(f"[LayoutParser] Saved visualization → {out_path}")
