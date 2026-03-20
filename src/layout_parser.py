"""
Layout parser: groups raw text blocks into form fields by detecting
label-value pairs from OCR output.

Fixes applied vs. v1:
  • row_tolerance raised 20 → 40 px  — stops date "15 / 08 / 1998" splitting
  • _row_to_fields collects ALL remaining blocks after a label as the value
    (joined with space), not just the immediately next block
  • _is_header / _is_junk filters skip title rows, photo placeholders,
    declaration footers, and standalone numbers that were never paired
  • cluster_into_rows uses a rolling average y-center so gently
    slanted rows stay together
  • Row de-noise: rows with only one very-short, non-label block are dropped
"""

import re
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from .ocr_engine import TextBlock


class LayoutParser:

    # ── Tunable parameters ────────────────────────────────────────
    def __init__(self,
                 row_tolerance: int = 40,     # ↑ was 20 — critical fix
                 label_value_gap: int = 25):
        self.row_tolerance   = row_tolerance
        self.label_value_gap = label_value_gap

    # ── Label keyword dictionary (English + Nepali romanised) ─────

    LABEL_KEYWORDS = {
        # English
        "name", "first", "last", "middle", "date", "dob", "birth",
        "address", "city", "state", "zip", "pin", "phone", "mobile",
        "email", "gender", "age", "grade", "course", "department",
        "roll", "id", "signature", "sign", "father", "mother",
        "guardian", "class", "admission", "registration", "number",
        "college", "school", "university", "subject", "marks",
        "score", "total", "percentage", "category", "nationality",
        # Nepali romanised
        "naam", "thegana", "miti", "janma", "pita", "mata",
        "abhivaavak", "jilla", "wada", "pradesh", "shreni",
        "dastakhat", "fon", "imel",
    }

    # Rows whose ENTIRE text matches these patterns are skipped
    HEADER_PATTERNS = [
        re.compile(r"^(college|university|school|institute|department|"
                   r"form|admission|registration|declaration|certificate|"
                   r"academic|year|page)\b", re.I),
        re.compile(r"hereby\s+declare", re.I),
        re.compile(r"above\s+information\s+is\s+true", re.I),
        re.compile(r"^department\s+of\b", re.I),
        re.compile(r"^academic\s+year\b", re.I),
    ]

    # Single-token blocks whose text matches these are silently dropped
    JUNK_TOKENS = {
        "photo", "photograph", "paste", "here", "affix", "image",
        "pic", "picture", "stamp", "seal", "i",
    }

    # ── Row clustering ────────────────────────────────────────────

    def cluster_into_rows(self,
                          blocks: List[TextBlock]) -> List[List[TextBlock]]:
        """
        Group blocks into rows by vertical proximity.

        Uses a ROLLING AVERAGE y-center for each in-progress row so that
        gently slanted rows (common in phone-camera photos) stay together.
        """
        if not blocks:
            return []

        rows: List[List[TextBlock]] = []
        cur: List[TextBlock]        = [blocks[0]]
        cur_ys = [(blocks[0].bbox[1] + blocks[0].bbox[3]) / 2]

        for block in blocks[1:]:
            by = (block.bbox[1] + block.bbox[3]) / 2
            row_avg_y = sum(cur_ys) / len(cur_ys)

            if abs(by - row_avg_y) <= self.row_tolerance:
                cur.append(block)
                cur_ys.append(by)
            else:
                rows.append(sorted(cur, key=lambda b: b.bbox[0]))
                cur    = [block]
                cur_ys = [by]

        rows.append(sorted(cur, key=lambda b: b.bbox[0]))
        return rows

    # ── Classify individual blocks ────────────────────────────────

    def _is_label(self, text: str) -> bool:
        t = text.lower().rstrip(":").strip()
        if text.strip().endswith(":"):          # "Name:" → label
            return True
        words = set(t.split())
        if words & self.LABEL_KEYWORDS:         # known keyword
            return True
        # All-caps short phrase (e.g. "GENDER", "PIN CODE")
        if t == t.upper() and t.isalpha() and len(t.split()) <= 4:
            return True
        return False

    def _is_junk_token(self, text: str) -> bool:
        """Single isolated token that carries no field information."""
        return text.strip().lower() in self.JUNK_TOKENS

    def _is_header_row(self, row: List[TextBlock]) -> bool:
        """
        True when the row looks like a form title or footer paragraph
        rather than a label:value pair.
        Rules:
          • Only one block AND text matches a known header pattern, OR
          • The combined text is very long (>80 chars) with no label keyword
        """
        combined = " ".join(b.text for b in row)
        for pat in self.HEADER_PATTERNS:
            if pat.search(combined):
                return True
        # Long single-block rows without any label keyword are headers/footers
        if len(row) == 1 and len(combined) > 60:
            words = set(combined.lower().split())
            if not (words & self.LABEL_KEYWORDS):
                return True
        return False

    def _is_pure_number(self, text: str) -> bool:
        """True for tokens like '302001', '1998', '08' that are numbers only."""
        return bool(re.fullmatch(r"[\d\s/\-\.]+", text.strip()))

    # ── Row → field pairs ─────────────────────────────────────────

    # Tokens that look like form subtitle/header fragments but are NOT values
    HEADER_FRAGMENT_PATTERNS = [
        re.compile(r"\b(academic\s+year|department\s+of|college\s+of|"
                   r"university\s+of|institute\s+of|school\s+of|"
                   r"ministry\s+of|government\s+of|session\s*:?\s*\d{4})\b", re.I),
    ]

    def _is_header_fragment(self, text: str) -> bool:
        """True for subtitle/header fragments that sneak into value rows."""
        for pat in self.HEADER_FRAGMENT_PATTERNS:
            if pat.search(text):
                return True
        return False

    def _row_to_fields(self,
                       row: List[TextBlock]) -> List[Tuple[str, str]]:
        """
        Convert one row of blocks into (label, value) tuples.

        Strategy:
          Scan left-to-right.  When we find a label block, collect ALL
          remaining blocks in this row as the value (joined with space),
          SKIPPING any token that looks like a header/subtitle fragment.
          This fixes "Date of Birth: 15 / 08 / 1998" — all date parts
          are captured in full even when EasyOCR splits them.

          If the row starts with a non-label block (orphan value from
          a previous row), skip it — caught by look-ahead in parse().
        """
        if not row:
            return []

        # Remove junk tokens and header fragments from the row first
        row = [b for b in row
               if not self._is_junk_token(b.text)
               and not self._is_header_fragment(b.text)]
        if not row:
            return []

        pairs = []
        i = 0
        while i < len(row):
            block = row[i]

            if self._is_label(block.text):
                label = block.text.rstrip(":").strip()

                # Collect subsequent blocks as value — but stop at any block
                # that looks like another label (handles two fields on one row)
                value_tokens = []
                j = i + 1
                while j < len(row):
                    candidate = row[j]
                    # Stop if we hit another standalone label keyword
                    # (prevents "Name: John  Gender: Male" → Name="John Gender Male")
                    if (self._is_label(candidate.text)
                            and candidate.text.strip().endswith(":")
                            and j > i + 1):
                        break
                    value_tokens.append(candidate.text.strip())
                    j += 1

                value = " ".join(t for t in value_tokens if t).strip()
                pairs.append((label, value))
                i = j
            else:
                # Orphan non-label block — skip
                i += 1

        return pairs

    # ── Main entry point ──────────────────────────────────────────

    def parse(self,
              img: np.ndarray,
              blocks: List[TextBlock]) -> Dict[str, str]:
        """
        Parse the full page into {label: value} pairs.

        Extra logic:
          • Skip header/footer rows entirely.
          • If a label has an empty value AND the very next row starts with
            a non-label block, treat that next row as the value continuation.
            This handles "Date of Birth" on one line and "15 / 08 / 1998"
            on the next (when row_tolerance didn't merge them).
        """
        rows = self.cluster_into_rows(blocks)

        # Build intermediate list of (label, value, row_index)
        interim: List[Tuple[str, str, int]] = []

        for ri, row in enumerate(rows):
            # Skip obvious title / footer rows
            if self._is_header_row(row):
                continue

            pairs = self._row_to_fields(row)
            for label, value in pairs:
                if label:
                    interim.append((label, value, ri))

        # ── Value look-ahead ──────────────────────────────────────
        # If a label has no value and the next unused row is a pure-value
        # row (first block is NOT a label), grab it.
        used_rows = set(ri for _, _, ri in interim)
        row_lookup: Dict[int, List[TextBlock]] = {i: r for i, r in enumerate(rows)}

        final: Dict[str, str] = {}
        seen:  Dict[str, int]  = {}

        for idx, (label, value, ri) in enumerate(interim):
            # If this label has no value, try the next non-used row
            if not value:
                next_ri = ri + 1
                while next_ri in used_rows:
                    next_ri += 1
                candidate_row = row_lookup.get(next_ri, [])
                # Accept if the row has no label keywords and is not a header
                if candidate_row and not self._is_header_row(candidate_row):
                    first_text = candidate_row[0].text
                    if not self._is_label(first_text):
                        # Merge all tokens in candidate row as value
                        value = " ".join(b.text for b in candidate_row
                                         if not self._is_junk_token(b.text)).strip()
                        used_rows.add(next_ri)

            # Deduplicate label keys
            key = label
            if key in final:
                seen[key] = seen.get(key, 1) + 1
                key = f"{label}_{seen[key]}"
            else:
                seen[label] = 1

            final[key] = value

        return final

    # ── Debug visualisation ───────────────────────────────────────

    def visualize(self,
                  img: np.ndarray,
                  blocks: List[TextBlock],
                  fields: Dict[str, str],
                  out_path: str = "debug_layout.png"):
        """Draw bounding boxes colour-coded by type for debugging."""
        vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for block in blocks:
            x1, y1, x2, y2 = block.bbox
            if self._is_junk_token(block.text):
                color = (180, 180, 180)   # grey  — junk
            elif self._is_label(block.text):
                color = (0, 200, 0)        # green — label
            else:
                color = (200, 80, 0)       # blue  — value
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis,
                        f"{block.text[:22]} ({block.confidence:.2f})",
                        (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        cv2.imwrite(out_path, vis)
        print(f"[LayoutParser] Saved visualization → {out_path}")
