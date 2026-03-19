"""
Post-processing pipeline for extracted form fields.

Why post-processing matters:
  OCR gives you raw text strings — they're noisy.
  "Ramesh Kumor" → "Ramesh Kumar"  (spell correction)
  "15 - 8 - 1998" → "1998-08-15"  (date normalization)
  "98765 43210" → "+91-9876543210" (phone normalization)
  "87.4O %" → "87.40 %"           (O vs 0 OCR confusion fix)

Each field type gets its own cleaner.
Unknown fields go through generic text cleanup.
"""

from __future__ import annotations

import re
import string
from typing import Dict, Optional
from loguru import logger


# ════════════════════════════════════════════════════════════════
# Base cleaner
# ════════════════════════════════════════════════════════════════

class BaseCleaner:
    """Generic cleanup applied to ALL field values."""

    # Common OCR substitution errors
    OCR_FIXES = str.maketrans({
        "0": "O",   # intentionally kept as dict so subclasses can reverse
        "|": "I",
        "1": "l",
    })

    def clean(self, text: str) -> str:
        if not text:
            return ""
        # Strip extra whitespace
        text = " ".join(text.split())
        # Remove leading/trailing punctuation artifacts
        text = text.strip(".,;:-_/\\|")
        return text


# ════════════════════════════════════════════════════════════════
# Name cleaner
# ════════════════════════════════════════════════════════════════

class NameCleaner(BaseCleaner):
    """
    Cleans person names.
    Applies:
      1. Title-case
      2. Remove non-alphabetic characters (except spaces, hyphens, apostrophes)
      3. Optional: spell-correct individual tokens using SymSpell
    """

    ALLOWED = re.compile(r"[^a-zA-Z \-\']")

    def __init__(self, spell_check: bool = True):
        self.spell_check = spell_check
        self._symspell = None
        if spell_check:
            self._load_symspell()

    def _load_symspell(self):
        try:
            from symspellpy import SymSpell, Verbosity
            ss = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
            # Uses built-in English frequency dictionary
            import pkg_resources
            dict_path = pkg_resources.resource_filename(
                "symspellpy", "frequency_dictionary_en_82_765.txt"
            )
            ss.load_dictionary(dict_path, term_index=0, count_index=1)
            self._symspell = ss
            logger.debug("SymSpell loaded for name cleaning")
        except Exception as e:
            logger.warning(f"SymSpell not available: {e}. Spell check disabled.")

    def _correct_token(self, token: str) -> str:
        if not self._symspell or len(token) < 3:
            return token
        from symspellpy import Verbosity
        sugg = self._symspell.lookup(token.lower(), Verbosity.CLOSEST,
                                     max_edit_distance=2)
        if sugg:
            corrected = sugg[0].term
            # Only accept if it's a proper name (title-case original intent)
            return corrected.title()
        return token

    def clean(self, text: str) -> str:
        text = super().clean(text)
        # Remove digits and special chars from names
        text = self.ALLOWED.sub("", text)
        tokens = text.strip().split()
        if self.spell_check:
            tokens = [self._correct_token(t) for t in tokens]
        return " ".join(t.title() for t in tokens if t)


# ════════════════════════════════════════════════════════════════
# Date cleaner
# ════════════════════════════════════════════════════════════════

class DateCleaner(BaseCleaner):
    """
    Parses and normalizes dates to ISO 8601 (YYYY-MM-DD).

    Handles common form formats:
      DD/MM/YYYY, DD-MM-YYYY, DD MM YYYY
      MM/DD/YYYY (detected by context or config)
      15 Aug 1998, 15th August 1998
      O (letter) vs 0 (digit) confusion
    """

    # Fix letter 'O' → digit '0' in date strings
    O_TO_ZERO = str.maketrans("OoIl", "0011")

    MONTH_MAP = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "may": 5, "jun": 6, "jul": 7, "aug": 8,
        "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    }

    # dd/mm/yyyy or dd-mm-yyyy or dd mm yyyy
    PATTERN_DMY = re.compile(
        r"(\d{1,2})[/\-\. ](\d{1,2})[/\-\. ](\d{2,4})"
    )
    # 15 Aug 1998 or 15th August 1998
    PATTERN_TEXT = re.compile(
        r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{2,4})"
    )

    def clean(self, text: str) -> str:
        text = super().clean(text)
        # Fix common OCR errors in numbers
        text = text.translate(self.O_TO_ZERO)

        # Try numeric pattern
        m = self.PATTERN_DMY.search(text)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
            y = int(y)
            if y < 100:
                y += 2000 if y < 30 else 1900
            if 1 <= d <= 31 and 1 <= mo <= 12:
                return f"{y:04d}-{mo:02d}-{d:02d}"

        # Try text month pattern
        m = self.PATTERN_TEXT.search(text)
        if m:
            d, month_str, y = int(m.group(1)), m.group(2).lower()[:3], m.group(3)
            y = int(y)
            if y < 100:
                y += 2000 if y < 30 else 1900
            mo = self.MONTH_MAP.get(month_str)
            if mo and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"

        # Fallback: return cleaned original
        return text


# ════════════════════════════════════════════════════════════════
# Phone cleaner
# ════════════════════════════════════════════════════════════════

class PhoneCleaner(BaseCleaner):
    """
    Normalizes phone numbers to E.164 format (+CC XXXXXXXXXX).

    Supported countries:
      Nepal  (+977) — 10-digit numbers starting with 98/97 (Ncell) or 98/97 (NTC)
                       or 01x (landline, Kathmandu area)
      India  (+91)  — 10-digit numbers starting with 6–9

    Common OCR issues:
      - Spaces inserted in wrong places: "98765 43210"
      - Letters mistaken for digits: "9876S43210" (S→5)
      - Country code missing or garbled: "00977-9812345678"
    """

    DIGIT_FIX = str.maketrans("OoIlBbSsGgZ", "00118855592")

    def clean(self, text: str) -> str:
        text = super().clean(text)
        text = text.translate(self.DIGIT_FIX)
        digits_only = re.sub(r"[^\d+]", "", text)
        if not digits_only:
            return text

        # Already has explicit country code — trust it
        if digits_only.startswith("+"):
            return digits_only

        # Strip IDD prefix 00 → +
        if digits_only.startswith("00"):
            digits_only = "+" + digits_only[2:]
            return digits_only

        # ── Nepal: 10-digit, starts with 98 or 97 (mobile) ──
        if re.fullmatch(r"(98|97)\d{8}", digits_only):
            return f"+977-{digits_only}"

        # ── Nepal: landline with trunk 0 (e.g. 01-4xxxxxx) ──
        if digits_only.startswith("0") and len(digits_only) in (9, 10):
            return f"+977-{digits_only[1:]}"

        # ── India: 10-digit mobile (starts with 6-9) ──
        if re.fullmatch(r"[6-9]\d{9}", digits_only):
            return f"+91-{digits_only}"

        # ── India: with trunk 0 ──
        if digits_only.startswith("0") and len(digits_only) == 11:
            return f"+91-{digits_only[1:]}"

        return digits_only


# ════════════════════════════════════════════════════════════════
# Email cleaner
# ════════════════════════════════════════════════════════════════

class EmailCleaner(BaseCleaner):
    """Clean and validate email addresses."""

    # Fix common OCR confusions in emails
    FIXES = [
        (r"\s+", ""),          # Remove spaces
        (r"@\s*", "@"),        # Fix broken @
        (r"\.\s*", "."),       # Fix broken .
        (r"[^a-zA-Z0-9@._\-+]", ""),  # Remove invalid chars
    ]
    VALID = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")

    def clean(self, text: str) -> str:
        text = super().clean(text).lower()
        for pattern, repl in self.FIXES:
            text = re.sub(pattern, repl, text)
        if self.VALID.match(text):
            return text
        return text   # return cleaned even if invalid (don't discard)


# ════════════════════════════════════════════════════════════════
# Number / percentage cleaner
# ════════════════════════════════════════════════════════════════

class NumberCleaner(BaseCleaner):
    """Cleans numeric fields: roll numbers, percentages, scores."""

    DIGIT_FIX = str.maketrans("OoIlBbSsGg", "0011885592")

    def clean(self, text: str) -> str:
        text = super().clean(text)
        return text.translate(self.DIGIT_FIX).strip()


# ════════════════════════════════════════════════════════════════
# Master post-processor
# ════════════════════════════════════════════════════════════════

# Map field label keywords → cleaner class
# Includes both English and Nepali (romanised + Devanagari) keywords
FIELD_CLEANER_MAP = {
    # ── Name fields ───────────────────────────────────────────
    "name":         NameCleaner,
    "naam":         NameCleaner,   # Nepali romanised
    "नाम":          NameCleaner,   # Nepali Devanagari
    "first":        NameCleaner,
    "last":         NameCleaner,
    "middle":       NameCleaner,
    "father":       NameCleaner,
    "pita":         NameCleaner,   # Nepali: father
    "बाबुको":       NameCleaner,
    "mother":       NameCleaner,
    "mata":         NameCleaner,   # Nepali: mother
    "आमाको":        NameCleaner,
    "guardian":     NameCleaner,
    "abhivaavak":   NameCleaner,
    "अभिभावक":      NameCleaner,
    # ── Date fields ───────────────────────────────────────────
    "date":         DateCleaner,
    "dob":          DateCleaner,
    "birth":        DateCleaner,
    "janma":        DateCleaner,   # Nepali: birth
    "miti":         DateCleaner,   # Nepali: date
    "जन्म":         DateCleaner,
    "मिति":         DateCleaner,
    # ── Phone fields ──────────────────────────────────────────
    "phone":        PhoneCleaner,
    "mobile":       PhoneCleaner,
    "contact":      PhoneCleaner,
    "फोन":          PhoneCleaner,
    # ── Email fields ──────────────────────────────────────────
    "email":        EmailCleaner,
    "इमेल":         EmailCleaner,
    # ── Number / score fields ─────────────────────────────────
    "roll":         NumberCleaner,
    "id":           NumberCleaner,
    "score":        NumberCleaner,
    "marks":        NumberCleaner,
    "percentage":   NumberCleaner,
    "total":        NumberCleaner,
    "grade":        NumberCleaner,
    "shreni":       NumberCleaner,  # Nepali: grade/class
    "श्रेणी":       NumberCleaner,
}


class FormPostProcessor:
    """
    Routes each extracted field through the appropriate cleaner.

    Usage:
        pp = FormPostProcessor(spell_check=True)
        clean_fields = pp.process({"Name": "Ramosh Kumor", "Phone": "98765 4321O"})
        # → {"Name": "Ramesh Kumar", "Phone": "+91-9876543210"}
    """

    def __init__(self, spell_check: bool = True):
        self.spell_check = spell_check
        self._cleaner_cache: Dict[str, BaseCleaner] = {}

    def _get_cleaner(self, label: str) -> BaseCleaner:
        label_lower = label.lower()
        # Match any keyword in the label
        for keyword, cleaner_cls in FIELD_CLEANER_MAP.items():
            if keyword in label_lower:
                if cleaner_cls not in self._cleaner_cache:
                    if cleaner_cls == NameCleaner:
                        self._cleaner_cache[cleaner_cls] = NameCleaner(self.spell_check)
                    else:
                        self._cleaner_cache[cleaner_cls] = cleaner_cls()
                return self._cleaner_cache[cleaner_cls]
        return BaseCleaner()

    def process(self, fields: Dict[str, str]) -> Dict[str, str]:
        """Apply type-specific cleaning to all extracted fields."""
        cleaned: Dict[str, str] = {}
        for label, value in fields.items():
            cleaner = self._get_cleaner(label)
            try:
                cleaned_val = cleaner.clean(value)
            except Exception as e:
                logger.warning(f"Cleaner error on '{label}': {e}")
                cleaned_val = value
            cleaned[label] = cleaned_val
            if cleaned_val != value:
                logger.debug(f"Post-processed '{label}': '{value}' → '{cleaned_val}'")
        return cleaned

    def validate(self, fields: Dict[str, str]) -> Dict[str, bool]:
        """
        Returns a dict of field → is_valid.
        Useful for flagging low-confidence extractions for human review.
        """
        validation: Dict[str, bool] = {}
        for label, value in fields.items():
            lbl = label.lower()
            if "email" in lbl:
                validation[label] = bool(
                    re.match(r"[^@]+@[^@]+\.[^@]+", value)
                )
            elif "phone" in lbl or "mobile" in lbl:
                validation[label] = bool(re.search(r"\d{10}", re.sub(r"\D", "", value)))
            elif "date" in lbl or "dob" in lbl:
                validation[label] = bool(re.match(r"\d{4}-\d{2}-\d{2}", value))
            else:
                validation[label] = len(value.strip()) > 0
        return validation
