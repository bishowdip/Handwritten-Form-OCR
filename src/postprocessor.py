"""
Post-processing pipeline for extracted form fields.

Supports English and Nepali forms.

Fixes vs. first version:
  • BaseCleaner: replace underscores with spaces (OCR artefact e.g. "B.Sc_Computer")
  • EmailCleaner: now strips ALL internal whitespace before validating
  • PhoneCleaner: Nepal prefix detection (+977 for 98[0-6]x / 97[0-4]x / 96[1-2]x)
  • DateCleaner: handles "15" alone if full date string passed as a value already
"""

from __future__ import annotations

import re
from typing import Dict
from loguru import logger


# ════════════════════════════════════════════════════════════════
# Base cleaner
# ════════════════════════════════════════════════════════════════

class BaseCleaner:
    """Generic cleanup applied to ALL field values."""

    def clean(self, text: str) -> str:
        if not text:
            return ""
        # Collapse multiple whitespace
        text = " ".join(text.split())
        # Replace underscores with space (common OCR artefact)
        text = text.replace("_", " ")
        # Remove leading/trailing punctuation junk
        text = text.strip(".,;:-/\\|")
        return text.strip()


# ════════════════════════════════════════════════════════════════
# Name cleaner
# ════════════════════════════════════════════════════════════════

class NameCleaner(BaseCleaner):
    """
    Cleans person names.
      • Remove non-alphabetic characters (preserves spaces, hyphens, apostrophes)
      • Title-case each token
      • Optional SymSpell spell correction (English only)
    Note: Nepali (Devanagari) names are left as-is — SymSpell does not cover them.
    """

    LATIN_ONLY  = re.compile(r"[^a-zA-Z \-\'\u0900-\u097F]")  # keep Devanagari
    DIGIT_NOISE = re.compile(r"\d")

    def __init__(self, spell_check: bool = True):
        self.spell_check = spell_check
        self._symspell   = None
        if spell_check:
            self._load_symspell()

    def _load_symspell(self):
        try:
            from symspellpy import SymSpell
            import pkg_resources
            ss = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
            dict_path = pkg_resources.resource_filename(
                "symspellpy", "frequency_dictionary_en_82_765.txt"
            )
            ss.load_dictionary(dict_path, term_index=0, count_index=1)
            self._symspell = ss
        except Exception as e:
            logger.warning(f"SymSpell unavailable ({e}) — spell check disabled")

    def _correct_token(self, token: str) -> str:
        if not self._symspell or len(token) < 3:
            return token
        # Skip Devanagari tokens (Nepali names)
        if any("\u0900" <= ch <= "\u097F" for ch in token):
            return token
        # Skip tokens that are already title-cased proper nouns —
        # SymSpell's English dictionary doesn't know "Ramesh" or "Sharma"
        # and would corrupt them into common English words.
        if token[0].isupper() and token[1:].islower():
            return token   # looks like a proper noun → leave it alone
        from symspellpy import Verbosity
        sugg = self._symspell.lookup(token.lower(), Verbosity.CLOSEST,
                                     max_edit_distance=2)
        return sugg[0].term.title() if sugg else token

    def clean(self, text: str) -> str:
        text = super().clean(text)
        text = self.DIGIT_NOISE.sub("", text)        # remove stray digits
        text = self.LATIN_ONLY.sub("", text)         # strip invalid chars
        tokens = text.strip().split()
        if self.spell_check:
            tokens = [self._correct_token(t) for t in tokens]
        return " ".join(t.title() for t in tokens if t)


# ════════════════════════════════════════════════════════════════
# Date cleaner
# ════════════════════════════════════════════════════════════════

class DateCleaner(BaseCleaner):
    """
    Normalises dates to ISO 8601 (YYYY-MM-DD).

    Handles:
      DD/MM/YYYY · DD-MM-YYYY · DD MM YYYY  (most common on South Asian forms)
      15 Aug 1998 · 15th August 1998
      O (letter) / I (letter) confused with 0 / 1
    """

    O_TO_ZERO = str.maketrans("OoIl", "0011")

    MONTH_MAP = {
        "jan": 1, "feb": 2, "mar": 3, "apr": 4,
        "may": 5, "jun": 6, "jul": 7, "aug": 8,
        "sep": 9, "oct": 10, "nov": 11, "dec": 12,
        # Nepali months (romanised)
        "bai": 1, "jes": 2, "asa": 3, "shr": 4,
        "bha": 5, "asw": 6, "kar": 7, "man": 8,
        "pou": 9, "mag": 10, "fal": 11, "cha": 12,
    }

    # Allow multi-char separators: "15 / 08 / 1998", "15-08-1998", "15 08 1998"
    PAT_DMY  = re.compile(r"(\d{1,2})\s*[/\-\.\s]\s*(\d{1,2})\s*[/\-\.\s]\s*(\d{2,4})")
    PAT_TEXT = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{2,4})")

    def clean(self, text: str) -> str:
        text = super().clean(text).translate(self.O_TO_ZERO)

        m = self.PAT_DMY.search(text)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if y < 100:
                y += 2000 if y < 30 else 1900
            if 1 <= d <= 31 and 1 <= mo <= 12:
                return f"{y:04d}-{mo:02d}-{d:02d}"

        m = self.PAT_TEXT.search(text)
        if m:
            d, mon, y = int(m.group(1)), m.group(2).lower()[:3], int(m.group(3))
            if y < 100:
                y += 2000 if y < 30 else 1900
            mo = self.MONTH_MAP.get(mon)
            if mo and 1 <= d <= 31:
                return f"{y:04d}-{mo:02d}-{d:02d}"

        return text  # return cleaned even if not parseable


# ════════════════════════════════════════════════════════════════
# Phone cleaner  (Nepal + India)
# ════════════════════════════════════════════════════════════════

class PhoneCleaner(BaseCleaner):
    """
    Normalises phone numbers to E.164 format (+CC-XXXXXXXXXX).

    Nepal (+977):
      Mobile:   10-digit starting with 98[0-6] (NTC / Ncell) or 97[0-4] / 96[1-2]
      Landline: 7–8 digit with trunk prefix 01 (Kathmandu), 02, etc.

    India (+91):
      Mobile:   10-digit starting with 6–9 (after filtering Nepal prefixes)

    OCR digit confusion fixed first:  O→0, l→1, B→8, S→5, G→9, Z→2
    """

    DIGIT_FIX = str.maketrans("OoIlBbSsGgZ", "00118855992")

    # Nepal 3-digit mobile prefixes (confirmed ranges)
    NEPAL_MOBILE_PREFIXES = {
        "974", "975", "976",          # NTC landline / extended
        "980", "981", "982", "983",   # Ncell + NTC
        "984", "985", "986",          # NTC GSM
        "961", "962",                 # SmartCell
    }

    def _detect_country(self, ten_digits: str) -> str:
        """Return '+977' or '+91' for a clean 10-digit string."""
        prefix3 = ten_digits[:3]
        if prefix3 in self.NEPAL_MOBILE_PREFIXES:
            return "+977"
        return "+91"

    def clean(self, text: str) -> str:
        text = super().clean(text).translate(self.DIGIT_FIX)
        # Keep only digits and leading +
        raw = re.sub(r"[^\d+]", "", text)
        if not raw:
            return text

        # Already has explicit country code — normalise separators only
        if raw.startswith("+"):
            return raw

        # IDD prefix 00977 or 0091
        if raw.startswith("00977") and len(raw) >= 13:
            return f"+977-{raw[5:]}"
        if raw.startswith("0091") and len(raw) >= 14:
            return f"+91-{raw[4:]}"

        # Nepal landline with trunk 0 (e.g. "01-4567890" → 9 or 10 digits total)
        if raw.startswith("0") and len(raw) in (9, 10) and not raw.startswith("09"):
            return f"+977-{raw[1:]}"

        # 10-digit: detect Nepal vs India by prefix
        if re.fullmatch(r"[6-9]\d{9}", raw):
            cc = self._detect_country(raw)
            return f"{cc}-{raw}"

        # India with trunk 0 (11 digits, starts 0)
        if raw.startswith("0") and len(raw) == 11:
            return f"+91-{raw[1:]}"

        return raw  # unknown format — return digits only


# ════════════════════════════════════════════════════════════════
# Email cleaner
# ════════════════════════════════════════════════════════════════

class EmailCleaner(BaseCleaner):
    """
    Cleans email addresses.
      • Remove ALL internal whitespace (EasyOCR often inserts spaces around @)
      • Remove characters invalid in emails
      • Lowercase
    """

    VALID = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")

    def clean(self, text: str) -> str:
        # First pass: BaseCleaner normalises whitespace
        text = super().clean(text).lower()
        # Remove ALL spaces (handles "rameshkumar @email.com")
        text = text.replace(" ", "")
        # Remove characters not valid in email
        text = re.sub(r"[^a-zA-Z0-9@._\-+]", "", text)
        return text


# ════════════════════════════════════════════════════════════════
# Number / percentage cleaner
# ════════════════════════════════════════════════════════════════

class NumberCleaner(BaseCleaner):
    """
    Cleans numeric fields: percentages, scores.
    For roll numbers / course codes like "2024CS0451", only fixes
    digit-confusion characters WITHIN pure-digit segments — letter
    portions of alphanumeric codes are left untouched.
    """

    # Only fix these when surrounded by digits (O/l confusion in numbers)
    DIGIT_SEGMENT = re.compile(r"\d+")
    CHAR_DIGIT_FIX = str.maketrans("OoIl", "0011")   # safe subset (no S,G,B)

    def clean(self, text: str) -> str:
        text = super().clean(text)
        # If text is mostly alphabetic (alphanumeric code like roll/id),
        # only fix O→0 and l→1 within digit-looking runs
        digit_ratio = sum(c.isdigit() for c in text) / max(len(text), 1)
        if digit_ratio < 0.5:
            # Alphanumeric code — only fix obvious digit-look-alikes in
            # runs that are otherwise all digits (e.g. "O" in "302OO1")
            result = []
            for ch in text:
                if ch in "Oo" and text[max(0, text.index(ch)-1)].isdigit():
                    result.append("0")
                elif ch in "Ii" and text[max(0, text.index(ch)-1)].isdigit():
                    result.append("1")
                else:
                    result.append(ch)
            return "".join(result).strip()
        # Mostly numeric string — apply full digit correction
        return text.translate(self.CHAR_DIGIT_FIX).strip()


# ════════════════════════════════════════════════════════════════
# Address cleaner
# ════════════════════════════════════════════════════════════════

class AddressCleaner(BaseCleaner):
    """
    Light-touch address cleaner.
      • Underscores → spaces (BaseCleaner already handles this)
      • Collapse multiple spaces into one
      • Normalize comma spacing: "45,Gandhi" → "45, Gandhi"
    """

    def clean(self, text: str) -> str:
        text = super().clean(text)
        # Collapse any runs of whitespace (e.g., after underscore→space)
        text = re.sub(r"\s+", " ", text).strip()
        # Tidy comma spacing
        text = re.sub(r",\s*", ", ", text)
        return text.strip()


# ════════════════════════════════════════════════════════════════
# Master field-cleaner map (English + Nepali keywords)
# ════════════════════════════════════════════════════════════════

FIELD_CLEANER_MAP: Dict[str, type] = {
    # Names
    "name": NameCleaner, "naam": NameCleaner, "नाम": NameCleaner,
    "first": NameCleaner, "last": NameCleaner, "middle": NameCleaner,
    "father": NameCleaner, "pita": NameCleaner, "बाबुको": NameCleaner,
    "mother": NameCleaner, "mata": NameCleaner, "आमाको": NameCleaner,
    "guardian": NameCleaner, "abhivaavak": NameCleaner, "अभिभावक": NameCleaner,
    # Dates
    "date": DateCleaner, "dob": DateCleaner, "birth": DateCleaner,
    "janma": DateCleaner, "miti": DateCleaner,
    "जन्म": DateCleaner, "मिति": DateCleaner,
    # Phone
    "phone": PhoneCleaner, "mobile": PhoneCleaner, "contact": PhoneCleaner,
    "फोन": PhoneCleaner, "सम्पर्क": PhoneCleaner,
    # Email
    "email": EmailCleaner, "इमेल": EmailCleaner,
    # Numbers
    "roll": NumberCleaner, "id": NumberCleaner,
    "score": NumberCleaner, "marks": NumberCleaner,
    "percentage": NumberCleaner, "total": NumberCleaner,
    "grade": NumberCleaner, "shreni": NumberCleaner, "श्रेणी": NumberCleaner,
    # Address
    "address": AddressCleaner, "thegana": AddressCleaner, "ठेगाना": AddressCleaner,
    "city": AddressCleaner, "state": AddressCleaner, "district": AddressCleaner,
    "jilla": AddressCleaner, "जिल्ला": AddressCleaner,
}


class FormPostProcessor:
    """
    Routes each field through the right cleaner, then validates.

    Usage:
        pp = FormPostProcessor(spell_check=False)
        clean = pp.process({"Name": "Ramosh Kumor", "Phone": "9812345678"})
        # → {"Name": "Ramosh Kumor", "Phone": "+977-9812345678"}
    """

    def __init__(self, spell_check: bool = True):
        self.spell_check    = spell_check
        self._cache: Dict[type, BaseCleaner] = {}

    def _get_cleaner(self, label: str) -> BaseCleaner:
        lbl = label.lower()
        for keyword, cls in FIELD_CLEANER_MAP.items():
            if keyword in lbl or keyword in label:  # also check original for Devanagari
                if cls not in self._cache:
                    if cls is NameCleaner:
                        self._cache[cls] = NameCleaner(self.spell_check)
                    else:
                        self._cache[cls] = cls()
                return self._cache[cls]
        return BaseCleaner()

    def process(self, fields: Dict[str, str]) -> Dict[str, str]:
        cleaned: Dict[str, str] = {}
        for label, value in fields.items():
            cleaner = self._get_cleaner(label)
            try:
                cleaned_val = cleaner.clean(value)
            except Exception as e:
                logger.warning(f"Post-process error on '{label}': {e}")
                cleaned_val = value
            cleaned[label] = cleaned_val
            if cleaned_val != value:
                logger.debug(f"'{label}': '{value}' → '{cleaned_val}'")
        return cleaned

    def validate(self, fields: Dict[str, str]) -> Dict[str, bool]:
        """Return {field: is_valid} for downstream confidence flagging."""
        out: Dict[str, bool] = {}
        for label, value in fields.items():
            lbl = label.lower()
            if "email" in lbl or "इमेल" in label:
                out[label] = bool(re.match(r"[^@]+@[^@]+\.[^@]+", value))
            elif any(k in lbl for k in ("phone", "mobile", "फोन")):
                out[label] = bool(re.search(r"\d{7,}", re.sub(r"\D", "", value)))
            elif any(k in lbl for k in ("date", "dob", "birth", "मिति", "जन्म")):
                out[label] = bool(re.match(r"\d{4}-\d{2}-\d{2}", value))
            else:
                out[label] = len(value.strip()) > 0
        return out
