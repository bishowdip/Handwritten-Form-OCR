"""Unit tests for the post-processor."""

import pytest
from app.core.postprocessor import (
    DateCleaner, PhoneCleaner, EmailCleaner,
    NumberCleaner, FormPostProcessor
)


class TestDateCleaner:
    def setup_method(self):
        self.c = DateCleaner()

    def test_dd_mm_yyyy(self):
        assert self.c.clean("15/08/1998") == "1998-08-15"

    def test_dd_mm_yyyy_dash(self):
        assert self.c.clean("15-08-1998") == "1998-08-15"

    def test_text_month(self):
        assert self.c.clean("15 Aug 1998") == "1998-08-15"

    def test_ordinal_text_month(self):
        assert self.c.clean("15th August 1998") == "1998-08-15"

    def test_o_vs_zero_fix(self):
        # OCR often confuses O with 0
        assert self.c.clean("15/O8/1998") == "1998-08-15"

    def test_spaces_in_date(self):
        assert self.c.clean("15 / 08 / 1998") == "1998-08-15"


class TestPhoneCleaner:
    def setup_method(self):
        self.c = PhoneCleaner()

    def test_10_digit(self):
        assert self.c.clean("9876543210") == "+91-9876543210"

    def test_spaces_in_number(self):
        assert self.c.clean("98765 43210") == "+91-9876543210"

    def test_ocr_letter_confusion(self):
        # O→0, l→1
        assert self.c.clean("987654321O") == "+91-9876543210"

    def test_india_trunk_prefix(self):
        assert self.c.clean("09876543210") == "+91-9876543210"

    # ── Nepal numbers ──────────────────────────────────────────
    def test_nepal_ncell_mobile(self):
        # Ncell Nepal: starts with 98
        assert self.c.clean("9812345678") == "+977-9812345678"

    def test_nepal_ntc_mobile(self):
        # NTC Nepal: starts with 97
        assert self.c.clean("9741234567") == "+977-9741234567"

    def test_nepal_with_spaces(self):
        assert self.c.clean("981 234 5678") == "+977-9812345678"

    def test_nepal_landline_trunk(self):
        # Kathmandu landline: 01-xxxxxxx → strip trunk 0
        assert self.c.clean("014567890") == "+977-14567890"


class TestEmailCleaner:
    def setup_method(self):
        self.c = EmailCleaner()

    def test_valid_email(self):
        result = self.c.clean("ramesh.kumar@email.com")
        assert "@" in result

    def test_spaces_removed(self):
        result = self.c.clean("ramesh . kumar @ email . com")
        assert " " not in result

    def test_lowercase(self):
        result = self.c.clean("RAMESH@EMAIL.COM")
        assert result == result.lower()


class TestNumberCleaner:
    def setup_method(self):
        self.c = NumberCleaner()

    def test_O_to_zero(self):
        assert "0" in self.c.clean("87.4O")

    def test_strips_whitespace(self):
        assert self.c.clean("  87.40  ").strip() == "87.40"


class TestFormPostProcessor:
    def setup_method(self):
        self.pp = FormPostProcessor(spell_check=False)  # disable for speed in tests

    def test_routes_date_correctly(self):
        result = self.pp.process({"Date of Birth": "15/08/1998"})
        assert result["Date of Birth"] == "1998-08-15"

    def test_routes_phone_correctly(self):
        result = self.pp.process({"Phone": "9876543210"})
        assert result["Phone"] == "+91-9876543210"

    def test_validation_valid_email(self):
        fields = {"Email": "test@example.com"}
        clean  = self.pp.process(fields)
        valid  = self.pp.validate(clean)
        assert valid["Email"] is True

    def test_validation_invalid_email(self):
        fields = {"Email": "not-an-email"}
        clean  = self.pp.process(fields)
        valid  = self.pp.validate(clean)
        assert valid["Email"] is False

    def test_all_fields_processed(self):
        fields = {"Name": "John", "Phone": "9876543210", "Date": "01/01/2000"}
        result = self.pp.process(fields)
        assert set(result.keys()) == set(fields.keys())
