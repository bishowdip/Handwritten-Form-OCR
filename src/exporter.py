"""
Export extracted form data to JSON and CSV formats.
Also supports batch export for multiple forms.
"""

import json
import csv
import os
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime


class FormExporter:
    """Converts parsed field dictionaries to structured output files."""

    def to_json(self, fields: Dict[str, str], output_path: str,
                metadata: Dict[str, Any] = None) -> str:
        """
        Save fields as a JSON file.
        Optionally includes metadata (source file, timestamp, confidence stats).
        """
        payload = {
            "extracted_at": datetime.now().isoformat(),
            "fields": fields,
        }
        if metadata:
            payload["metadata"] = metadata

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        print(f"[Exporter] JSON saved → {output_path}")
        return output_path

    def to_csv(self, fields: Dict[str, str], output_path: str) -> str:
        """
        Save fields as a two-column CSV (field, value).
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Field", "Value"])
            for field, value in fields.items():
                writer.writerow([field, value])

        print(f"[Exporter] CSV saved → {output_path}")
        return output_path

    def batch_to_csv(self, records: List[Dict[str, str]],
                     output_path: str) -> str:
        """
        Save multiple form records as a wide CSV.
        Each row = one form; columns = all unique field names across forms.
        """
        if not records:
            print("[Exporter] No records to export.")
            return ""

        all_keys = []
        seen = set()
        for record in records:
            for k in record:
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for record in records:
                writer.writerow(record)

        print(f"[Exporter] Batch CSV ({len(records)} forms) saved → {output_path}")
        return output_path

    def batch_to_json(self, records: List[Dict[str, Any]],
                      output_path: str) -> str:
        """Save list of form records as a JSON array."""
        payload = {
            "extracted_at": datetime.now().isoformat(),
            "total_forms": len(records),
            "forms": records,
        }
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        print(f"[Exporter] Batch JSON ({len(records)} forms) saved → {output_path}")
        return output_path
