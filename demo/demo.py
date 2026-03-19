"""
Quick end-to-end demo:
  1. Generates a synthetic sample form
  2. Runs the full OCR pipeline on it
  3. Prints extracted fields and saves JSON + CSV

Run from project root:
    python demo/demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from demo.generate_sample_form import make_form
from src.form_ocr import FormOCR


def main():
    print("=" * 60)
    print("  Handwritten Form OCR — Demo")
    print("=" * 60)

    # Step 1: generate a synthetic form image
    form_path = make_form()

    # Step 2: run OCR pipeline
    ocr = FormOCR(languages=["en"], gpu=False, min_confidence=0.25)
    result = ocr.process(
        form_path,
        output_dir="demo/output",
        export_json=True,
        export_csv=True,
        debug=True,
    )

    # Step 3: display results
    print("\n" + "=" * 60)
    print("EXTRACTED FIELDS")
    print("=" * 60)
    if result["fields"]:
        for field, value in result["fields"].items():
            print(f"  {field:<30} : {value}")
    else:
        print("  No structured fields found. Raw detections:")
        for b in result["blocks"]:
            print(f"    [{b.confidence:.2f}] {b.text}")

    print(f"\nAvg. OCR confidence : {result['metadata']['avg_confidence']}")
    print(f"JSON output         : {result['json_path']}")
    print(f"CSV output          : {result['csv_path']}")
    print(f"Debug layout viz    : demo/output/debug_layout.png")


if __name__ == "__main__":
    main()
