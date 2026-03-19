#!/usr/bin/env python3
"""
CLI entry point for the Handwritten Form OCR system.

Single image:
    python run_ocr.py form.jpg
    python run_ocr.py form.jpg --output results/ --debug

Batch (folder):
    python run_ocr.py --batch forms_folder/ --output results/

Languages (default: English + Nepali):
    python run_ocr.py form.jpg --lang en ne

GPU:
    python run_ocr.py form.jpg --gpu
"""

import argparse
import sys
import os
import glob
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from src.form_ocr import FormOCR


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def collect_images(path: str) -> list:
    p = Path(path)
    if p.is_file():
        return [str(p)]
    elif p.is_dir():
        images = []
        for ext in SUPPORTED_EXTS:
            images.extend(glob.glob(str(p / f"**/*{ext}"), recursive=True))
            images.extend(glob.glob(str(p / f"**/*{ext.upper()}"), recursive=True))
        return sorted(set(images))
    else:
        print(f"[ERROR] Path not found: {path}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Handwritten Form OCR — extract structured data from form images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument("input", nargs="?",
                        help="Path to image file or folder (required unless --batch used)")
    parser.add_argument("--batch", metavar="FOLDER",
                        help="Process all images in a folder (batch mode)")
    parser.add_argument("--output", "-o", default="output",
                        help="Output directory (default: ./output)")
    parser.add_argument("--lang", nargs="+", default=["en", "ne"],
                        help="OCR languages (default: en ne  — English + Nepali)")
    parser.add_argument("--gpu", action="store_true",
                        help="Use GPU for OCR (requires CUDA)")
    parser.add_argument("--min-conf", type=float, default=0.3,
                        help="Minimum OCR confidence threshold (default: 0.3)")
    parser.add_argument("--no-json", action="store_true",
                        help="Skip JSON export")
    parser.add_argument("--no-csv", action="store_true",
                        help="Skip CSV export")
    parser.add_argument("--debug", action="store_true",
                        help="Save debug visualization images")

    args = parser.parse_args()

    if not args.input and not args.batch:
        parser.print_help()
        sys.exit(1)

    # Initialize pipeline
    ocr = FormOCR(
        languages=args.lang,
        gpu=args.gpu,
        min_confidence=args.min_conf,
    )

    # Batch mode
    if args.batch:
        images = collect_images(args.batch)
        if not images:
            print(f"[ERROR] No supported images found in: {args.batch}")
            sys.exit(1)
        print(f"[Batch] Found {len(images)} image(s) to process.")
        result = ocr.process_batch(images, output_dir=args.output, debug=args.debug)
        print(f"\n[Done] Processed {result['total']} forms.")
        print(f"  Batch CSV  → {result['batch_csv']}")
        print(f"  Batch JSON → {result['batch_json']}")
        return

    # Single image mode
    input_path = args.input
    if not os.path.exists(input_path):
        print(f"[ERROR] File not found: {input_path}")
        sys.exit(1)

    result = ocr.process(
        input_path,
        output_dir=args.output,
        export_json=not args.no_json,
        export_csv=not args.no_csv,
        debug=args.debug,
    )

    print("\n" + "=" * 50)
    print("EXTRACTED FIELDS")
    print("=" * 50)
    if result["fields"]:
        for field, value in result["fields"].items():
            print(f"  {field:<30} : {value}")
    else:
        print("  (no structured fields detected — raw text below)")
        for block in result["blocks"]:
            print(f"  [{block.confidence:.2f}] {block.text}")

    print("\nMetadata:")
    for k, v in result["metadata"].items():
        print(f"  {k}: {v}")

    if result["json_path"]:
        print(f"\nJSON → {result['json_path']}")
    if result["csv_path"]:
        print(f"CSV  → {result['csv_path']}")


if __name__ == "__main__":
    main()
