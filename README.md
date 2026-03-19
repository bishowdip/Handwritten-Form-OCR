<<<<<<< HEAD
# Handwritten Form OCR

AI system that extracts structured data from handwritten government/college forms and converts it to JSON/CSV.

## Architecture

```
Image → Preprocessing → EasyOCR → Layout Parsing → JSON / CSV
          (deskew,        (text      (label-value
           denoise,        blocks)    clustering)
           CLAHE)
```

## Project Structure

```
OCR/
├── src/
│   ├── preprocessor.py    # Deskew, denoise, contrast enhancement
│   ├── ocr_engine.py      # EasyOCR wrapper with confidence filtering
│   ├── layout_parser.py   # Row clustering + label/value detection
│   ├── exporter.py        # JSON / CSV export (single + batch)
│   └── form_ocr.py        # High-level pipeline class
├── demo/
│   ├── generate_sample_form.py   # Synthetic form generator for testing
│   └── demo.py                   # End-to-end demo script
├── run_ocr.py             # CLI entry point
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Single image
```bash
python run_ocr.py form.jpg
python run_ocr.py form.jpg --output results/ --debug
```

### Batch processing (folder)
```bash
python run_ocr.py --batch forms_folder/ --output results/
```

### Multilingual (English + Hindi)
```bash
python run_ocr.py form.jpg --lang en hi
```

### GPU acceleration
```bash
python run_ocr.py form.jpg --gpu
```

### Demo (synthetic form)
```bash
python demo/demo.py
```

## Python API

```python
from src.form_ocr import FormOCR

ocr = FormOCR(languages=["en"], gpu=False)

# Single form
result = ocr.process("form.jpg", output_dir="output/")
print(result["fields"])   # {"Name": "Ramesh Kumar", "Date of Birth": "15/08/1998", ...}

# Batch
result = ocr.process_batch(["form1.jpg", "form2.jpg"], output_dir="output/")
```

## Output Example

**JSON**
```json
{
  "extracted_at": "2024-03-19T10:30:00",
  "fields": {
    "Name": "Ramesh Kumar Sharma",
    "Date of Birth": "15 / 08 / 1998",
    "Course Applied": "B.Sc. Computer Science",
    "Percentage (12th)": "87.40 %"
  },
  "metadata": {
    "source": "form.jpg",
    "num_blocks": 32,
    "avg_confidence": 0.847
  }
}
```

**CSV**
```
Field,Value
Name,Ramesh Kumar Sharma
Date of Birth,15 / 08 / 1998
Course Applied,B.Sc. Computer Science
```

## Supported Languages

Any language supported by EasyOCR: `en`, `hi` (Hindi), `fr`, `de`, `ar`, etc.
Full list: https://www.jaided.ai/easyocr/

## Datasets for Training / Evaluation

| Dataset | Description | Link |
|---------|-------------|------|
| IAM Handwriting | Handwritten English words/lines | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database |
| FUNSD | Form Understanding in Noisy Scanned Documents | https://guillaumejaume.github.io/FUNSD/ |
| SROIE | Scanned receipts with entity extraction | https://rrc.cvc.uab.es/?ch=13 |
=======
# Handwritten-Form-OCR
AI system that extracts structured data from handwritten government/college forms and converts it to JSON/CSV.
>>>>>>> 61d18d2473fbbe82159981d7aa3e9b10fa15af69
