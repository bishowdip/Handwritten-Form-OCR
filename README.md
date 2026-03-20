# Handwritten Form OCR 🇳🇵🇬🇧

AI system that extracts structured data from handwritten government/college forms
(Nepali **and** English) and converts it to JSON/CSV.

> **Supported languages:** English (`en`) + Nepali / Devanagari (`ne`) — hardcoded as the default across all backends and modules.

---

## System Architecture

```
Image Input
    │
    ▼
┌─────────────────────┐
│    Preprocessor     │  deskew · Sauvola binarize · CLAHE · shadow removal
└──────────┬──────────┘
           │
    ▼
┌─────────────────────┐
│   Layout Detector   │  Template · LayoutLMv3 · Heuristic (en + ne labels)
└──────────┬──────────┘
           │  (field bounding boxes)
    ▼
┌─────────────────────┐
│     OCR Engine      │  EasyOCR [en, ne]  ·  Tesseract [eng+nep]  ·  TrOCR
└──────────┬──────────┘
           │  (raw text per field)
    ▼
┌─────────────────────┐
│   Post-Processor    │  Date normaliser · Phone (+977/+91) · Spell check
└──────────┬──────────┘
           │
    ▼
┌─────────────────────┐
│  Structured Output  │  JSON / CSV
└─────────────────────┘
           │
    ▼
┌──────────────────────────────┐
│  FastAPI  ◄──►  Streamlit    │
└──────────────────────────────┘
```

---

## Project Structure

```
OCR/
├── app/                              ← Production application
│   ├── core/
│   │   ├── preprocessor.py          # Sauvola binarize, deskew, CLAHE, shadow removal
│   │   ├── ocr_engine.py            # EasyOCR [en,ne] / Tesseract [eng+nep] / TrOCR
│   │   ├── layout_detector.py       # Template + LayoutLMv3 + Heuristic (en+ne labels)
│   │   ├── postprocessor.py         # Date/Phone(+977)/Email/Name cleaners
│   │   └── pipeline.py              # Master orchestrator
│   ├── api/routes.py                 # FastAPI endpoints
│   └── schemas/schemas.py            # Pydantic request/response models
├── training/
│   ├── scripts/train_trocr.py        # Fine-tune TrOCR on IAM dataset
│   ├── scripts/evaluate.py           # CER / WER / field accuracy metrics
│   └── configs/config.yaml           # All hyperparameters + language config
├── tests/
│   ├── unit/                         # Per-module pytest tests (incl. Nepal phone tests)
│   └── integration/                  # FastAPI endpoint tests
├── docker/
│   ├── Dockerfile                    # Multi-stage production build
│   └── docker-compose.yml            # API + Streamlit services
├── demo/
│   ├── generate_sample_form.py       # Synthetic form generator
│   └── demo.py                       # End-to-end demo
├── src/                              # Legacy standalone scripts
├── main.py                           # FastAPI app entry point
├── streamlit_app.py                  # Streamlit UI
└── requirements.txt
```

---

## Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Install Tesseract with Nepali language pack (optional — only needed for tesseract backend)
#    macOS:
brew install tesseract tesseract-lang

#    Ubuntu / Debian:
sudo apt install tesseract-ocr tesseract-ocr-nep tesseract-ocr-eng
```

---

## Quick Start

### Demo (synthetic form — no real scan needed)
```bash
python demo/demo.py
```

### Single image
```bash
# Default: English + Nepali, EasyOCR backend
python run_ocr.py form.jpg

# With output folder and debug visualisation
python run_ocr.py form.jpg --output results/ --debug
```

### Batch processing (folder of forms)
```bash
python run_ocr.py --batch forms_folder/ --output results/
```

### GPU acceleration
```bash
python run_ocr.py form.jpg --gpu
```

### Start FastAPI backend
```bash
uvicorn main:app --reload --port 8000
# Swagger UI → http://localhost:8000/docs
```

### Start Streamlit UI
```bash
streamlit run streamlit_app.py
# Browser  → http://localhost:8501
```

### Docker (API + UI together)
```bash
docker-compose -f docker/docker-compose.yml up --build
# API  → http://localhost:8000/docs
# UI   → http://localhost:8501
```

### Run tests
```bash
pytest tests/ -v
```

---

## Language Support

| Language | EasyOCR code | Tesseract code | Script |
|----------|-------------|----------------|--------|
| **English** | `en` | `eng` | Latin |
| **Nepali** | `ne` | `nep` | Devanagari (देवनागरी) |

> These two are the **only** supported languages. The default is locked to `["en", "ne"]` across all modules. Both raw Devanagari Unicode labels (e.g. `नाम`, `मिति`) and romanised transliterations (e.g. `naam`, `miti`) are recognised by the layout detector and post-processor.

---

## Phone Number Handling

The phone cleaner auto-detects Nepal vs. India numbers by prefix:

| Input | Output | Country |
|-------|--------|---------|
| `9812345678` | `+977-9812345678` | 🇳🇵 Nepal (Ncell) |
| `9741234567` | `+977-9741234567` | 🇳🇵 Nepal (NTC) |
| `014567890` | `+977-14567890` | 🇳🇵 Nepal landline |
| `9876543210` | `+91-9876543210` | 🇮🇳 India |
| `09876543210` | `+91-9876543210` | 🇮🇳 India (trunk) |

---

## Nepali Field Labels Recognised

The layout detector and post-processor understand both scripts:

| Devanagari | Romanised | English equivalent |
|------------|-----------|-------------------|
| नाम | naam | Name |
| ठेगाना | thegana | Address |
| जन्म मिति | janma miti | Date of Birth |
| बाबुको नाम | pita | Father's Name |
| आमाको नाम | mata | Mother's Name |
| अभिभावक | abhivaavak | Guardian |
| फोन | fon | Phone |
| इमेल | imel | Email |
| जिल्ला | jilla | District |
| वडा | wada | Ward |
| प्रदेश | pradesh | Province |
| श्रेणी | shreni | Grade / Class |
| दस्तखत | dastakhat | Signature |

---

## Python API

```python
from src.form_ocr import FormOCR

# Default: English + Nepali
ocr = FormOCR(languages=["en", "ne"], gpu=False)

# Single form
result = ocr.process("form.jpg", output_dir="output/")
print(result["fields"])
# {
#   "नाम": "राम बहादुर श्रेष्ठ",
#   "Name": "Ram Bahadur Shrestha",
#   "Phone": "+977-9812345678",
#   "Date of Birth": "1998-08-15"
# }

# Batch
result = ocr.process_batch(["form1.jpg", "form2.jpg"], output_dir="output/")
```

---

## Output Example

**JSON**
```json
{
  "extracted_at": "2024-03-19T10:30:00",
  "fields": {
    "नाम": "राम बहादुर श्रेष्ठ",
    "Name": "Ram Bahadur Shrestha",
    "Date of Birth": "1998-08-15",
    "Phone": "+977-9812345678",
    "जिल्ला": "काठमाडौं",
    "Course Applied": "B.Sc. Computer Science",
    "Percentage": "87.40"
  },
  "metadata": {
    "source": "form.jpg",
    "num_blocks": 34,
    "avg_confidence": 0.851
  }
}
```

**CSV**
```
Field,Value
नाम,राम बहादुर श्रेष्ठ
Name,Ram Bahadur Shrestha
Date of Birth,1998-08-15
Phone,+977-9812345678
जिल्ला,काठमाडौं
```

---

## Training & Fine-tuning

```bash
# Fine-tune TrOCR on IAM Handwriting Dataset (GPU recommended)
python training/scripts/train_trocr.py --epochs 20 --batch_size 8

# Evaluate on FUNSD test set
python training/scripts/evaluate.py --mode funsd

# Evaluate on a custom annotation CSV
python training/scripts/evaluate.py --mode csv --data_path my_annotations.csv
```

### Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| CER | Character Error Rate | < 8% (baseline) → < 5% (fine-tuned) |
| WER | Word Error Rate | < 20% |
| Field Exact Match | % fields correctly extracted | > 80% |
| Partial Match (d≤2) | % fields within edit distance 2 | > 90% |

---

## Datasets

| Dataset | Description | Link |
|---------|-------------|------|
| IAM Handwriting | Handwritten English words/lines | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database |
| FUNSD | Form Understanding in Noisy Scanned Documents | https://guillaumejaume.github.io/FUNSD/ |
| SROIE | Scanned receipts with entity extraction | https://rrc.cvc.uab.es/?ch=13 |

> **Note for Nepali:** No large public dataset of handwritten Nepali forms exists yet.
> Collect 200–500 real forms, annotate with [Label Studio](https://labelstud.io/), then fine-tune.

---

## Common Mistakes & Fixes

| ❌ Mistake | ✅ Fix |
|---|---|
| Running OCR on raw photo | Always preprocess first — deskew + Sauvola |
| Ignoring `O` vs `0` confusion in Nepali numbers | `PhoneCleaner` handles this automatically |
| Using `--psm 3` for forms | Use `--psm 6` (block) or `--psm 7` (single line crop) |
| Loading TrOCR fresh per request | Module-level singleton — loaded once, reused |
| Hardcoding `+91` for all phones | PhoneCleaner detects Nepal `98xx` / `97xx` → `+977` |
| Not installing `tesseract-ocr-nep` | Tesseract backend will fail silently on Nepali text |
