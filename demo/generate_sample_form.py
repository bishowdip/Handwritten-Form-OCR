"""
Generates a synthetic sample form image (PNG) that mimics a
government / college admission form — useful for testing without
a real scanned document.

Requirements: Pillow
    pip install Pillow

Run:
    python demo/generate_sample_form.py
    → saves demo/sample_form.png
"""

from PIL import Image, ImageDraw, ImageFont
import os
import random

OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "sample_form.png")

FIELDS = [
    ("Name",              "Ramesh Kumar Sharma"),
    ("Date of Birth",     "15 / 08 / 1998"),
    ("Gender",            "Male"),
    ("Father's Name",     "Suresh Kumar"),
    ("Mother's Name",     "Sunita Sharma"),
    ("Address",           "45, Gandhi Nagar, Jaipur"),
    ("City",              "Jaipur"),
    ("State",             "Rajasthan"),
    ("PIN Code",          "302001"),
    ("Phone",             "9876543210"),
    ("Email",             "ramesh.kumar@email.com"),
    ("Course Applied",    "B.Sc. Computer Science"),
    ("Roll Number",       "2024CS0451"),
    ("Percentage (12th)", "87.40 %"),
    ("Category",          "General"),
    ("Signature",         "Ramesh"),
]

TITLE = "COLLEGE ADMISSION FORM"
SUBTITLE = "Department of Computer Science — Academic Year 2024–25"

W, H = 900, 1100
MARGIN = 60
LINE_H = 52
LABEL_W = 260


def make_form():
    img = Image.new("RGB", (W, H), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Try to load a system font; fall back to default
    try:
        font_title  = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
        font_label  = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        font_value  = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
        font_small  = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except OSError:
        font_title = font_label = font_value = font_small = ImageFont.load_default()

    # Border
    draw.rectangle([(20, 20), (W - 20, H - 20)], outline=(30, 30, 120), width=3)

    # Header
    draw.rectangle([(20, 20), (W - 20, 90)], fill=(30, 30, 120))
    draw.text((W // 2, 55), TITLE, font=font_title, fill=(255, 255, 255), anchor="mm")

    draw.text((W // 2, 105), SUBTITLE, font=font_small,
              fill=(80, 80, 80), anchor="mm")

    # Photo placeholder
    ph_x, ph_y, ph_w, ph_h = W - MARGIN - 120, 115, 120, 150
    draw.rectangle([(ph_x, ph_y), (ph_x + ph_w, ph_y + ph_h)],
                   outline=(100, 100, 100), width=2)
    draw.text((ph_x + ph_w // 2, ph_y + ph_h // 2), "Photo",
              font=font_small, fill=(150, 150, 150), anchor="mm")

    # Fields
    y = 130
    for label, value in FIELDS:
        # Label
        draw.text((MARGIN, y), f"{label} :", font=font_label, fill=(50, 50, 50))
        # Underline for value area
        line_x1 = MARGIN + LABEL_W
        line_x2 = ph_x - 20
        draw.line([(line_x1, y + 20), (line_x2, y + 20)], fill=(120, 120, 120), width=1)
        # Simulated handwritten value (slightly varied x/y for realism)
        hx = line_x1 + random.randint(2, 8)
        hy = y + random.randint(0, 4)
        draw.text((hx, hy), value, font=font_value, fill=(10, 10, 100))
        y += LINE_H
        if y > H - MARGIN - 100:
            break

    # Declaration box
    box_y = H - 160
    draw.rectangle([(MARGIN, box_y), (W - MARGIN, box_y + 80)],
                   outline=(120, 120, 120), width=1)
    draw.text((MARGIN + 10, box_y + 10),
              "Declaration: I hereby declare that the above information is true and correct.",
              font=font_small, fill=(60, 60, 60))
    draw.text((MARGIN + 10, box_y + 35),
              "Date : __________________",
              font=font_label, fill=(60, 60, 60))
    draw.text((W - MARGIN - 200, box_y + 35),
              "Signature : Ramesh",
              font=font_label, fill=(10, 10, 100))

    # Add slight noise for realism
    import numpy as np
    arr = np.array(img).astype(np.int16)
    noise = np.random.randint(-8, 8, arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    img.save(OUTPUT_PATH)
    print(f"Sample form saved → {OUTPUT_PATH}")
    return OUTPUT_PATH


if __name__ == "__main__":
    make_form()
