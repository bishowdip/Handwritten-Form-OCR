"""
Streamlit web interface for the Handwritten Form OCR system.

Run:
    streamlit run streamlit_app.py

Features:
  • Upload form image (drag & drop)
  • Select OCR backend + layout mode
  • View original vs. preprocessed image side by side
  • See extracted fields in a clean table
  • Highlight confidence with color coding
  • Download results as JSON or CSV
  • Batch upload mode
"""

import io
import json
import time
import base64
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Form OCR",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inline pipeline import (runs without API server) ──────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from app.core.pipeline import FormOCRPipeline
from app.core.preprocessor import FormPreprocessor

# Cache the pipeline so it loads only once
@st.cache_resource(show_spinner="Loading OCR models...")
def load_pipeline():
    return FormOCRPipeline()

@st.cache_resource
def load_preprocessor():
    return FormPreprocessor()


# ══════════════════════════════════════════════════════════════
# Sidebar — configuration
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/color/96/form.png", width=64)
    st.title("Form OCR Settings")

    st.subheader("OCR Backend")
    ocr_backend = st.selectbox(
        "Choose backend",
        ["easyocr", "tesseract", "hybrid"],
        index=0,
        help=(
            "**easyocr** — Best for handwriting (recommended)\n"
            "**tesseract** — Fast, better for printed text\n"
            "**hybrid** — EasyOCR detect + TrOCR refine (slowest, highest accuracy)"
        )
    )

    st.subheader("Layout Detection")
    layout_mode = st.selectbox(
        "Detection mode",
        ["heuristic", "layoutlm", "template"],
        index=0,
        help=(
            "**heuristic** — Label:Value row parsing (no ML needed)\n"
            "**layoutlm** — Transformer-based field classification\n"
            "**template** — Fixed pixel regions from YAML template"
        )
    )

    if layout_mode == "template":
        template_file = st.file_uploader("Upload YAML template", type=["yaml", "yml"])
    else:
        template_file = None

    st.subheader("Language")
    st.info(
        "🇳🇵 **Nepali** (Devanagari) + 🇬🇧 **English**\n\n"
        "EasyOCR: `ne + en`  ·  Tesseract: `nep+eng`"
    )

    st.subheader("Post-processing")
    spell_check = st.checkbox("Spell check names", value=True)
    show_debug  = st.checkbox("Show preprocessing stages", value=False)

    st.divider()
    st.caption("📘 EasyOCR · TrOCR · LayoutLMv3 · 🇳🇵 Nepali + 🇬🇧 English")


# ══════════════════════════════════════════════════════════════
# Main area
# ══════════════════════════════════════════════════════════════

st.title("📋 Handwritten Form OCR")
st.markdown(
    "Upload a photo of a handwritten form → get structured JSON/CSV output instantly."
)

tab_single, tab_batch = st.tabs(["Single Form", "Batch Processing"])


# ──────────────────────────────────────────────────────────────
# TAB 1: Single form
# ──────────────────────────────────────────────────────────────
with tab_single:
    col_upload, col_preview = st.columns([1, 1])

    with col_upload:
        uploaded = st.file_uploader(
            "Upload form image",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
            key="single"
        )

    if uploaded:
        # Decode image
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        with col_preview:
            st.image(img_rgb, caption="Uploaded Form", use_column_width=True)

        # ── Preprocess preview ──
        if show_debug:
            with st.expander("🔬 Preprocessing stages"):
                prep = load_preprocessor()
                result_prep = prep.process(img_bgr)
                c1, c2, c3 = st.columns(3)
                c1.image(result_prep.gray,     caption="Enhanced Grayscale", clamp=True)
                c2.image(result_prep.binary,   caption="Binarized (Sauvola)", clamp=True)
                c3.image(img_rgb,              caption="Original")
                st.info(f"Deskew angle: **{result_prep.deskew_angle:.2f}°**")

        # ── Run OCR ──
        run_btn = st.button("🚀 Extract Fields", type="primary",
                            use_container_width=True)

        if run_btn:
            with st.spinner("Running OCR pipeline..."):
                t0 = time.perf_counter()
                pipeline = load_pipeline()

                # Save template if provided
                template_path = None
                if template_file:
                    tmp = Path("exports/tmp_template.yaml")
                    tmp.parent.mkdir(exist_ok=True)
                    tmp.write_bytes(template_file.read())
                    template_path = str(tmp)

                result = pipeline.run(
                    img_bgr,
                    ocr_backend=ocr_backend,
                    layout_mode=layout_mode,
                    template_path=template_path,
                    spell_check=spell_check,
                )
                elapsed = time.perf_counter() - t0

            # ── Display results ──
            st.success(f"✅ Extracted {len(result['fields'])} fields in {elapsed:.2f}s")

            col_r1, col_r2 = st.columns([2, 1])

            with col_r1:
                st.subheader("Extracted Fields")
                if result["fields"]:
                    rows = []
                    for field, value in result["fields"].items():
                        is_valid = result["validation"].get(field, True)
                        rows.append({
                            "Field": field,
                            "Value": value,
                            "Valid": "✅" if is_valid else "⚠️"
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Valid": st.column_config.TextColumn(width="small")
                        }
                    )
                else:
                    st.warning("No structured fields detected.")
                    st.subheader("Raw OCR Text")
                    # Show raw blocks if no structured fields
                    st.text("No blocks to display.")

            with col_r2:
                st.subheader("Metadata")
                st.metric("Text Blocks",    result["num_blocks"])
                st.metric("Avg Confidence", f"{result['avg_confidence']:.1%}")
                st.metric("Deskew Angle",   f"{result['deskew_angle']:.1f}°")
                st.metric("Backend",        ocr_backend)

            # ── Download buttons ──
            st.subheader("Download Results")
            dc1, dc2 = st.columns(2)

            json_str = json.dumps(
                {"fields": result["fields"], "metadata": {
                    "avg_confidence": result["avg_confidence"],
                    "num_blocks": result["num_blocks"],
                }},
                indent=2
            )
            dc1.download_button(
                "⬇️ Download JSON",
                data=json_str,
                file_name=f"{Path(uploaded.name).stem}_ocr.json",
                mime="application/json"
            )

            csv_str = "Field,Value\n" + "\n".join(
                f'"{k}","{v}"' for k, v in result["fields"].items()
            )
            dc2.download_button(
                "⬇️ Download CSV",
                data=csv_str,
                file_name=f"{Path(uploaded.name).stem}_ocr.csv",
                mime="text/csv"
            )


# ──────────────────────────────────────────────────────────────
# TAB 2: Batch
# ──────────────────────────────────────────────────────────────
with tab_batch:
    st.markdown("Upload multiple form images and download a combined spreadsheet.")
    batch_files = st.file_uploader(
        "Upload multiple form images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        key="batch"
    )

    if batch_files:
        st.info(f"**{len(batch_files)} files** selected")

        if st.button("🚀 Process All Forms", type="primary",
                     use_container_width=True):
            pipeline = load_pipeline()
            records  = []
            progress = st.progress(0)
            status   = st.empty()

            for i, f in enumerate(batch_files):
                status.text(f"Processing {f.name}... ({i+1}/{len(batch_files)})")
                try:
                    fb = np.frombuffer(f.read(), np.uint8)
                    img = cv2.imdecode(fb, cv2.IMREAD_COLOR)
                    result = pipeline.run(img, ocr_backend=ocr_backend,
                                         layout_mode=layout_mode,
                                         spell_check=spell_check)
                    rec = {"Source": f.name}
                    rec.update(result["fields"])
                    records.append(rec)
                except Exception as e:
                    st.warning(f"Failed on {f.name}: {e}")
                progress.progress((i + 1) / len(batch_files))

            status.empty()
            progress.empty()

            if records:
                df = pd.DataFrame(records).fillna("")
                st.success(f"✅ Processed {len(records)} forms")
                st.dataframe(df, use_container_width=True, hide_index=True)

                bc1, bc2 = st.columns(2)
                bc1.download_button(
                    "⬇️ Download Combined CSV",
                    data=df.to_csv(index=False),
                    file_name="batch_results.csv",
                    mime="text/csv"
                )
                bc2.download_button(
                    "⬇️ Download Combined JSON",
                    data=df.to_json(orient="records", indent=2),
                    file_name="batch_results.json",
                    mime="application/json"
                )


# ──────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🎓 Final Year Project · Handwritten Form OCR · "
    "🇳🇵 Nepali + 🇬🇧 English · "
    "EasyOCR + TrOCR + LayoutLMv3 · FastAPI + Streamlit"
)
