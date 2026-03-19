"""
FastAPI application entry point.

Run dev server:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Production:
    uvicorn main:app --workers 4 --host 0.0.0.0 --port 8000

Swagger UI: http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.routes import router


app = FastAPI(
    title="Handwritten Form OCR API",
    description=(
        "AI-powered system to extract structured data from handwritten forms.\n\n"
        "Supports government, college, and hospital admission forms.\n\n"
        "Backends: EasyOCR (default) · Tesseract · TrOCR (transformer-based)"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allows the Streamlit frontend (or any browser) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # restrict in production: ["http://localhost:8501"]
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="")

@app.on_event("startup")
async def startup():
    logger.info("Form OCR API starting up...")

@app.on_event("shutdown")
async def shutdown():
    logger.info("Form OCR API shutting down.")
