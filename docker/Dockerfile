# ──────────────────────────────────────────────────────────────────
# Stage 1: builder — installs all Python dependencies
# ──────────────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /app

# System dependencies for OpenCV, Tesseract, and PyTorch
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    tesseract-ocr \
    tesseract-ocr-eng \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Copy and install requirements (cached layer — only rebuilds on change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ──────────────────────────────────────────────────────────────────
# Stage 2: runtime — smaller final image
# ──────────────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

WORKDIR /app

# Copy system libs from builder
COPY --from=builder /usr/lib /usr/lib
COPY --from=builder /usr/bin/tesseract /usr/bin/tesseract
COPY --from=builder /usr/share/tesseract-ocr /usr/share/tesseract-ocr

# Copy Python packages from builder
COPY --from=builder /usr/local/lib/python3.10 /usr/local/lib/python3.10
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY . .

# Create directories the app writes to at runtime
RUN mkdir -p exports logs

# Non-root user (security best practice)
RUN useradd -m ocr_user && chown -R ocr_user:ocr_user /app
USER ocr_user

# Expose FastAPI port
EXPOSE 8000

# Health check — FastAPI /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
