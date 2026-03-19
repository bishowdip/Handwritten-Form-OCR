"""
Integration tests for the FastAPI endpoints.
Uses httpx.AsyncClient so no real server needs to be running.

Run:
    pytest tests/integration/test_api.py -v
"""

import io
import pytest
import numpy as np
import cv2
from httpx import AsyncClient

from main import app


def make_test_image() -> bytes:
    """Create a minimal valid PNG in memory for upload tests."""
    img = np.ones((100, 200, 3), dtype=np.uint8) * 240
    cv2.putText(img, "Name: John", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(app=app, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "backends" in data


@pytest.mark.asyncio
async def test_extract_single_form():
    img_bytes = make_test_image()
    async with AsyncClient(app=app, base_url="http://test") as client:
        resp = await client.post(
            "/extract",
            files={"file": ("test_form.png", img_bytes, "image/png")},
            data={
                "ocr_backend": "easyocr",
                "layout_mode": "heuristic",
                "spell_check": "false",
            }
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert "fields" in data
    assert "metadata" in data


@pytest.mark.asyncio
async def test_extract_rejects_large_file():
    # Create a fake oversized payload
    big_payload = b"x" * (11 * 1024 * 1024)   # 11 MB
    async with AsyncClient(app=app, base_url="http://test") as client:
        resp = await client.post(
            "/extract",
            files={"file": ("big.jpg", big_payload, "image/jpeg")},
            data={"ocr_backend": "easyocr", "layout_mode": "heuristic"}
        )
    assert resp.status_code == 413


@pytest.mark.asyncio
async def test_extract_rejects_invalid_extension():
    async with AsyncClient(app=app, base_url="http://test") as client:
        resp = await client.post(
            "/extract",
            files={"file": ("form.pdf", b"fake pdf", "application/pdf")},
            data={"ocr_backend": "easyocr", "layout_mode": "heuristic"}
        )
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_batch_extract():
    imgs = [make_test_image() for _ in range(3)]
    files = [("files", (f"form_{i}.png", b, "image/png"))
             for i, b in enumerate(imgs)]
    async with AsyncClient(app=app, base_url="http://test") as client:
        resp = await client.post(
            "/extract/batch",
            files=files,
            data={"ocr_backend": "easyocr", "layout_mode": "heuristic"}
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_forms"] == 3
    assert "results" in data
