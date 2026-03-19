"""Unit tests for the image preprocessor."""

import numpy as np
import pytest
from app.core.preprocessor import FormPreprocessor, PreprocessResult


@pytest.fixture
def preprocessor():
    return FormPreprocessor(target_height=400)


@pytest.fixture
def sample_bgr():
    """Generate a synthetic 200×300 BGR image."""
    img = np.ones((200, 300, 3), dtype=np.uint8) * 240
    # Draw some dark lines to simulate form text
    img[80:90, 50:250] = 30
    img[120:130, 50:200] = 30
    return img


def test_upscale_small_image(preprocessor, sample_bgr):
    upscaled, scale = preprocessor.upscale(sample_bgr)
    assert upscaled.shape[0] == 400
    assert abs(scale - 2.0) < 0.1


def test_upscale_large_image_not_changed(preprocessor):
    big = np.ones((800, 600, 3), dtype=np.uint8) * 200
    upscaled, scale = preprocessor.upscale(big)
    assert upscaled.shape[0] == 800
    assert scale == 1.0


def test_remove_shadow_returns_grayscale(preprocessor, sample_bgr):
    result = preprocessor.remove_shadow(sample_bgr)
    assert result.ndim == 2


def test_deskew_near_zero_angle(preprocessor, sample_bgr):
    gray = np.mean(sample_bgr, axis=2).astype(np.uint8)
    deskewed, angle = preprocessor.deskew(gray)
    # A straight synthetic image should have very small deskew angle
    assert abs(angle) < 5.0


def test_binarize_output_binary(preprocessor, sample_bgr):
    gray = np.mean(sample_bgr, axis=2).astype(np.uint8)
    binary = preprocessor.binarize_sauvola(gray)
    unique = np.unique(binary)
    # Should only contain 0 and 255
    assert set(unique).issubset({0, 255})


def test_full_pipeline_returns_result(preprocessor, sample_bgr):
    result = preprocessor.process(sample_bgr)
    assert isinstance(result, PreprocessResult)
    assert result.gray is not None
    assert result.binary is not None
    assert result.enhanced is not None


def test_full_pipeline_with_debug(preprocessor, sample_bgr, tmp_path):
    result = preprocessor.process(sample_bgr, debug_dir=str(tmp_path))
    # Should have saved debug images
    debug_files = list(tmp_path.glob("*.png"))
    assert len(debug_files) > 0
