"""
Image preprocessing pipeline for handwritten form OCR.
Enhances image quality before feeding into the OCR engine.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path


class FormPreprocessor:
    """
    Prepares a scanned/photographed form image for OCR by applying
    a series of image enhancement steps.
    """

    def __init__(self, target_dpi: int = 300):
        self.target_dpi = target_dpi

    def load(self, image_path: str) -> np.ndarray:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Could not read image: {image_path}")
        return img

    def deskew(self, img: np.ndarray) -> np.ndarray:
        """Correct skew introduced by camera angle or uneven scanning."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) == 0:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90
        (h, w) = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def remove_noise(self, img: np.ndarray) -> np.ndarray:
        """Apply bilateral filter to reduce noise while keeping edges sharp."""
        return cv2.bilateralFilter(img, 9, 75, 75)

    def enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        """Boost contrast using CLAHE (adaptive histogram equalization)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def binarize(self, img: np.ndarray) -> np.ndarray:
        """Adaptive thresholding for uneven lighting (common in photos)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        binary = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11, C=2
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    def upscale_if_needed(self, img: np.ndarray, min_height: int = 1000) -> np.ndarray:
        """Upscale small images so OCR has enough resolution."""
        h, w = img.shape[:2]
        if h < min_height:
            scale = min_height / h
            img = cv2.resize(img, (int(w * scale), min_height),
                             interpolation=cv2.INTER_CUBIC)
        return img

    def process(self, image_path: str, debug: bool = False) -> np.ndarray:
        """Full preprocessing pipeline. Returns processed BGR image."""
        img = self.load(image_path)
        img = self.upscale_if_needed(img)
        img = self.deskew(img)
        img = self.remove_noise(img)
        img = self.enhance_contrast(img)

        if debug:
            cv2.imwrite("debug_preprocessed.png", img)
            print("[Preprocessor] Saved debug_preprocessed.png")

        return img
