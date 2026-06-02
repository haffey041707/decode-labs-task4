"""Image preprocessing pipeline for VisionMatrix AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}


class ImageValidationError(ValueError):
    """Raised when an image path cannot be used by the OCR pipeline."""


@dataclass(frozen=True)
class ProcessingStage:
    """A named image produced by the preprocessing pipeline."""

    name: str
    image: np.ndarray


@dataclass(frozen=True)
class PipelineResult:
    """Container for the complete machine perception preprocessing workflow."""

    source_path: Path | None
    original: np.ndarray
    grayscale: np.ndarray
    blurred: np.ndarray
    denoised: np.ndarray
    thresholded: np.ndarray
    ocr_ready: np.ndarray
    stages: list[ProcessingStage]


class ImagePreprocessor:
    """Runs document-oriented preprocessing before OCR recognition."""

    def __init__(self, enable_deskew: bool = True) -> None:
        self.enable_deskew = enable_deskew

    @staticmethod
    def supported_formats() -> Iterable[str]:
        return sorted(SUPPORTED_FORMATS)

    def validate_image_path(self, image_path: str | Path) -> Path:
        path = Path(image_path).expanduser()

        if not path.exists():
            raise ImageValidationError(f"Image not found: {path}")

        if path.suffix.lower() not in SUPPORTED_FORMATS:
            allowed = ", ".join(sorted(SUPPORTED_FORMATS))
            raise ImageValidationError(f"Unsupported image format. Use one of: {allowed}")

        if not path.is_file():
            raise ImageValidationError(f"Path is not a file: {path}")

        return path

    def load_image(self, image_path: str | Path) -> tuple[Path, np.ndarray]:
        path = self.validate_image_path(image_path)
        image = cv2.imread(str(path))

        if image is None:
            raise ImageValidationError(f"OpenCV could not read this image: {path}")

        return path, image

    def run(self, image_path: str | Path) -> PipelineResult:
        path, image = self.load_image(image_path)
        return self.process_array(image, source_path=path)

    def process_array(self, image: np.ndarray, source_path: str | Path | None = None) -> PipelineResult:
        if image is None or image.size == 0:
            raise ImageValidationError("The supplied image is empty.")

        original = image.copy()
        grayscale = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(grayscale, (5, 5), 0)
        denoised = cv2.fastNlMeansDenoising(blurred, None, h=10, templateWindowSize=7, searchWindowSize=21)
        thresholded = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11,
        )
        ocr_ready = self.deskew(thresholded) if self.enable_deskew else thresholded

        stages = [
            ProcessingStage("Input Image", original),
            ProcessingStage("Grayscale", grayscale),
            ProcessingStage("Thresholding", thresholded),
            ProcessingStage("OCR Extraction", ocr_ready),
        ]

        return PipelineResult(
            source_path=Path(source_path) if source_path else None,
            original=original,
            grayscale=grayscale,
            blurred=blurred,
            denoised=denoised,
            thresholded=thresholded,
            ocr_ready=ocr_ready,
            stages=stages,
        )

    @staticmethod
    def deskew(binary_image: np.ndarray) -> np.ndarray:
        """Deskew a binary document image using the minimum-area text rectangle."""

        text_pixels = np.column_stack(np.where(binary_image < 255))
        if text_pixels.size == 0:
            return binary_image

        angle = cv2.minAreaRect(text_pixels)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.1 or abs(angle) > 15:
            return binary_image

        height, width = binary_image.shape[:2]
        center = (width // 2, height // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

        return cv2.warpAffine(
            binary_image,
            rotation_matrix,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
