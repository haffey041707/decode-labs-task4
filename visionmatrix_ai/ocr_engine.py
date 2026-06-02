"""Tesseract OCR engine and confidence filtering for VisionMatrix AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

try:
    import pytesseract
    from pytesseract import Output
except ImportError:  # pragma: no cover - exercised only when dependency is missing.
    pytesseract = None
    Output = None


def find_tesseract_cmd() -> str | None:
    """Return a usable Tesseract binary path, including the local project install."""

    configured = os.environ.get("TESSERACT_CMD")
    project_root = Path(__file__).resolve().parent.parent
    candidates = [
        configured,
        shutil.which("tesseract"),
        project_root / ".tesseract-env" / "bin" / "tesseract",
        Path("/opt/homebrew/bin/tesseract"),
        Path("/usr/local/bin/tesseract"),
    ]

    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists() and os.access(path, os.X_OK):
            return str(path)

    return None


@dataclass(frozen=True)
class OCRToken:
    """A single high-confidence word recognized by the OCR engine."""

    text: str
    confidence: float
    left: int
    top: int
    width: int
    height: int
    line_number: int


@dataclass(frozen=True)
class OCRResult:
    """Structured OCR output ready for UI display and file export."""

    text: str
    confidence: float
    tokens: list[OCRToken]
    threshold: float
    language: str
    source_path: str | None = None
    raw_word_count: int = 0
    kept_word_count: int = 0
    status: str = "success"
    message: str = "OCR completed."
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "created_at": self.created_at,
            "status": self.status,
            "message": self.message,
            "language": self.language,
            "confidence_threshold": self.threshold,
            "average_confidence": round(self.confidence, 2),
            "raw_word_count": self.raw_word_count,
            "kept_word_count": self.kept_word_count,
            "extracted_text": self.text,
            "tokens": [asdict(token) for token in self.tokens],
        }


class OCREngine:
    """Wrapper around pytesseract with enterprise-style confidence validation."""

    def __init__(self, confidence_threshold: float = 80.0, tesseract_cmd: str | None = None) -> None:
        self.confidence_threshold = max(80.0, confidence_threshold)
        self.tesseract_cmd = tesseract_cmd or find_tesseract_cmd()
        if self.tesseract_cmd and pytesseract is not None:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

    def recognize(
        self,
        image: np.ndarray,
        language: str = "eng",
        source_path: str | Path | None = None,
    ) -> OCRResult:
        if pytesseract is None or Output is None:
            return self._failed_result(
                "pytesseract is not installed. Install project requirements and Tesseract OCR.",
                language,
                source_path,
            )

        try:
            data = pytesseract.image_to_data(
                image,
                lang=language,
                config="--oem 3 --psm 6",
                output_type=Output.DICT,
            )
        except pytesseract.TesseractNotFoundError:
            return self._failed_result(
                "Tesseract OCR is not installed or is not available on PATH.",
                language,
                source_path,
            )
        except pytesseract.TesseractError as exc:
            return self._failed_result(f"OCR engine failed: {exc}", language, source_path)

        raw_word_count = sum(1 for word in data.get("text", []) if word.strip())
        kept_indices = self._high_confidence_indices(data)
        tokens = self._tokens_from_indices(data, kept_indices)
        text = self._reconstruct_text(data, kept_indices)
        average_confidence = self._average_confidence(tokens)

        if not tokens:
            return OCRResult(
                text="",
                confidence=0.0,
                tokens=[],
                threshold=self.confidence_threshold,
                language=language,
                source_path=str(source_path) if source_path else None,
                raw_word_count=raw_word_count,
                kept_word_count=0,
                status="low_confidence",
                message="No text met the configured confidence threshold.",
            )

        return OCRResult(
            text=text,
            confidence=average_confidence,
            tokens=tokens,
            threshold=self.confidence_threshold,
            language=language,
            source_path=str(source_path) if source_path else None,
            raw_word_count=raw_word_count,
            kept_word_count=len(tokens),
        )

    def _high_confidence_indices(self, data: dict[str, list[Any]]) -> list[int]:
        kept_indices: list[int] = []
        for index, word in enumerate(data.get("text", [])):
            cleaned_word = word.strip()
            confidence = self._parse_confidence(data.get("conf", [])[index])

            if cleaned_word and confidence >= self.confidence_threshold:
                kept_indices.append(index)

        return kept_indices

    @staticmethod
    def _parse_confidence(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return -1.0

    @staticmethod
    def _tokens_from_indices(data: dict[str, list[Any]], indices: list[int]) -> list[OCRToken]:
        tokens: list[OCRToken] = []
        for index in indices:
            line_number = int(data.get("line_num", [0])[index])
            tokens.append(
                OCRToken(
                    text=data["text"][index].strip(),
                    confidence=float(data["conf"][index]),
                    left=int(data["left"][index]),
                    top=int(data["top"][index]),
                    width=int(data["width"][index]),
                    height=int(data["height"][index]),
                    line_number=line_number,
                )
            )
        return tokens

    @staticmethod
    def _reconstruct_text(data: dict[str, list[Any]], indices: list[int]) -> str:
        lines: dict[tuple[int, int, int, int], list[tuple[int, str]]] = {}

        for index in indices:
            key = (
                int(data.get("page_num", [0])[index]),
                int(data.get("block_num", [0])[index]),
                int(data.get("par_num", [0])[index]),
                int(data.get("line_num", [0])[index]),
            )
            lines.setdefault(key, []).append((int(data["left"][index]), data["text"][index].strip()))

        output_lines = []
        for key in sorted(lines):
            words = [word for _, word in sorted(lines[key], key=lambda item: item[0])]
            output_lines.append(" ".join(words))

        return "\n".join(output_lines)

    @staticmethod
    def _average_confidence(tokens: list[OCRToken]) -> float:
        if not tokens:
            return 0.0
        return sum(token.confidence for token in tokens) / len(tokens)

    def _failed_result(
        self,
        message: str,
        language: str,
        source_path: str | Path | None = None,
    ) -> OCRResult:
        return OCRResult(
            text="",
            confidence=0.0,
            tokens=[],
            threshold=self.confidence_threshold,
            language=language,
            source_path=str(source_path) if source_path else None,
            raw_word_count=0,
            kept_word_count=0,
            status="failed",
            message=message,
        )
