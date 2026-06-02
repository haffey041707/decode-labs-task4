"""Structured OCR output writers for VisionMatrix AI."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .ocr_engine import OCRResult


class OutputExporter:
    """Writes OCR results to TXT, JSON, and CSV formats."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        default_dir = Path(__file__).resolve().parent / "outputs"
        self.output_dir = Path(output_dir) if output_dir else default_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_txt(self, result: OCRResult) -> Path:
        path = self._build_path(result, "txt")
        with path.open("w", encoding="utf-8") as file:
            file.write("VisionMatrix AI OCR Result\n")
            file.write("==========================\n\n")
            file.write(f"Status: {result.status}\n")
            file.write(f"Message: {result.message}\n")
            file.write(f"Language: {result.language}\n")
            file.write(f"Average Confidence: {result.confidence:.2f}%\n")
            file.write(f"Confidence Threshold: {result.threshold:.2f}%\n")
            file.write(f"High Confidence Words: {result.kept_word_count}/{result.raw_word_count}\n\n")
            file.write("Extracted Text\n")
            file.write("--------------\n")
            file.write(result.text or "[No high-confidence text detected]")
            file.write("\n")
        return path

    def save_json(self, result: OCRResult) -> Path:
        path = self._build_path(result, "json")
        with path.open("w", encoding="utf-8") as file:
            json.dump(result.to_dict(), file, indent=2, ensure_ascii=False)
        return path

    def save_csv(self, result: OCRResult) -> Path:
        path = self._build_path(result, "csv")
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["text", "confidence", "left", "top", "width", "height", "line_number"])
            for token in result.tokens:
                writer.writerow(
                    [
                        token.text,
                        f"{token.confidence:.2f}",
                        token.left,
                        token.top,
                        token.width,
                        token.height,
                        token.line_number,
                    ]
                )
        return path

    def save_many(self, result: OCRResult, formats: list[str]) -> dict[str, Path]:
        saved: dict[str, Path] = {}
        for output_format in formats:
            normalized = output_format.lower()
            if normalized == "txt":
                saved[normalized] = self.save_txt(result)
            elif normalized == "json":
                saved[normalized] = self.save_json(result)
            elif normalized == "csv":
                saved[normalized] = self.save_csv(result)
            else:
                raise ValueError(f"Unsupported output format: {output_format}")
        return saved

    def _build_path(self, result: OCRResult, extension: str) -> Path:
        stem = "ocr_result"
        if result.source_path:
            stem = Path(result.source_path).stem

        timestamp = result.created_at.replace(":", "-").replace("+", "_").split(".")[0]
        return self.output_dir / f"{stem}_{timestamp}.{extension}"
