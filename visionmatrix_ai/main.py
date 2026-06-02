"""Entry point for VisionMatrix AI."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))


def dependency_message(exc: ModuleNotFoundError) -> str:
    missing_name = exc.name or "a required package"
    return (
        f"Missing dependency: {missing_name}. "
        "Install dependencies with: python3 -m pip install -r visionmatrix_ai/requirements.txt"
    )


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def relaunch_with_project_venv() -> None:
    """Prefer the local virtual environment when users run system python3."""

    if os.environ.get("VISIONMATRIX_SKIP_VENV_RELAUNCH"):
        return

    venv_python = project_root() / ".venv" / "bin" / "python"
    if not venv_python.exists():
        return

    current_python = Path(sys.executable)
    if current_python == venv_python or sys.prefix == str(project_root() / ".venv"):
        return

    os.environ["VISIONMATRIX_SKIP_VENV_RELAUNCH"] = "1"
    os.execv(str(venv_python), [str(venv_python), *sys.argv])


def load_cli_dependencies():
    from visionmatrix_ai.ocr_engine import OCREngine
    from visionmatrix_ai.output_manager import OutputExporter
    from visionmatrix_ai.preprocess import ImagePreprocessor, ImageValidationError

    return OCREngine, OutputExporter, ImagePreprocessor, ImageValidationError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VisionMatrix AI OCR and image recognition system.")
    parser.add_argument("image", nargs="?", help="Image path for CLI OCR processing.")
    parser.add_argument("--cli", action="store_true", help="Run in terminal mode instead of opening the UI.")
    parser.add_argument("--desktop", action="store_true", help="Open the Tkinter desktop UI instead of the browser UI.")
    parser.add_argument("--no-browser", action="store_true", help="Start the browser UI server without opening a browser tab.")
    parser.add_argument("--confidence", type=float, default=80.0, help="Minimum OCR confidence threshold.")
    parser.add_argument("--lang", default="eng", help="Tesseract language code, for example eng or eng+urd.")
    parser.add_argument("--export", nargs="*", default=["txt", "json"], choices=["txt", "json", "csv"], help="Output formats.")
    parser.add_argument("--output-dir", default=None, help="Directory for exported OCR results.")
    parser.add_argument("--no-deskew", action="store_true", help="Disable automatic deskew preprocessing.")
    return parser


def run_cli(args: argparse.Namespace) -> int:
    if not args.image:
        print("CLI mode requires an image path.")
        return 2

    try:
        OCREngine, OutputExporter, ImagePreprocessor, ImageValidationError = load_cli_dependencies()
    except ModuleNotFoundError as exc:
        print(dependency_message(exc))
        return 1

    try:
        preprocessor = ImagePreprocessor(enable_deskew=not args.no_deskew)
        pipeline = preprocessor.run(args.image)

        engine = OCREngine(confidence_threshold=args.confidence)
        result = engine.recognize(pipeline.ocr_ready, language=args.lang, source_path=pipeline.source_path)

        print("VisionMatrix AI OCR Result")
        print("==========================")
        print(f"Status: {result.status}")
        print(f"Message: {result.message}")
        print(f"Average confidence: {result.confidence:.2f}%")
        print(f"High-confidence words: {result.kept_word_count}/{result.raw_word_count}")
        print()
        print(result.text or "[No high-confidence text detected]")

        if args.export:
            exporter = OutputExporter(args.output_dir)
            saved = exporter.save_many(result, args.export)
            print()
            for output_format, path in saved.items():
                print(f"Saved {output_format.upper()}: {path}")

        return 0 if result.status in {"success", "low_confidence"} else 1
    except ImageValidationError as exc:
        print(f"Image error: {exc}")
        return 2
    except Exception as exc:
        print(f"Processing error: {exc}")
        return 1


def main() -> int:
    relaunch_with_project_venv()

    parser = build_parser()
    args = parser.parse_args()

    if args.cli or args.image:
        return run_cli(args)

    try:
        if args.desktop:
            from visionmatrix_ai.ui import launch_app

            launch_app()
        else:
            from visionmatrix_ai.web_app import launch_web_app

            launch_web_app(open_browser=not args.no_browser)
    except ModuleNotFoundError as exc:
        print(dependency_message(exc))
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
