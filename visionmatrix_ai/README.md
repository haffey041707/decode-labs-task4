# Livia AI

Livia AI is a Python-based OCR application for extracting readable text from images. It follows a simple machine perception workflow:

```text
Input Image -> Pre-processing -> OCR Extraction -> Confidence Filtering -> Structured Output
```

## Overview

This project is built for the Project 4 OCR/Text Recognition track. It uses OpenCV for image pre-processing and Tesseract OCR through `pytesseract` for text recognition.

## Features

- JPG, JPEG, and PNG image input
- Browser UI with black glass theme
- Tkinter desktop UI
- Command-line OCR mode
- Grayscale conversion
- Gaussian blur and denoising
- Adaptive thresholding
- Optional deskewing
- Tesseract OCR integration
- 80% default confidence threshold
- TXT, JSON, and CSV output exports
- English and English + Urdu language options
- Optional webcam frame capture in the desktop UI

## Project Structure

```text
visionmatrix_ai/
├── main.py
├── ocr_engine.py
├── output_manager.py
├── preprocess.py
├── ui.py
├── web_app.py
├── assets/
├── outputs/
├── samples/
└── requirements.txt
```

## Setup

Install Python dependencies:

```bash
python3 -m pip install -r visionmatrix_ai/requirements.txt
```

Tesseract OCR is also required. This project can use either:

- A system Tesseract install, such as Homebrew on macOS
- The local project Tesseract environment at `.tesseract-env/bin/tesseract`

System install example:

```bash
brew install tesseract
```

For Urdu OCR support:

```bash
brew install tesseract-lang
```

## Run The Browser UI

```bash
.venv/bin/python -m visionmatrix_ai
```

The app opens locally in the browser. If it does not open automatically, use the URL printed in the terminal, usually:

```text
http://127.0.0.1:5050
```

Keep the terminal running while using the web app.

## Run The Desktop UI

```bash
.venv/bin/python -m visionmatrix_ai --desktop
```

## Run From Terminal

```bash
.venv/bin/python -m visionmatrix_ai samples/example.png --cli --export txt json csv
```

Adjust the confidence threshold:

```bash
.venv/bin/python -m visionmatrix_ai samples/example.png --cli --confidence 85
```

Outputs are saved in:

```text
visionmatrix_ai/outputs/
```

## Validation

The project satisfies the core OCR requirements:

- Uses `pytesseract` for OCR
- Uses OpenCV pre-processing
- Shows grayscale and thresholding stages
- Applies an 80% confidence filter
- Displays extracted OCR text clearly
- Exports structured results

## Limitations

- OCR accuracy may decrease for blurry, low-resolution, tilted, or noisy images.
- The current version supports JPG, JPEG, and PNG image files only.
- Urdu OCR works only when Urdu language data is installed.
- Complex layouts, tables, handwriting, and mixed fonts may not be extracted perfectly.
- The confidence filter may remove valid words if their OCR confidence is below the selected threshold.
