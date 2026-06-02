"""Browser UI for VisionMatrix AI."""

from __future__ import annotations

from pathlib import Path
import os
import socket
import subprocess
import sys
import threading
import uuid
import webbrowser

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parent.parent
    venv_python = project_root / ".venv" / "bin" / "python"
    python = venv_python if venv_python.exists() else Path(sys.executable)
    os.chdir(project_root)
    os.execv(str(python), [str(python), "-m", "visionmatrix_ai", *sys.argv[1:]])

import cv2
from flask import Flask, render_template_string, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from .ocr_engine import OCREngine, find_tesseract_cmd
from .output_manager import OutputExporter
from .preprocess import ImagePreprocessor, ImageValidationError, SUPPORTED_FORMATS


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
STAGE_DIR = OUTPUT_DIR / "stages"


PAGE_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Livia AI</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #05070a;
      --panel: rgba(12, 16, 22, 0.72);
      --panel-2: rgba(22, 28, 38, 0.7);
      --panel-3: rgba(31, 39, 51, 0.76);
      --text: #f4f7fb;
      --muted: #aab6c3;
      --accent: #2563eb;
      --accent-2: #1d4ed8;
      --accent-3: #93c5fd;
      --border: rgba(255, 255, 255, 0.14);
      --danger: #ff7a7a;
      --shadow: rgba(0, 0, 0, 0.38);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background:
        linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01)),
        linear-gradient(45deg, #05070a 0%, #101620 46%, #080b10 100%);
      color: var(--text);
      min-height: 100vh;
      overflow-x: hidden;
    }
    main {
      width: min(1180px, calc(100vw - 36px));
      margin: 24px auto;
      position: relative;
      z-index: 1;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 18px;
    }
    h1 {
      margin: 0 0 4px;
      font-size: 32px;
      letter-spacing: 0;
      color: #f8fbff;
      text-shadow: 0 1px 18px rgba(37, 99, 235, 0.2);
    }
    .subtitle { color: var(--muted); }
    .status {
      padding: 12px 16px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      font-weight: 700;
      border-radius: 8px;
      color: #f4f7fb;
      box-shadow: 0 16px 34px var(--shadow), inset 0 1px 0 rgba(255,255,255,0.16);
      backdrop-filter: blur(18px) saturate(145%);
    }
    .notice {
      margin-bottom: 18px;
      padding: 12px 16px;
      color: #fee2e2;
      background: rgba(127, 29, 29, 0.44);
      border: 1px solid rgba(248, 113, 113, 0.38);
      border-radius: 8px;
      box-shadow: 0 14px 32px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255,255,255,0.12);
      backdrop-filter: blur(16px) saturate(145%);
      font-weight: 750;
    }
    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 18px;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px;
      box-shadow: 0 22px 50px var(--shadow), inset 0 1px 0 rgba(255,255,255,0.12);
      backdrop-filter: blur(18px) saturate(145%);
      position: relative;
      overflow: hidden;
    }
    section::before {
      content: "";
      position: absolute;
      inset: 0;
      pointer-events: none;
      background: linear-gradient(135deg, rgba(255,255,255,0.12), rgba(255,255,255,0.03) 42%, rgba(37,99,235,0.08));
    }
    label {
      display: block;
      margin-bottom: 8px;
      color: var(--muted);
      font-weight: 700;
      font-size: 14px;
    }
    input, select, button, textarea {
      font: inherit;
      border: 1px solid var(--border);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 8px;
      transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    }
    input[type="file"] {
      width: 100%;
      padding: 12px;
    }
    input:focus, select:focus, textarea:focus {
      outline: none;
      border-color: rgba(37, 99, 235, 0.72);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16);
    }
    .controls {
      display: grid;
      grid-template-columns: 1fr 150px 150px;
      gap: 12px;
      margin-top: 14px;
    }
    button {
      padding: 12px 16px;
      cursor: pointer;
      font-weight: 800;
      color: #ffffff;
      background: rgba(37, 99, 235, 0.78);
      border-color: rgba(255, 255, 255, 0.7);
      box-shadow: 0 14px 28px rgba(37, 99, 235, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.42);
      backdrop-filter: blur(16px) saturate(150%);
    }
    button:hover {
      background: rgba(29, 78, 216, 0.86);
      box-shadow: 0 16px 30px rgba(37, 99, 235, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.5);
    }
    .primary {
      background:
        linear-gradient(135deg, rgba(255,255,255,0.34), transparent 42%),
        linear-gradient(135deg, #2563eb, #1d4ed8);
      color: #ffffff;
      border-color: rgba(255,255,255,0.78);
    }
    .preview {
      min-height: 330px;
      display: grid;
      place-items: center;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      margin-top: 16px;
      backdrop-filter: blur(14px) saturate(135%);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.14);
    }
    .preview img, .stage img {
      max-width: 100%;
      max-height: 330px;
      object-fit: contain;
      display: block;
    }
    .metrics {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      margin-bottom: 16px;
    }
    .metric {
      background: var(--panel-2);
      padding: 16px;
      border: 1px solid var(--border);
      border-radius: 8px;
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.12);
    }
    .metric strong {
      display: block;
      margin-top: 8px;
      font-size: 28px;
      color: #93c5fd;
    }
    textarea {
      width: 100%;
      min-height: 382px;
      resize: vertical;
      padding: 16px;
      line-height: 1.55;
      font-family: Menlo, Consolas, monospace;
      background: rgba(8, 12, 18, 0.74);
    }
    .workflow {
      margin-top: 18px;
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 14px;
    }
    .stage {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 8px;
      min-height: 170px;
      padding: 12px;
      display: grid;
      gap: 10px;
      align-content: start;
      backdrop-filter: blur(14px) saturate(135%);
      box-shadow: 0 14px 32px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255,255,255,0.12);
    }
    .stage-title {
      color: var(--muted);
      font-weight: 800;
      text-align: center;
    }
    .downloads {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 14px;
    }
    .downloads a {
      color: #ffffff;
      background:
        linear-gradient(135deg, rgba(255,255,255,0.32), transparent 42%),
        linear-gradient(135deg, #2563eb, #1d4ed8);
      padding: 10px 12px;
      text-decoration: none;
      font-weight: 800;
      border-radius: 8px;
      border: 1px solid rgba(255,255,255,0.78);
      box-shadow: 0 12px 24px rgba(37, 99, 235, 0.2), inset 0 1px 0 rgba(255,255,255,0.42);
      backdrop-filter: blur(16px) saturate(150%);
      transition: box-shadow 0.2s ease, background 0.2s ease;
    }
    .downloads a:hover {
      background:
        linear-gradient(135deg, rgba(255,255,255,0.36), transparent 42%),
        linear-gradient(135deg, #1d4ed8, #1e40af);
      box-shadow: 0 16px 30px rgba(37, 99, 235, 0.26), inset 0 1px 0 rgba(255,255,255,0.5);
    }
    .error {
      color: var(--danger);
      font-weight: 800;
      margin-top: 12px;
    }
    @media (max-width: 900px) {
      .grid, .workflow, .controls { grid-template-columns: 1fr; }
    }
    @media (prefers-reduced-motion: reduce) {
      input, select, button, textarea, .downloads a { transition: none; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Livia AI</h1>
        <div class="subtitle">VisionMatrix OCR Studio</div>
      </div>
    </header>

    {% if notice %}
      <div class="notice">{{ notice }}</div>
    {% endif %}

    <form action="{{ url_for('process_image') }}" method="post" enctype="multipart/form-data">
      <div class="grid">
        <section>
          <label for="image">Upload Image</label>
          <input id="image" name="image" type="file" accept=".jpg,.jpeg,.png" required>
          <div class="controls">
            <button class="primary" type="submit">Process Image</button>
            <select name="language" aria-label="Language">
              <option value="eng">English</option>
              <option value="eng+urd">English + Urdu</option>
            </select>
            <input name="confidence" type="number" min="80" max="100" step="5" value="80" aria-label="Confidence">
          </div>
          {% if error %}<div class="error">{{ error }}</div>{% endif %}
          <div class="preview">
            {% if image_url %}
              <img src="{{ image_url }}" alt="Uploaded image preview">
            {% else %}
              <span class="subtitle">No image selected</span>
            {% endif %}
          </div>
        </section>

        <section>
          <div class="metrics">
            <div class="metric"><span>Confidence</span><strong>{{ confidence }}</strong></div>
            <div class="metric"><span>Threshold</span><strong>{{ threshold }}</strong></div>
          </div>
          <label for="output">OCR Output</label>
          <textarea id="output" readonly>{{ text }}</textarea>
          {% if downloads %}
            <div class="downloads">
              {% for label, href in downloads %}
                <a href="{{ href }}">Download {{ label }}</a>
              {% endfor %}
            </div>
          {% endif %}
        </section>
      </div>
    </form>

    <div class="workflow">
      {% for stage in stages %}
        <div class="stage">
          <div class="stage-title">{{ stage.name }}</div>
          {% if stage.url %}
            <img src="{{ stage.url }}" alt="{{ stage.name }}">
          {% else %}
            <span class="subtitle">--</span>
          {% endif %}
        </div>
      {% endfor %}
    </div>
  </main>
</body>
</html>
"""


def create_app() -> Flask:
    app = Flask(__name__)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def index():
        return render_page(status=startup_status(), notice=dependency_notice())

    @app.post("/process")
    def process_image():
        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            return render_page(status="Image error", error="Choose an image before processing.")

        suffix = Path(uploaded_file.filename).suffix.lower()
        if suffix not in SUPPORTED_FORMATS:
            return render_page(status="Image error", error="Use a JPG, JPEG, or PNG image.")

        run_id = uuid.uuid4().hex
        filename = f"{run_id}_{secure_filename(uploaded_file.filename)}"
        image_path = UPLOAD_DIR / filename
        uploaded_file.save(image_path)

        try:
            confidence = max(80.0, float(request.form.get("confidence", 80)))
            language = request.form.get("language", "eng")

            preprocessor = ImagePreprocessor(enable_deskew=True)
            pipeline = preprocessor.run(image_path)
            result = OCREngine(confidence_threshold=confidence).recognize(
                pipeline.ocr_ready,
                language=language,
                source_path=image_path,
            )

            stage_urls = save_stage_images(run_id, pipeline.stages)
            saved = OutputExporter().save_many(result, ["txt", "json", "csv"])
            downloads = [
                (output_format.upper(), url_for("serve_output", filename=path.name))
                for output_format, path in saved.items()
            ]

            return render_page(
                status="OCR complete" if result.status == "success" else result.status.replace("_", " ").title(),
                image_url=url_for("serve_upload", filename=filename),
                confidence=f"{result.confidence:.1f}%",
                threshold=f"{result.threshold:.1f}%",
                text=result.text or result.message,
                stages=stage_urls,
                downloads=downloads,
            )
        except ImageValidationError as exc:
            return render_page(
                status="Image error",
                error=str(exc),
                image_url=url_for("serve_upload", filename=filename),
            )
        except Exception as exc:
            return render_page(
                status="Processing failed",
                error=str(exc),
                image_url=url_for("serve_upload", filename=filename),
            )

    @app.get("/outputs/<path:filename>")
    def serve_output(filename: str):
        return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)

    @app.get("/uploads/<path:filename>")
    def serve_upload(filename: str):
        return send_from_directory(UPLOAD_DIR, filename)

    @app.get("/stages/<path:filename>")
    def serve_stage(filename: str):
        return send_from_directory(STAGE_DIR, filename)

    return app


def render_page(
    status: str,
    error: str = "",
    notice: str = "",
    image_url: str = "",
    confidence: str = "--",
    threshold: str = "80.0%",
    text: str = "Extracted text will appear here.",
    stages: list[dict[str, str]] | None = None,
    downloads: list[tuple[str, str]] | None = None,
):
    if not notice:
        notice = dependency_notice()
    if stages is None:
        stages = [{"name": name, "url": ""} for name in ("Input Image", "Grayscale", "Thresholding", "Final Output")]
    return render_template_string(
        PAGE_TEMPLATE,
        status=status,
        error=error,
        notice=notice,
        image_url=image_url,
        confidence=confidence,
        threshold=threshold,
        text=text,
        stages=stages,
        downloads=downloads or [],
    )


def save_stage_images(run_id: str, stages) -> list[dict[str, str]]:
    stage_urls = []
    for index, stage in enumerate(stages):
        stage_filename = f"{run_id}_{index}_{stage.name.lower().replace(' ', '_')}.png"
        stage_path = STAGE_DIR / stage_filename
        cv2.imwrite(str(stage_path), stage.image)
        stage_urls.append({"name": stage.name, "url": url_for("serve_stage", filename=stage_filename)})
    return stage_urls


def find_available_port(start_port: int = 5050) -> int:
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def launch_web_app(open_browser: bool = True) -> None:
    app = create_app()
    port = find_available_port()
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        threading.Timer(0.8, lambda: open_url(url)).start()
    print(f"Livia AI is running at {url}", flush=True)
    notice = dependency_notice()
    if notice:
        print(f"Notice: {notice}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


def open_url(url: str) -> None:
    if os.name == "posix":
        try:
            subprocess.run(["open", url], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except (OSError, subprocess.CalledProcessError):
            pass
    webbrowser.open(url)


def tesseract_available() -> bool:
    return find_tesseract_cmd() is not None


def startup_status() -> str:
    return "Ready" if tesseract_available() else "OCR setup needed"


def dependency_notice() -> str:
    if tesseract_available():
        return ""
    return "Tesseract OCR is not installed or not on PATH. Install it before OCR extraction."
