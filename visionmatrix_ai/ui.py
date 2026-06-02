"""Tkinter user interface for VisionMatrix AI."""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from tkinter import END, BooleanVar, DoubleVar, StringVar, Tk, filedialog, messagebox
from tkinter import ttk

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parent.parent
    venv_python = project_root / ".venv" / "bin" / "python"
    python = venv_python if venv_python.exists() else Path(sys.executable)
    os.chdir(project_root)
    os.execv(str(python), [str(python), "-m", "visionmatrix_ai", "--desktop", *sys.argv[1:]])

import cv2
from PIL import Image, ImageTk

from .ocr_engine import OCREngine, OCRResult
from .output_manager import OutputExporter
from .preprocess import ImagePreprocessor, ImageValidationError, PipelineResult


class VisionMatrixApp:
    """Desktop UI for uploading images, running OCR, and exporting results."""

    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("VisionMatrix AI")
        self.root.geometry("1180x760")
        self.root.minsize(980, 680)

        self.colors = {
            "bg": "#101419",
            "panel": "#171d24",
            "panel_alt": "#202833",
            "border": "#314050",
            "text": "#e9eef5",
            "muted": "#9aa8b8",
            "accent": "#16b8a6",
            "accent_dark": "#0f887c",
            "warning": "#e1b94f",
            "danger": "#e86d6d",
        }

        self.image_path: Path | None = None
        self.pipeline_result: PipelineResult | None = None
        self.ocr_result: OCRResult | None = None
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.stage_photos: list[ImageTk.PhotoImage] = []

        self.status_var = StringVar(value="Ready")
        self.confidence_var = StringVar(value="--")
        self.threshold_var = DoubleVar(value=80.0)
        self.threshold_display_var = StringVar(value="80.0%")
        self.language_var = StringVar(value="eng")
        self.deskew_var = BooleanVar(value=True)
        self.threshold_var.trace_add("write", self._sync_threshold_display)

        self.preprocessor = ImagePreprocessor(enable_deskew=True)
        self.exporter = OutputExporter()

        self._configure_style()
        self._build_layout()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("TFrame", background=self.colors["bg"])
        style.configure("Panel.TFrame", background=self.colors["panel"], relief="flat")
        style.configure("Alt.TFrame", background=self.colors["panel_alt"])
        style.configure("TLabel", background=self.colors["bg"], foreground=self.colors["text"], font=("Helvetica", 11))
        style.configure("Muted.TLabel", background=self.colors["panel"], foreground=self.colors["muted"], font=("Helvetica", 10))
        style.configure("Title.TLabel", background=self.colors["bg"], foreground=self.colors["text"], font=("Helvetica", 22, "bold"))
        style.configure("Metric.TLabel", background=self.colors["panel"], foreground=self.colors["accent"], font=("Helvetica", 18, "bold"))
        style.configure("Status.TLabel", background=self.colors["panel_alt"], foreground=self.colors["text"], font=("Helvetica", 10, "bold"))
        style.configure("TButton", font=("Helvetica", 10, "bold"), padding=(14, 9))
        style.map("TButton", background=[("active", self.colors["accent_dark"])])
        style.configure("Accent.TButton", background=self.colors["accent"], foreground="#071111")
        style.configure("Secondary.TButton", background=self.colors["panel_alt"], foreground=self.colors["text"])
        style.configure("TCheckbutton", background=self.colors["panel"], foreground=self.colors["text"])
        style.configure("TCombobox", fieldbackground=self.colors["panel_alt"], background=self.colors["panel_alt"], foreground=self.colors["text"])
        style.configure("TSpinbox", fieldbackground=self.colors["panel_alt"], background=self.colors["panel_alt"], foreground=self.colors["text"])

    def _build_layout(self) -> None:
        self.root.configure(background=self.colors["bg"])

        header = ttk.Frame(self.root, padding=(24, 18, 24, 8))
        header.pack(fill="x")

        title_block = ttk.Frame(header)
        title_block.pack(side="left", fill="x", expand=True)
        ttk.Label(title_block, text="VisionMatrix AI", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            title_block,
            text="Intelligent OCR & Image Recognition System",
            foreground=self.colors["muted"],
            background=self.colors["bg"],
            font=("Helvetica", 11),
        ).pack(anchor="w", pady=(3, 0))

        status_box = ttk.Frame(header, style="Alt.TFrame", padding=(14, 8))
        status_box.pack(side="right")
        ttk.Label(status_box, textvariable=self.status_var, style="Status.TLabel").pack()

        body = ttk.Frame(self.root, padding=(24, 8, 24, 18))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=5)
        body.columnconfigure(1, weight=4)
        body.rowconfigure(0, weight=1)
        body.rowconfigure(1, weight=0)

        left_panel = ttk.Frame(body, style="Panel.TFrame", padding=16)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_panel.rowconfigure(1, weight=1)
        left_panel.columnconfigure(0, weight=1)

        controls = ttk.Frame(left_panel, style="Panel.TFrame")
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for column in range(5):
            controls.columnconfigure(column, weight=1)

        ttk.Button(controls, text="Upload Image", style="Accent.TButton", command=self.upload_image).grid(
            row=0, column=0, sticky="ew", padx=(0, 8)
        )
        ttk.Button(controls, text="Process", style="Secondary.TButton", command=self.process_image).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        ttk.Button(controls, text="Webcam", style="Secondary.TButton", command=self.capture_webcam).grid(
            row=0, column=2, sticky="ew", padx=4
        )
        ttk.Button(controls, text="Save TXT", style="Secondary.TButton", command=lambda: self.save_output("txt")).grid(
            row=0, column=3, sticky="ew", padx=4
        )
        ttk.Button(controls, text="Save JSON", style="Secondary.TButton", command=lambda: self.save_output("json")).grid(
            row=0, column=4, sticky="ew", padx=(4, 0)
        )

        preview_frame = ttk.Frame(left_panel, style="Alt.TFrame", padding=12)
        preview_frame.grid(row=1, column=0, sticky="nsew")
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)

        self.preview_label = ttk.Label(
            preview_frame,
            text="No image selected",
            anchor="center",
            background=self.colors["panel_alt"],
            foreground=self.colors["muted"],
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")

        settings = ttk.Frame(left_panel, style="Panel.TFrame")
        settings.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        for column in range(4):
            settings.columnconfigure(column, weight=1)

        ttk.Label(settings, text="Language", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        language_combo = ttk.Combobox(
            settings,
            textvariable=self.language_var,
            values=("eng", "eng+urd"),
            state="readonly",
            width=12,
        )
        language_combo.grid(row=1, column=0, sticky="ew", padx=(0, 12), pady=(4, 0))

        ttk.Label(settings, text="Confidence", style="Muted.TLabel").grid(row=0, column=1, sticky="w")
        threshold_spinbox = ttk.Spinbox(
            settings,
            from_=80,
            to=100,
            increment=5,
            textvariable=self.threshold_var,
            width=8,
        )
        threshold_spinbox.grid(row=1, column=1, sticky="ew", padx=(0, 12), pady=(4, 0))

        ttk.Checkbutton(settings, text="Deskew", variable=self.deskew_var).grid(row=1, column=2, sticky="w", pady=(4, 0))
        ttk.Button(settings, text="Save CSV", style="Secondary.TButton", command=lambda: self.save_output("csv")).grid(
            row=1, column=3, sticky="ew", pady=(4, 0)
        )

        right_panel = ttk.Frame(body, style="Panel.TFrame", padding=16)
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        right_panel.rowconfigure(2, weight=1)
        right_panel.columnconfigure(0, weight=1)

        metrics = ttk.Frame(right_panel, style="Panel.TFrame")
        metrics.grid(row=0, column=0, sticky="ew")
        metrics.columnconfigure(0, weight=1)
        metrics.columnconfigure(1, weight=1)

        confidence_panel = ttk.Frame(metrics, style="Alt.TFrame", padding=12)
        confidence_panel.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ttk.Label(confidence_panel, text="Confidence", background=self.colors["panel_alt"], foreground=self.colors["muted"]).pack(anchor="w")
        ttk.Label(confidence_panel, textvariable=self.confidence_var, background=self.colors["panel_alt"], foreground=self.colors["accent"], font=("Helvetica", 18, "bold")).pack(anchor="w")

        threshold_panel = ttk.Frame(metrics, style="Alt.TFrame", padding=12)
        threshold_panel.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(threshold_panel, text="Threshold", background=self.colors["panel_alt"], foreground=self.colors["muted"]).pack(anchor="w")
        ttk.Label(threshold_panel, textvariable=self.threshold_display_var, background=self.colors["panel_alt"], foreground=self.colors["text"], font=("Helvetica", 18, "bold")).pack(anchor="w")

        ttk.Label(right_panel, text="OCR Output", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(18, 6))
        self.output_text = self._build_text_area(right_panel)
        self.output_text.grid(row=2, column=0, sticky="nsew")

        workflow_panel = ttk.Frame(body, style="Panel.TFrame", padding=16)
        workflow_panel.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(18, 0))
        workflow_panel.columnconfigure((0, 1, 2, 3), weight=1)

        self.workflow_frame = workflow_panel
        self._render_empty_workflow()

    def _build_text_area(self, parent: ttk.Frame):
        from tkinter import Text

        text_area = Text(
            parent,
            bg=self.colors["panel_alt"],
            fg=self.colors["text"],
            insertbackground=self.colors["text"],
            relief="flat",
            wrap="word",
            padx=14,
            pady=14,
            font=("Menlo", 12),
        )
        text_area.insert("1.0", "Extracted text will appear here.")
        text_area.configure(state="disabled")
        return text_area

    def upload_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
            ],
        )
        if not file_path:
            return

        try:
            self.image_path = Path(file_path)
            self.preprocessor.validate_image_path(self.image_path)
            self._show_preview(self.image_path)
            self.pipeline_result = None
            self.ocr_result = None
            self.confidence_var.set("--")
            self._set_output("Image loaded. Press Process to run OCR.")
            self.status_var.set("Image loaded")
            self._render_empty_workflow()
        except ImageValidationError as exc:
            self.status_var.set("Image error")
            messagebox.showerror("Image Error", str(exc))

    def capture_webcam(self) -> None:
        self.status_var.set("Opening webcam")
        self.root.update_idletasks()

        capture = cv2.VideoCapture(0)
        success, frame = capture.read()
        capture.release()

        if not success:
            self.status_var.set("Webcam failed")
            messagebox.showerror("Webcam Error", "Could not capture an image from the webcam.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.exporter.output_dir / f"webcam_capture_{timestamp}.png"
        cv2.imwrite(str(output_path), frame)
        self.image_path = output_path
        self._show_preview(output_path)
        self.pipeline_result = None
        self.ocr_result = None
        self.confidence_var.set("--")
        self._set_output("Webcam frame captured. Press Process to run OCR.")
        self.status_var.set("Webcam frame ready")

    def process_image(self) -> None:
        if self.image_path is None:
            messagebox.showwarning("Missing Image", "Select an image before processing.")
            return

        try:
            self.status_var.set("Processing")
            self.root.update_idletasks()

            self.preprocessor = ImagePreprocessor(enable_deskew=self.deskew_var.get())
            self.pipeline_result = self.preprocessor.run(self.image_path)
            self._render_workflow(self.pipeline_result)

            engine = OCREngine(confidence_threshold=float(self.threshold_var.get()))
            self.ocr_result = engine.recognize(
                self.pipeline_result.ocr_ready,
                language=self.language_var.get(),
                source_path=self.image_path,
            )

            self._render_ocr_result(self.ocr_result)
        except ImageValidationError as exc:
            self.status_var.set("Image error")
            messagebox.showerror("Image Error", str(exc))
        except Exception as exc:  # pragma: no cover - UI safety net.
            self.status_var.set("Processing failed")
            messagebox.showerror("Processing Error", str(exc))

    def save_output(self, output_format: str) -> None:
        if self.ocr_result is None:
            messagebox.showwarning("No OCR Result", "Process an image before saving.")
            return

        try:
            if output_format == "txt":
                path = self.exporter.save_txt(self.ocr_result)
            elif output_format == "json":
                path = self.exporter.save_json(self.ocr_result)
            elif output_format == "csv":
                path = self.exporter.save_csv(self.ocr_result)
            else:
                raise ValueError(f"Unsupported output format: {output_format}")

            self.status_var.set(f"Saved {output_format.upper()}")
            messagebox.showinfo("Output Saved", f"Saved to:\n{path}")
        except Exception as exc:
            self.status_var.set("Save failed")
            messagebox.showerror("Save Error", str(exc))

    def _render_ocr_result(self, result: OCRResult) -> None:
        if result.status == "success":
            self.status_var.set("OCR complete")
            self.confidence_var.set(f"{result.confidence:.1f}%")
            self._set_output(result.text)
        elif result.status == "low_confidence":
            self.status_var.set("Low confidence")
            self.confidence_var.set("0.0%")
            self._set_output(result.message)
        else:
            self.status_var.set("OCR failed")
            self.confidence_var.set("0.0%")
            self._set_output(result.message)

    def _show_preview(self, image_path: Path) -> None:
        image = Image.open(image_path)
        image.thumbnail((680, 430))
        self.preview_photo = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self.preview_photo, text="")

    def _render_empty_workflow(self) -> None:
        for widget in self.workflow_frame.winfo_children():
            widget.destroy()

        for index, label in enumerate(("Input Image", "Grayscale", "Thresholding", "Final Output")):
            frame = ttk.Frame(self.workflow_frame, style="Alt.TFrame", padding=10)
            frame.grid(row=0, column=index, sticky="ew", padx=6)
            ttk.Label(frame, text=label, background=self.colors["panel_alt"], foreground=self.colors["muted"]).pack()
            ttk.Label(frame, text="--", background=self.colors["panel_alt"], foreground=self.colors["muted"], font=("Helvetica", 20, "bold")).pack(pady=(10, 0))

    def _render_workflow(self, pipeline: PipelineResult) -> None:
        for widget in self.workflow_frame.winfo_children():
            widget.destroy()

        self.stage_photos = []
        for index, stage in enumerate(pipeline.stages):
            frame = ttk.Frame(self.workflow_frame, style="Alt.TFrame", padding=10)
            frame.grid(row=0, column=index, sticky="ew", padx=6)

            photo = self._cv_image_to_photo(stage.image, size=(210, 110))
            self.stage_photos.append(photo)

            ttk.Label(frame, image=photo, background=self.colors["panel_alt"]).pack()
            ttk.Label(frame, text=stage.name, background=self.colors["panel_alt"], foreground=self.colors["text"]).pack(pady=(8, 0))

    def _cv_image_to_photo(self, image, size: tuple[int, int]) -> ImageTk.PhotoImage:
        if len(image.shape) == 2:
            pil_image = Image.fromarray(image)
        else:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)

        pil_image.thumbnail(size)
        return ImageTk.PhotoImage(pil_image)

    def _set_output(self, text: str) -> None:
        self.output_text.configure(state="normal")
        self.output_text.delete("1.0", END)
        self.output_text.insert("1.0", text or "[No high-confidence text detected]")
        self.output_text.configure(state="disabled")

    def _sync_threshold_display(self, *_args) -> None:
        try:
            value = max(80.0, float(self.threshold_var.get()))
        except Exception:
            value = 80.0
        self.threshold_display_var.set(f"{value:.1f}%")


def launch_app() -> None:
    root = Tk()
    VisionMatrixApp(root)
    root.after(100, lambda: bring_to_front(root))
    root.after(500, lambda: raise_window(root))
    root.after(1200, lambda: raise_window(root))
    root.after(2500, lambda: raise_window(root))
    root.mainloop()


def bring_to_front(root: Tk) -> None:
    """Make the Tk window visible and active on macOS/VS Code launches."""

    raise_window(root)

    if os.name != "posix":
        return

    commands = (
        ["open", "-a", "Python"],
        [
            "osascript",
            "-e",
            f'tell application "System Events" to set frontmost of first process whose unix id is {os.getpid()} to true',
        ],
    )

    for command in commands:
        try:
            subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            continue


def raise_window(root: Tk) -> None:
    root.deiconify()
    root.update_idletasks()
    root.attributes("-topmost", True)
    root.lift()
    root.focus_force()
    root.after(3000, lambda: root.attributes("-topmost", False))
