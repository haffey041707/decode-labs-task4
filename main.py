"""VS Code-friendly launcher for VisionMatrix AI.

Open this file and use "Run Python File in Terminal".
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime
import os
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
RUN_LOG = PROJECT_ROOT / "visionmatrix_ai" / "outputs" / "last_run.log"


def write_run_marker(message: str) -> None:
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with RUN_LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def reveal_vscode_terminal() -> None:
    """Force VS Code's integrated terminal panel to open on macOS."""

    if sys.platform != "darwin":
        return

    script = """
    tell application "Visual Studio Code 4" to activate
    delay 0.1
    tell application "System Events"
      if exists process "Electron" then
        tell process "Electron"
          click menu item "Terminal" of menu "View" of menu bar 1
        end tell
      else if exists process "Code" then
        tell process "Code"
          click menu item "Terminal" of menu "View" of menu bar 1
        end tell
      end if
    end tell
    """
    try:
        subprocess.Popen(
            ["osascript", "-e", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        pass


def main() -> int:
    write_run_marker(f"Launcher started with {sys.executable}")
    reveal_vscode_terminal()

    if VENV_PYTHON.exists() and Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        write_run_marker(f"Relaunching with project venv: {VENV_PYTHON}")
        os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), "-m", "visionmatrix_ai", *sys.argv[1:]])

    from visionmatrix_ai.main import main as app_main

    return app_main()


if __name__ == "__main__":
    raise SystemExit(main())
