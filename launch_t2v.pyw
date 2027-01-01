import html
import os
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque

import webview


ROOT = (os.path.dirname(sys.executable)
        if getattr(sys, "frozen", False) else
        os.path.dirname(os.path.abspath(__file__)))
PYTHON = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
APP = os.path.join(ROOT, "gradio", "t2v_1.3B_singleGPU.py")
LIGHTWEIGHT_APP = os.path.join(ROOT, "gradio", "t2v_lightweight.py")
CHECKPOINT = os.path.join(ROOT, "Wan2.1-T2V-1.3B")
URL = "http://127.0.0.1:7860/"
MIN_VRAM_MB = 8192
START_PAGE = """
<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wan2.1 Text-to-Video</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center;
    background: #10131b; color: #f4f6fb; font: 16px "Segoe UI", sans-serif; }
  main { max-width: 560px; padding: 32px; text-align: center; }
  h1 { font-size: 28px; }
  p { color: #b8c0d4; line-height: 1.6; }
  .spinner { width: 34px; height: 34px; margin: 24px auto;
    border: 3px solid #36415b; border-top-color: #83aaff;
    border-radius: 50%; animation: spin 1s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
</style>
<main><h1>Wan2.1 Text-to-Video</h1><div class="spinner"></div>
<p id="status">Starting the local video engine…</p>
<p>First startup can take several minutes while the model loads.</p></main>
</html>
"""


def message_page(title, message, details=""):
    return """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>body{background:#10131b;color:#f4f6fb;font:16px 'Segoe UI',sans-serif;
    margin:0;padding:48px;line-height:1.6}main{max-width:760px;margin:auto}
    p,pre{color:#b8c0d4}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
    <main><h1>{}</h1><p>{}</p><pre>{}</pre></main></html>""".format(
        html.escape(title), html.escape(message), html.escape(details))


class WanApp:
    def __init__(self):
        self.process = None
        self.output = deque(maxlen=40)
        self.window = webview.create_window(
            "Wan2.1 Text-to-Video",
            html=START_PAGE,
            width=1280,
            height=900,
            min_size=(960, 680),
            text_select=True,
        )
        self.window.events.closing += self.on_close

    def server_ready(self):
        try:
            with urllib.request.urlopen(URL, timeout=2) as response:
                return response.status == 200
        except OSError:
            return False

    def gpu_info(self):
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            name, memory = result.stdout.splitlines()[0].rsplit(",", 1)
            return name.strip(), int(memory.strip())
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            return None

    def start_backend(self):
        if self.server_ready():
            self.window.load_url(URL)
            return

        if "--wait" in sys.argv:
            self.wait_for_server()
            return

        gpu = self.gpu_info()
        if gpu is None:
            self.window.load_html(
                message_page(
                    "No NVIDIA GPU detected",
                    "This app's local video models require an NVIDIA CUDA GPU.",
                ))
            return

        lightweight = gpu[1] < MIN_VRAM_MB
        backend = LIGHTWEIGHT_APP if lightweight else APP
        missing = [path for path in (PYTHON, backend) if not os.path.exists(path)]
        if not lightweight and not os.path.exists(CHECKPOINT):
            missing.append(CHECKPOINT)
        if missing:
            self.window.load_html(
                message_page(
                    "Setup files are missing",
                    "The app needs its Python environment, backend, and model "
                    "files next to Wan2.1-T2V.exe.",
                    "\n".join(missing),
                ))
            return

        if lightweight:
            self.window.load_html(
                START_PAGE.replace(
                    "Starting the local video engine…",
                    "Starting the low-memory video engine…").replace(
                        "First startup can take several minutes while the "
                        "model loads.",
                        "Enter a prompt to download the compact model and "
                        "generate a short clip.",
                    ))

        command = [
            PYTHON,
            backend,
        ]
        if not lightweight:
            command.extend([
                "--ckpt_dir", CHECKPOINT,
                "--prompt_extend_method", "none",
            ])
        try:
            self.process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        except OSError as error:
            self.window.load_html(
                message_page("Could not start the video engine", str(error)))
            return

        threading.Thread(target=self.read_output, daemon=True).start()
        self.wait_for_server()

    def wait_for_server(self):
        for _ in range(1200):
            if self.server_ready():
                self.window.load_url(URL)
                return
            if self.process is not None and self.process.poll() is not None:
                self.window.load_html(
                    message_page(
                        "The video engine stopped",
                        "Check that the model files are complete and that "
                        "the PC has enough available memory.",
                        "".join(self.output),
                    ))
                return
            time.sleep(1)

        self.window.load_html(
            message_page(
                "The video engine is taking longer than expected",
                "Leave the app open while the first model load finishes. "
                "You can close and reopen the app to try again.",
                "".join(self.output),
            ))

    def read_output(self):
        if self.process is None or self.process.stdout is None:
            return
        for line in self.process.stdout:
            self.output.append(line)

    def on_close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()


if __name__ == "__main__":
    app = WanApp()
    webview.start(app.start_backend, gui="edgechromium")
