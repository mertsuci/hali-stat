"""Local web app. Run: python app/server.py  then open http://127.0.0.1:8000"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "halistat"))

import highlight

WEB = ROOT / "app" / "web"
DEMO = ROOT / "demo"
DATA = ROOT / "app_data"  # uploads and made videos, not in git
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json", ".jpg": "image/jpeg",
         ".mp4": "video/mp4"}
LIMIT_BYTES, LIMIT_SECONDS = 500_000_000, 180
JOBS: dict[str, dict] = {}
RENDER = threading.Lock()


def folder(match: str) -> Path | None:
    if match == "demo":
        return DEMO
    if re.fullmatch(r"[0-9a-f]{12}", match):
        return DATA / "uploads" / match
    return None


def analyse(job: str, video: Path) -> None:
    state = JOBS[job]
    with subprocess.Popen([sys.executable, str(ROOT / "halistat" / "analyze.py"), str(video),
                           "--out", str(video.parent)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as run:
        for line in run.stdout:
            print(line, end="", flush=True)
            if line.startswith("STEP "):
                state["step"] = line[5:].strip()
    state["done"] = True
    if run.returncode:
        state["error"] = "Analiz tamamlanamadı. Ayrıntılar sunucu penceresinde."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass

    def local(self) -> bool:
        """Only this computer's own page: guards against other sites and DNS rebinding."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or urlsplit(origin).netloc in hosts)

    def send_json(self, data, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path) -> None:
        if not path.is_file():
            return self.send_json({"error": "Bulunamadı"}, 404)
        size = path.stat().st_size
        first, last = 0, size - 1
        asked = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if asked and any(asked.groups()):
            a, b = asked.groups()
            if a:
                first, last = int(a), min(int(b) if b else last, last)
            else:
                first = max(0, size - int(b))
            if first > last:
                return self.send_json({"error": "Geçersiz aralık"}, 416)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        self.end_headers()
        with open(path, "rb") as handle:
            handle.seek(first)
            left = last - first + 1
            while left and (block := handle.read(min(left, 1 << 16))):
                self.wfile.write(block)
                left -= len(block)

    def do_GET(self) -> None:
        if not self.local():
            return self.send_json({"error": "Yasak"}, 403)
        path = urlsplit(self.path).path
        try:
            if path == "/":
                return self.send_file(WEB / "index.html")
            if m := re.fullmatch(r"/web/([\w-]+\.(?:js|css))", path):
                return self.send_file(WEB / m[1])
            if m := re.fullmatch(r"/api/jobs/(\w+)", path):
                return self.send_json(JOBS.get(m[1], {"done": True, "error": "İş bulunamadı"}))
            if m := re.fullmatch(r"/media/(\w+)/(match\.json|video\.mp4|thumbs/\d+\.jpg)", path):
                if where := folder(m[1]):
                    return self.send_file(where / m[2])
            if m := re.fullmatch(r"/highlights/(\w+-\d+\.mp4)", path):
                return self.send_file(DATA / "highlights" / m[1])
            self.send_json({"error": "Bulunamadı"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        if not self.local():
            return self.send_json({"error": "Yasak"}, 403)
        path = urlsplit(self.path).path
        if m := re.fullmatch(r"/api/highlight/(\w+)/(\d+)", path):
            return self.highlight(m[1], int(m[2]))
        if path == "/api/upload":
            return self.upload()
        self.send_json({"error": "Bulunamadı"}, 404)

    def highlight(self, match: str, player: int) -> None:
        where = folder(match)
        if not where or not (where / "match.json").is_file():
            return self.send_json({"error": "Maç bulunamadı"}, 404)
        data = json.loads((where / "match.json").read_text())
        if player >= len(data["players"]):
            return self.send_json({"error": "Oyuncu bulunamadı"}, 404)
        to = DATA / "highlights" / f"{match}-{player}.mp4"
        try:
            with RENDER:
                if not to.exists():
                    to.parent.mkdir(parents=True, exist_ok=True)
                    highlight.render(where / "video.mp4", data["players"][player], data["frames"], to)
        except ValueError as problem:
            return self.send_json({"error": str(problem)}, 422)
        self.send_json({"url": f"/highlights/{to.name}"})

    def upload(self) -> None:
        import cv2

        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= LIMIT_BYTES:
            return self.send_json({"error": "Dosya çok büyük (en fazla 500 MB)."}, 413)
        if any(not j.get("done") for j in JOBS.values()):
            return self.send_json({"error": "Şu an başka bir klip işleniyor."}, 409)
        job = uuid.uuid4().hex[:12]
        video = DATA / "uploads" / job / "video.mp4"
        video.parent.mkdir(parents=True)
        with open(video, "wb") as handle:
            while size and (block := self.rfile.read(min(size, 1 << 20))):
                handle.write(block)
                size -= len(block)
        capture = cv2.VideoCapture(str(video))
        fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        capture.release()
        if not fps or not 0 < count / fps <= LIMIT_SECONDS:
            video.unlink()
            return self.send_json({"error": "Video okunamadı ya da 3 dakikadan uzun."}, 422)
        JOBS[job] = {"done": False, "step": "Başlıyor", "match": job}
        threading.Thread(target=analyse, args=(job, video), daemon=True).start()
        self.send_json({"job": job})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000)
    port = parser.parse_args().port
    print(f"Halı Stat: http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
