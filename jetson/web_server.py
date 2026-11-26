"""
HTTP server aplikace: webové rozhraní (web/), MJPEG stream, povely z ovladače
a API pro data, labelování, trénovací počítač a modely.
"""
import base64
import json
import mimetypes
import os
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse

import cv2

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_UPLOAD = 200 * 1024 * 1024


class _ZipOut:
    """Zápis zipu rovnou do odpovědi (zipfile umí i nepřevíjitelný výstup)."""

    def __init__(self, wfile):
        self.wfile = wfile
        self.pos = 0

    def write(self, b):
        self.wfile.write(b)
        self.pos += len(b)
        return len(b)

    def tell(self):
        return self.pos

    def flush(self):
        self.wfile.flush()


def make_handler(app):
    drive, camera, dataset, models, link = app.drive, app.camera, app.dataset, app.models, app.link

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, ať je odezva co nejkratší

        # --- pomocné ---------------------------------------------------------

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _error(self, msg, code=400):
            self._json({"ok": False, "msg": msg}, code)

        def _file(self, path, ctype=None):
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype or mimetypes.guess_type(path)[0] or "application/octet-stream")

        # --- GET -------------------------------------------------------------

        def do_GET(self):
            url = urlparse(self.path)
            path, q = url.path, parse_qs(url.query)
            if path in ("/", "/index.html"):
                self._file(os.path.join(WEB_DIR, "index.html"), "text/html; charset=utf-8")
            elif path.startswith("/static/"):
                rel = os.path.normpath(path[len("/static/"):])
                full = os.path.join(WEB_DIR, rel)
                if rel.startswith("..") or os.path.isabs(rel) or not os.path.isfile(full):
                    self._send(404, b"not found", "text/plain")
                else:
                    ctype = {".js": "application/javascript; charset=utf-8",
                             ".css": "text/css; charset=utf-8"}.get(os.path.splitext(full)[1])
                    self._file(full, ctype)
            elif path == "/stream":
                self._stream()
            elif path == "/snapshot":
                raw = camera.raw
                if raw is None:
                    self._send(503, b"kamera nebezi", "text/plain")
                else:
                    ok, jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    self._send(200, jpg.tobytes(), "image/jpeg")
            elif path == "/camera":
                _, frame, error = camera.wait_frame(-1, timeout=0)
                self._json({"ok": frame is not None, "error": error})
            elif path == "/api/status":
                self._json({"drive": drive.status(), "data": dataset.summary(), "train": link.status(),
                            "models": models.list(), "time": time.time()})
            elif path == "/api/samples":
                floor = q.get("floor", [None])[0]
                self._json({"samples": dataset.list(floor), "bands": [b[:2] for b in app.bands]})
            elif path.startswith("/api/img/"):
                name = path[len("/api/img/"):].replace(".jpg", "")
                img = dataset.image_path(name)
                if img is None:
                    self._send(404, b"not found", "text/plain")
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(os.path.getsize(img)))
                    self.send_header("Cache-Control", "max-age=86400")  # snímky se nemění
                    self.end_headers()
                    with open(img, "rb") as f:
                        self.wfile.write(f.read())
            elif path == "/api/dataset":
                self._json(dataset.index())
            elif path == "/api/dataset.zip":
                self._zip()
            else:
                self._send(404, b"not found", "text/plain")

        # --- POST ------------------------------------------------------------

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_UPLOAD:
                self._error("příliš velký požadavek", 413)
                return
            data = self.rfile.read(length)
            if path == "/cmd":
                try:
                    drive.apply(json.loads(data.decode()))
                except (ValueError, KeyError, TypeError, AttributeError):
                    drive.stop()
                    self._send(400, b"bad command", "text/plain")
                    return
                self._json(drive.status())
                return
            if path == "/stop":
                drive.stop()
                self._send(200, b"ok", "text/plain")
                return
            if path == "/api/models/upload":
                self._upload(data)
                return
            try:
                body = json.loads(data.decode() or "{}")
                result = self._api(path, body)
            except (ValueError, KeyError, TypeError) as e:
                self._error(str(e) or "špatný požadavek")
                return
            if result is None:
                self._send(404, b"not found", "text/plain")
            else:
                self._json(result)

        def _api(self, path, body):
            if path == "/api/floors":
                dataset.floor_action(body)
                return {"ok": True, "data": dataset.summary()}
            if path == "/api/samples/label":
                dataset.label(body["name"], xs=body.get("xs"), blocked=body.get("blocked"),
                              checked=body.get("checked", True))
                return {"ok": True}
            if path == "/api/samples/check":
                for name in body["names"]:
                    dataset.label(name, checked=True)
                return {"ok": True}
            if path == "/api/samples/delete":
                dataset.delete(body["names"])
                return {"ok": True}
            if path == "/api/train/start":
                return {"ok": True, "job": link.start(body)}
            if path == "/api/train/cancel":
                link.cancel()
                return {"ok": True}
            if path == "/api/trainer/hello":
                return {"ok": True, "job": link.hello(body)}
            if path == "/api/train/progress":
                return {"ok": True, "state": link.progress(body)}
            if path == "/api/models/activate":
                models.activate(body["id"])
                return {"ok": True}
            if path == "/api/models/delete":
                models.delete(body["id"])
                return {"ok": True}
            return None

        def _upload(self, data):
            """ONNX model: tělo = soubor, hlavička X-Model-Meta = base64(JSON s metrikami)."""
            try:
                raw = self.headers.get("X-Model-Meta")
                meta = json.loads(base64.b64decode(raw).decode()) if raw else {}
                if not isinstance(meta, dict):
                    raise ValueError("špatná metadata")
                mid = models.add_onnx(data, meta)
            except (ValueError, TypeError) as e:
                self._error(str(e))
                return
            self._json({"ok": True, "id": mid})

        # --- streamy -----------------------------------------------------------

        def _zip(self):
            """Celý dataset jako zip (pro trénink na počítači bez spojení s Jetsonem)."""
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition",
                             'attachment; filename="jetracer-dataset-{}.zip"'.format(time.strftime("%Y%m%d-%H%M")))
            self.send_header("Connection", "close")
            self.end_headers()
            index = dataset.index()
            try:
                with zipfile.ZipFile(_ZipOut(self.wfile), "w", zipfile.ZIP_STORED) as z:
                    z.writestr("dataset.json", json.dumps(index))
                    for s in index["samples"]:
                        img = dataset.image_path(s["name"])
                        if img:
                            z.write(img, "samples/" + s["name"] + ".jpg")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _stream(self):
            """MJPEG stream – prohlížeč ho zobrazí přímo v <img>."""
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            camera.add_viewer()
            try:
                last_id = -1
                last_frame_t = time.time()
                while True:
                    last_id, frame, _ = camera.wait_frame(last_id)
                    if frame is None:
                        # bez snímků nelze poznat odpojeného diváka – stránka se připojí znovu
                        if time.time() - last_frame_t > 10:
                            break
                        time.sleep(0.5)
                        continue
                    last_frame_t = time.time()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                camera.remove_viewer()

        def log_message(self, *args):
            pass

    return Handler


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
