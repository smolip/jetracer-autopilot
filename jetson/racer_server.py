#!/usr/bin/env python3
"""
JetRacer – ovládání Xbox ovladačem připojeným k PC + živý obraz z kamery.

Ovladač připoj k počítači (USB nebo Bluetooth), v prohlížeči otevři
http://<IP Jetsonu>:8080 a zmáčkni libovolné tlačítko na ovladači.
Stránka čte ovladač a posílá povely sem. Když povely přestanou chodit
(zavřená stránka, výpadek Wi-Fi), auto do 1 s zastaví (při autopilotu do 2 s).

Kamera se otevře jen když se někdo dívá (nebo jede autopilot) a po zavření
stránky se uvolní, aby ji mohly používat i Jupyter notebooky.

Autopilot (tlačítko na stránce / Y na ovladači) sleduje černou čáru pod autem
– viz line_follower.py. Běží celý na Jetsonu, stránka jen musí zůstat otevřená
(jinak watchdog auto zastaví).

Spuštění:  python3 racer_server.py [--port 8080] [--max-throttle 1.0] [--flip 0]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2

from jetracer.nvidia_racecar import NvidiaRacecar
from line_follower import LineFollower
import line_ai

# Hotspot na telefonu má výkyvy odezvy i 0,4 s, kratší limit by auto zbytečně zastavoval.
WATCHDOG_S = 1.0
WATCHDOG_AUTO_S = 2.0  # autopilot řídí Jetson sám, stránka jen hlásí, že je otevřená
THROTTLE_SIGN = -1  # motor je zapojený obráceně – kladný plyn musí jet dopředu
VISION_TIMEOUT_S = 0.3  # autopilot zastaví, když z kamery nepřijde snímek
CAMERA_IDLE_S = 5.0
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "web", "racer_page.html")
DATA_PAGE = os.path.join(HERE, "web", "data_page.html")
RECORD_PERIOD_S = 0.2  # při nahrávání ukládat 5 snímků za sekundu
NAME_RE = re.compile(r"^[0-9-]+$")


class Camera:
    """CSI kamera (nvarguscamerasrc) → poslední snímek jako JPEG."""

    def __init__(self, width, height, fps, quality, flip, process=None, needed=None):
        self.pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
            "nvvidconv flip-method={} ! video/x-raw, width={}, height={}, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1"
        ).format(flip, width, height)
        self.process = process  # funkce snímek → snímek (autopilot + vyznačení čáry)
        self.needed = needed    # funkce → True, když kameru potřebuje autopilot
        self.period = 1.0 / fps
        self.quality = quality
        self.cond = threading.Condition()
        self.frame = None
        self.frame_id = 0
        self.raw = None  # poslední snímek bez kreslení (pro /snapshot)
        self.error = None
        self.viewers = 0
        self.last_viewer = 0.0
        threading.Thread(target=self._run, daemon=True).start()

    def add_viewer(self):
        with self.cond:
            self.viewers += 1
            self.cond.notify_all()

    def remove_viewer(self):
        with self.cond:
            self.viewers -= 1
            self.last_viewer = time.time()

    def _wanted(self):
        return (self.viewers > 0 or time.time() - self.last_viewer < CAMERA_IDLE_S
                or (self.needed is not None and self.needed()))

    def _run(self):
        while True:
            with self.cond:
                while not self._wanted():
                    self.cond.wait(1.0)
            cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
            ok, img = cap.read() if cap.isOpened() else (False, None)
            if not ok:
                cap.release()
                with self.cond:
                    self.error = "Kamera je obsazená (zavři notebook, který ji používá) nebo nefunguje."
                    self.cond.notify_all()
                print(self.error, flush=True)
                time.sleep(3)
                continue
            print("Kamera zapnuta.", flush=True)
            with self.cond:
                self.error = None
            next_t = 0.0
            fails = 0
            while self._wanted() and fails < 30:
                ok, img = cap.read()
                if not ok:
                    fails += 1
                    continue
                fails = 0
                self.raw = img.copy()
                if self.process is not None:
                    img = self.process(img)
                now = time.time()
                if now < next_t or self.viewers == 0:
                    continue
                next_t = now + self.period
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    with self.cond:
                        self.frame = jpg.tobytes()
                        self.frame_id += 1
                        self.cond.notify_all()
            cap.release()
            with self.cond:
                self.frame = None
            print("Kamera vypnuta.", flush=True)

    def wait_frame(self, last_id, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.frame_id != last_id or self.error, timeout)
            return self.frame_id, self.frame, self.error


class State:
    def __init__(self, car, max_throttle):
        self.car = car
        self.max_throttle = max_throttle
        self.lock = threading.Lock()
        self.last_cmd = 0.0
        self.stopped = True
        self.auto = False
        self.overlay = True
        self.last_vision = 0.0
        self.follower = LineFollower()
        self.follower.ai = line_ai.AIDetector()
        self.recording = False
        self.last_record = 0.0
        self.recorded = 0  # snímků nahráno v tomto nahrávání
        self.train_proc = None

    def apply(self, cmd):
        steering = max(-1.0, min(1.0, float(cmd["steering"])))
        throttle = max(-1.0, min(1.0, float(cmd["throttle"]))) * self.max_throttle
        offset = max(-0.5, min(0.5, float(cmd.get("offset", 0.0))))
        auto = bool(cmd.get("auto", False))
        with self.lock:
            self.last_cmd = time.time()
            self.stopped = False
            self.overlay = bool(cmd.get("overlay", True))
            recording = bool(cmd.get("record", False))
            if recording and not self.recording:
                self.recorded = 0
                print("Nahrávání dat zapnuto.", flush=True)
            elif self.recording and not recording:
                print("Nahrávání dat vypnuto ({} snímků).".format(self.recorded), flush=True)
            self.recording = recording
            if "line" in cmd:
                self.follower.set_params(cmd["line"])
            if self.car.steering_offset != offset:
                self.car.steering_offset = offset
            if auto and not self.auto:
                self.follower.reset()
                self.last_vision = time.time()
                print("Autopilot zapnut.", flush=True)
            elif self.auto and not auto:
                print("Autopilot vypnut.", flush=True)
            self.auto = auto
            if not auto:
                self.car.steering = steering
                self.car.throttle = THROTTLE_SIGN * throttle

    def process(self, frame):
        """Volá kamera pro každý snímek: detekce čáry a při autopilotu i řízení."""
        with self.lock:
            now = time.time()
            record = self.recording and now - self.last_record >= RECORD_PERIOD_S
            raw = frame.copy() if record else None  # update() do snímku kreslí
            if not (self.auto or self.overlay or record):
                return frame
            out = self.follower.update(frame)
            if record:
                # popisky z detekce podle kontrastu – v AI režimu se spočítají zvlášť
                f = self.follower
                xs = f.contrast_xs if f.detector == "kontrast" else f.detect_contrast(raw)[0]
                line_ai.save_sample(raw, xs)
                self.last_record = now
                self.recorded += 1
            if self.auto and not self.stopped:
                self.last_vision = time.time()
                self.car.steering = self.follower.steering
                self.car.throttle = THROTTLE_SIGN * self.follower.throttle * self.max_throttle
            return out

    def status(self):
        with self.lock:
            f = self.follower
            ai = f.ai
            return {"auto": self.auto, "found": f.found, "error": round(f.error, 3),
                    "steering": round(f.steering, 3), "throttle": round(f.throttle, 3), "mode": f.mode,
                    "detector": f.detector, "recording": self.recording, "recorded": self.recorded,
                    "ai": {"available": ai.available(), "ready": ai.ready(), "loading": ai.loading,
                           "error": ai.error}}

    def training(self):
        return self.train_proc is not None and self.train_proc.poll() is None

    def start_training(self):
        if self.training():
            return False
        os.makedirs(line_ai.DATA_DIR, exist_ok=True)
        line_ai.write_status(state="running", msg="Spouštím trénování…", progress=0)
        log = open(os.path.join(line_ai.DATA_DIR, "train.log"), "w")
        self.train_proc = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "line_ai.py"), "train"],
                                           cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        return True

    def stop(self):
        with self.lock:
            self.car.throttle = 0
            self.car.steering = 0
            self.stopped = True
            self.auto = False
            self.recording = False

    def watchdog(self):
        while True:
            time.sleep(0.1)
            now = time.time()
            limit = WATCHDOG_AUTO_S if self.auto else WATCHDOG_S
            if not self.stopped and now - self.last_cmd > limit:
                self.stop()
                print("Povely přestaly chodit – auto zastaveno.", flush=True)
            elif self.auto and now - self.last_vision > VISION_TIMEOUT_S:
                with self.lock:
                    self.car.throttle = 0


def make_handler(state, camera):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keep-alive, ať je odezva co nejkratší

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path.startswith("/stream"):
                self._stream()
            elif self.path.startswith("/snapshot"):
                raw = camera.raw
                if raw is None:
                    self._send(503, b"kamera nebezi", "text/plain")
                else:
                    ok, jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    self._send(200, jpg.tobytes(), "image/jpeg")
            elif self.path == "/data":
                with open(DATA_PAGE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif self.path == "/data/list":
                self._json({"samples": line_ai.list_samples(), "bands": line_ai.BANDS})
            elif self.path.startswith("/data/img/"):
                name = self.path[len("/data/img/"):].split("?")[0].replace(".jpg", "")
                path = os.path.join(line_ai.IMG_DIR, name + ".jpg")
                if not NAME_RE.match(name) or not os.path.exists(path):
                    self._send(404, b"not found", "text/plain")
                    return
                with open(path, "rb") as f:
                    self._send(200, f.read(), "image/jpeg")
            elif self.path == "/train/status":
                st = line_ai.read_status()
                if st.get("state") == "running" and not state.training():
                    st = {"state": "error", "msg": "Trénování neběží (přerušeno). Spusť ho znovu."}
                st["model"] = line_ai.AIDetector().available()
                self._json(st)
            elif self.path == "/camera":
                _, frame, error = camera.wait_frame(-1, timeout=0)
                body = json.dumps({"ok": frame is not None, "error": error}).encode()
                self._send(200, body, "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(length)
            if self.path == "/cmd":
                try:
                    cmd = json.loads(data.decode())
                    state.apply(cmd)
                except (ValueError, KeyError, TypeError, AttributeError):
                    state.stop()
                    self._send(400, b"bad command", "text/plain")
                    return
                self._send(200, json.dumps(state.status()).encode(), "application/json")
            elif self.path == "/stop":
                state.stop()
                self._send(200, b"ok", "text/plain")
            elif self.path in ("/data/label", "/data/delete", "/train"):
                try:
                    body = json.loads(data.decode() or "{}")
                    if self.path == "/data/label":
                        if not NAME_RE.match(body["name"]) or len(body["xs"]) != len(line_ai.BANDS):
                            raise ValueError
                        xs = [None if x is None else max(-1.0, min(1.0, float(x))) for x in body["xs"]]
                        line_ai.write_label(body["name"], xs, checked=True)
                    elif self.path == "/data/delete":
                        for name in body["names"]:
                            if NAME_RE.match(name):
                                line_ai.delete_sample(name)
                    else:
                        if not state.start_training():
                            self._json({"ok": False, "msg": "Trénování už běží."})
                            return
                except (ValueError, KeyError, TypeError):
                    self._send(400, b"bad request", "text/plain")
                    return
                self._json({"ok": True})
            else:
                self._send(404, b"not found", "text/plain")

        def _json(self, obj):
            self._send(200, json.dumps(obj).encode(), "application/json")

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


def main():
    p = argparse.ArgumentParser(description="JetRacer – ovládání z PC")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-throttle", type=float, default=1.0, help="strop plynu 0-1")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--quality", type=int, default=70, help="kvalita JPEG 1-100")
    p.add_argument("--flip", type=int, default=0, help="otočení obrazu: 0 = nic, 2 = o 180°")
    args = p.parse_args()

    car = NvidiaRacecar()
    state = State(car, max(0.0, min(1.0, args.max_throttle)))
    state.stop()
    camera = Camera(args.width, args.height, args.fps, args.quality, args.flip,
                    process=state.process, needed=lambda: state.auto or state.recording)
    threading.Thread(target=state.watchdog, daemon=True).start()

    server = Server(("0.0.0.0", args.port), make_handler(state, camera))
    print("Běží na http://0.0.0.0:{} – otevři v prohlížeči na PC".format(args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop()
        print("\nKonec, auto zastaveno.")


if __name__ == "__main__":
    main()
