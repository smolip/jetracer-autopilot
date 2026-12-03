"""
CSI kamera (nvarguscamerasrc) → poslední snímek jako JPEG pro MJPEG stream.

Kamera se otevře jen když se někdo dívá (nebo ji potřebuje autopilot / nahrávání)
a po zavření stránky se uvolní, aby ji mohly používat i jiné programy.
"""
import threading
import time

import cv2

CAMERA_IDLE_S = 5.0
# Když se kamera tolikrát po sobě nedá otevřít, je nejspíš zaseknutý nvargus-daemon
# (stává se po násilném ukončení procesu, který kameru držel). Aplikace pak skončí
# a systemd ji spustí znovu – služba před startem restartuje i nvargus-daemon.
MAX_OPEN_FAILS = 5


class Camera:
    """CSI kamera (nvarguscamerasrc) → poslední snímek jako JPEG."""

    def __init__(self, width, height, fps, quality, flip, process=None, needed=None):
        self.pipeline = (
            "nvarguscamerasrc sensor-id=0 ! "
            "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
            "nvvidconv flip-method={} ! video/x-raw, width={}, height={}, format=BGRx ! "
            "videoconvert ! video/x-raw, format=BGR ! appsink drop=true max-buffers=1"
        ).format(flip, width, height)
        self.size = (width, height)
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
        self.closing = False
        self.on_broken = None  # zavolá se, když se kamera opakovaně nedá otevřít
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        """Uvolnit kameru (jinak se nvargus-daemon zasekne a kamera nepůjde otevřít)."""
        self.closing = True
        with self.cond:
            self.cond.notify_all()
        self.thread.join(timeout=3)

    def add_viewer(self):
        with self.cond:
            self.viewers += 1
            self.cond.notify_all()

    def remove_viewer(self):
        with self.cond:
            self.viewers -= 1
            self.last_viewer = time.time()

    def _wanted(self):
        return not self.closing and (self.viewers > 0 or time.time() - self.last_viewer < CAMERA_IDLE_S
                or (self.needed is not None and self.needed()))

    def _run(self):
        open_fails = 0
        while not self.closing:
            with self.cond:
                while not self._wanted() and not self.closing:
                    self.cond.wait(1.0)
            if self.closing:
                break
            cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
            ok, img = cap.read() if cap.isOpened() else (False, None)
            if not ok:
                cap.release()
                open_fails += 1
                with self.cond:
                    self.error = "Kamera je obsazená (zavři notebook, který ji používá) nebo nefunguje."
                    self.cond.notify_all()
                print(self.error, flush=True)
                if open_fails >= MAX_OPEN_FAILS and self.on_broken is not None:
                    self.on_broken()
                time.sleep(3)
                continue
            open_fails = 0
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


class SimCamera(Camera):
    """Falešná kamera pro --sim: syntetická podlaha s tmavou čárou a občas překážkou."""

    FLOORS = [((150, 190, 160), 8), ((200, 200, 205), 25), ((70, 110, 150), 15), ((120, 120, 120), 40)]

    def _run(self):
        import numpy as np
        w, h = self.size
        rng = np.random.RandomState(0)
        noise = {}
        t0 = time.time()
        while True:
            with self.cond:
                while not self._wanted():
                    self.cond.wait(1.0)
            t = time.time() - t0
            color, grain = self.FLOORS[int(t // 30) % len(self.FLOORS)]
            if grain not in noise:
                noise[grain] = rng.randint(-grain, grain + 1, (h, w, 1)).astype(np.int16)
            img = np.clip(np.array(color, np.int16)[None, None] + noise[grain], 0, 255).astype(np.uint8)
            ys = np.arange(int(h * 0.3), h)
            xs = w / 2 + 180 * np.sin(t * 0.4) * ((h - ys) / float(h)) ** 1.5 + 60 * np.sin(t * 0.9)
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(img, [pts], False, (35, 35, 35), 14)
            if int(t) % 20 >= 15:  # každých 20 s na 5 s „krabice“ před autem
                cv2.rectangle(img, (w // 2 - 70, h // 2), (w // 2 + 70, h // 2 + 110), (40, 90, 200), -1)
            self.raw = img.copy()
            if self.process is not None:
                img = self.process(img)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            with self.cond:
                self.error = None
                self.frame = jpg.tobytes()
                self.frame_id += 1
                self.cond.notify_all()
            time.sleep(self.period)
