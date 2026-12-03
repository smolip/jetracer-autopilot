"""
Řízení auta: povely ze stránky (Xbox ovladač v prohlížeči), autopilot podle čáry,
nahrávání dat do datasetu a pojistky (watchdog).
"""
import threading
import time

from line_follower import LineFollower

# Hotspot na telefonu má výkyvy odezvy i 0,4 s, kratší limit by auto zbytečně zastavoval.
WATCHDOG_S = 1.0
WATCHDOG_AUTO_S = 2.0  # autopilot řídí Jetson sám, stránka jen hlásí, že je otevřená
THROTTLE_SIGN = -1  # motor je zapojený obráceně – kladný plyn musí jet dopředu
VISION_TIMEOUT_S = 0.3  # autopilot zastaví, když z kamery nepřijde snímek
RECORD_PERIOD_S = 0.2  # při nahrávání ukládat nejvýš 5 snímků za sekundu
MOVING = 0.05  # od jakého plynu auto „jede“ (stojící auto nahrává pořád stejný snímek)


class Drive:
    def __init__(self, car, max_throttle, dataset, linenet):
        self.car = car
        self.max_throttle = max_throttle
        self.dataset = dataset
        self.lock = threading.Lock()
        self.last_cmd = 0.0
        self.stopped = True
        self.auto = False
        self.overlay = True
        self.last_vision = 0.0
        self.follower = LineFollower()
        self.follower.ai = linenet
        self.linenet = linenet
        self.recording = False
        self.blocked_held = False  # LB na ovladači – před autem je překážka
        self.throttle_cmd = 0.0
        self.steering_cmd = 0.0
        self.last_record = 0.0
        self.recorded = 0  # snímků uloženo v tomto nahrávání
        self.record_note = ""  # proč se zrovna nenahrává
        self.fps = 0.0
        self._fps_t = None

    def apply(self, cmd):
        steering = max(-1.0, min(1.0, float(cmd["steering"])))
        throttle = max(-1.0, min(1.0, float(cmd["throttle"]))) * self.max_throttle
        offset = max(-0.5, min(0.5, float(cmd.get("offset", 0.0))))
        auto = bool(cmd.get("auto", False))
        with self.lock:
            self.last_cmd = time.time()
            self.stopped = False
            self.overlay = bool(cmd.get("overlay", True))
            self.blocked_held = bool(cmd.get("blocked", False))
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
                self.steering_cmd, self.throttle_cmd = steering, throttle
                self.car.steering = steering
                self.car.throttle = THROTTLE_SIGN * throttle

    def process(self, frame):
        """Volá kamera pro každý snímek: detekce čáry, řízení při autopilotu, nahrávání."""
        with self.lock:
            now = time.time()
            if self._fps_t is not None:
                self.fps += 0.1 * (1.0 / max(now - self._fps_t, 1e-3) - self.fps)
            self._fps_t = now
            record = self.recording and now - self.last_record >= RECORD_PERIOD_S
            if record:
                moving = self.auto or abs(self.throttle_cmd) > MOVING
                if self.dataset.current_floor() is None:
                    record, self.record_note = False, "Vyber podlahu na stránce Data."
                elif not moving and not self.blocked_held:
                    record, self.record_note = False, "Pauza – auto stojí."
                else:
                    self.record_note = ""
            raw = frame.copy() if record else None  # update() do snímku kreslí
            if not (self.auto or self.overlay or record):
                return frame
            self.follower.active = self.auto and not self.stopped  # jen tehdy si pamatuje stopu
            out = self.follower.update(frame)
            if record:
                f = self.follower
                # cv_xs = co našel kontrast (baseline); xs = předvyplněný popisek – v AI režimu
                # z AI (bývá lepší), jinak z kontrastu. Člověk ho pak zkontroluje.
                cv_xs = f.contrast_xs if f.detector == "kontrast" else f.detect_contrast(raw)[0]
                steer = f.steering if self.auto else self.steering_cmd
                thr = f.throttle if self.auto else self.throttle_cmd
                name = self.dataset.add(raw, cv_xs, self.blocked_held, steer, thr, self.auto)
                if name and f.detector == "ai" and f.last_xs is not None:
                    self.dataset.label(name, xs=f.last_xs, checked=False)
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
            floor = self.dataset.current_floor()
            return {"auto": self.auto, "found": f.found, "error": round(f.error, 3),
                    "steering": round(f.steering, 3), "throttle": round(f.throttle, 3), "mode": f.mode,
                    "detector": f.detector, "recording": self.recording, "recorded": self.recorded,
                    "record_note": self.record_note, "blocked_held": self.blocked_held,
                    "blocked": f.blocked, "blocked_p": None if f.blocked_p is None else round(f.blocked_p, 2),
                    "floor": floor, "fps": round(self.fps, 1), "ai": self.linenet.status(),
                    "note": f.note, "attempts": f.attempts,
                    "motion": None if f.motion is None else round(f.motion, 1)}

    def stop(self):
        with self.lock:
            self.car.throttle = 0
            self.car.steering = 0
            self.steering_cmd = self.throttle_cmd = 0.0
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
